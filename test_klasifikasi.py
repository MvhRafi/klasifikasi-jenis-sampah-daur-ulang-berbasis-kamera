import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ==========================================================
# KONFIGURASI APLIKASI REAL-TIME
# ==========================================================
ONNX_PATH = Path(r"D:\Tugas Kuliah Semester 5\Computer Vision\Teori Computer Vision\UAS\Code\best_model(2).onnx")
META_PATH = Path(r"D:\Tugas Kuliah Semester 5\Computer Vision\Teori Computer Vision\UAS\Code\model_metadata(2).json")

CAMERA_INDEX = 1                 # 0 = webcam bawaan, 1 = webcam eksternal
ROI_SIZE = 300                   # Ukuran kotak zona deteksi (piksel)

# Ambang batas keberadaan objek (tahan perubahan auto-exposure saat Logam diangkat)
FG_ENTER_THRESHOLD = 0.075       # Masuk ACTIVE jika >= 7.5% piksel berbeda dari background
FG_EXIT_THRESHOLD = 0.04         # Kembali IDLE segera jika < 4.0% (kotak kosong)

# Deteksi gerakan antar-frame: reset buffer otomatis saat benda digeser/ditukar
MOTION_THRESHOLD = 0.035         # > 3.5% piksel bergerak -> tahan klasifikasi
STABLE_FRAMES_REQUIRED = 3       # Tunggu 3 frame diam setelah digeser sebelum prediksi

# Ambang batas per kelas
DEFAULT_THRESHOLD = 0.60
CLASS_THRESHOLDS = {
    "Kaca": 0.52,
    "Kertas": 0.65,
    "Logam": 0.62,
    "Plastik": 0.58,
    "Residu": 0.62,
}

SMOOTHING_WINDOW = 7             # Rata-rata probabilitas 7 frame stabil terakhir


def load_metadata(meta_path: Path) -> dict:
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        print(
            f"[INFO] Metadata dimuat: model={meta.get('model_name')} | "
            f"use_clahe={meta.get('use_clahe')}"
        )
        return meta

    print("[WARNING] model_metadata.json tidak ditemukan! Menggunakan konfigurasi fallback.")
    return {
        "model_name": "mobilenetv3_large_100",
        "class_names": ["Kaca", "Kertas", "Logam", "Plastik", "Residu"],
        "img_size": 224,
        "use_clahe": False,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }


def apply_clahe_rgb(rgb_img: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Normalisasi pencahayaan adaptif (aktif hanya jika use_clahe=True di metadata)."""
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    merged = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess_roi(roi_bgr: np.ndarray, meta: dict) -> np.ndarray:
    """Konversi BGR -> RGB, opsional CLAHE, resize, dan normalisasi ImageNet untuk ONNX."""
    img_size = int(meta["img_size"])
    mean = np.array(meta["mean"], dtype=np.float32)
    std = np.array(meta["std"], dtype=np.float32)

    rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    if meta.get("use_clahe", False):
        rgb = apply_clahe_rgb(rgb)

    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    tensor = resized.astype(np.float32) / 255.0
    tensor = (tensor - mean) / std
    tensor = np.transpose(tensor, (2, 0, 1))          # HWC -> CHW
    return np.expand_dims(tensor, axis=0).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def compute_fg_mask_and_ratio(
    roi_blur: np.ndarray, bg_blur: np.ndarray, morph_kernel: np.ndarray
) -> tuple[np.ndarray, float]:
    """
    Deteksi foreground tahan pergeseran auto-exposure kamera:
    Menggabungkan selisih kecerahan terkompensasi median (L), warna (a, b), dan tepi (Sobel).
    """
    f_lab = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    b_lab = cv2.cvtColor(bg_blur, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 1. Selisih luminansi terkompensasi median (kebal terhadap pergeseran auto-exposure)
    f_l_norm = f_lab[:, :, 0] - np.median(f_lab[:, :, 0])
    b_l_norm = b_lab[:, :, 0] - np.median(b_lab[:, :, 0])
    l_diff = np.abs(f_l_norm - b_l_norm)

    # 2. Selisih krominansi warna (a, b)
    ab_diff = np.abs(f_lab[:, :, 1] - b_lab[:, :, 1]) + np.abs(f_lab[:, :, 2] - b_lab[:, :, 2])

    # 3. Selisih kontur/tepi (menangkap botol plastik/kaca bening)
    f_gx = cv2.Sobel(f_lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
    f_gy = cv2.Sobel(f_lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
    b_gx = cv2.Sobel(b_lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
    b_gy = cv2.Sobel(b_lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
    edge_diff = np.abs(cv2.magnitude(f_gx, f_gy) - cv2.magnitude(b_gx, b_gy))

    mask = ((l_diff > 16.0) | (ab_diff > 14.0) | (edge_diff > 35.0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, morph_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, morph_kernel)

    fg_ratio = float(np.count_nonzero(mask)) / float(mask.size)
    return mask, fg_ratio


def open_working_camera(preferred_index: int = 0) -> cv2.VideoCapture:
    """Membuka kamera dengan backend DirectShow (Windows) dan memverifikasi aliran frame."""
    indices = [preferred_index] + [i for i in range(4) if i != preferred_index]
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if hasattr(cv2, "CAP_DSHOW") else [cv2.CAP_ANY]

    for backend in backends:
        for idx in indices:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    print(f"[INFO] Kamera berhasil dibuka pada index={idx} (backend={backend})")
                    return cap

            cap.release()

    raise RuntimeError(
        "Semua indeks kamera gagal dibaca. Tutup aplikasi lain yang memakai webcam "
        "atau periksa izin kamera di Windows Settings."
    )


def main():
    if not ONNX_PATH.exists():
        raise FileNotFoundError(f"Model ONNX tidak ditemukan di: {ONNX_PATH}")

    meta = load_metadata(META_PATH)
    class_names = meta["class_names"]

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    prob_buffer = deque(maxlen=SMOOTHING_WINDOW)
    show_mask = False
    reset_bg_frames = 15
    bg_accum = None
    bg_count = 0
    bg_ref_float = None

    is_active = False
    prev_roi_gray = None
    stable_frames = 0

    cap = open_working_camera(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Kamera gagal dibuka. Periksa indeks kamera.")

    print("=== SMART WASTE CLASSIFIER (ONNX REAL-TIME) ===")
    print("Kontrol Keyboard:")
    print("  [b] Kalibrasi ulang background (tekan saat kotak ROI kosong)")
    print("  [m] Tampilkan/sembunyikan mask deteksi objek")
    print("  [q] Keluar aplikasi")

    prev_time = time.perf_counter()
    fps_smooth = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        box = min(ROI_SIZE, h - 40, w - 40)
        x1 = (w - box) // 2
        y1 = (h - box) // 2
        x2 = x1 + box
        y2 = y1 + box

        roi_bgr = frame[y1:y2, x1:x2]
        roi_blur = cv2.GaussianBlur(roi_bgr, (5, 5), 0)
        roi_gray = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2GRAY)

        # Hitung gerakan antar-frame
        if prev_roi_gray is not None and prev_roi_gray.shape == roi_gray.shape:
            frame_diff = cv2.absdiff(roi_gray, prev_roi_gray)
            _, motion_mask = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
            motion_ratio = float(np.count_nonzero(motion_mask)) / float(motion_mask.size)
        else:
            motion_ratio = 0.0
        prev_roi_gray = roi_gray

        # 1. Kalibrasi atau Deteksi Keberadaan Objek terhadap Referensi Background
        if reset_bg_frames > 0 or bg_ref_float is None:
            if bg_accum is None or bg_accum.shape != roi_blur.shape:
                bg_accum = np.zeros_like(roi_blur, dtype=np.float32)
                bg_count = 0
            bg_accum += roi_blur.astype(np.float32)
            bg_count += 1
            bg_ref_float = bg_accum / float(bg_count)

            reset_bg_frames = max(0, reset_bg_frames - 1)
            fg_mask = np.zeros((box, box), dtype=np.uint8)
            fg_ratio = 0.0
            is_active = False
            stable_frames = 0
        else:
            bg_blur = np.round(bg_ref_float).astype(np.uint8)
            fg_mask, fg_ratio = compute_fg_mask_and_ratio(roi_blur, bg_blur, morph_kernel)

            if not is_active and fg_ratio >= FG_ENTER_THRESHOLD:
                is_active = True
                stable_frames = 0
            elif is_active and fg_ratio < FG_EXIT_THRESHOLD:
                # Benda sudah diangkat dan kotak kosong -> langsung kembali ke IDLE
                is_active = False
                stable_frames = 0
                prob_buffer.clear()

            # Adaptasi background perlahan HANYA ketika kotak benar-benar kosong & diam
            if not is_active and fg_ratio < 0.02 and motion_ratio < 0.01:
                bg_ref_float = 0.98 * bg_ref_float + 0.02 * roi_blur.astype(np.float32)

        # 2. Logika State: IDLE -> MENUNGGU STABIL -> ACTIVE CLASSIFICATION
        top2_text = ""
        if not is_active:
            status_text = "STATUS: IDLE (Letakkan sampah ke kotak)"
            pred_text = "Menunggu objek..."
            box_color = (180, 180, 180)
        elif motion_ratio > MOTION_THRESHOLD:
            prob_buffer.clear()
            stable_frames = 0
            status_text = f"STATUS: OBJEK BERGERAK ({motion_ratio*100:.1f}% gerak)"
            pred_text = "Tahan posisi objek..."
            box_color = (0, 220, 255)  # Kuning
        else:
            stable_frames += 1
            if stable_frames < STABLE_FRAMES_REQUIRED:
                status_text = "STATUS: MENSTABILKAN FOKUS..."
                pred_text = "Memproses objek baru..."
                box_color = (0, 220, 255)
            else:
                input_tensor = preprocess_roi(roi_bgr, meta)
                logits = session.run([output_name], {input_name: input_tensor})[0][0]
                probs = softmax(logits)

                prob_buffer.append(probs)
                avg_probs = np.mean(prob_buffer, axis=0)

                sorted_indices = np.argsort(avg_probs)[::-1]
                top1_idx = int(sorted_indices[0])
                if len(sorted_indices) >= 2:
                    top2_idx = int(sorted_indices[1])
                    top2_text = (
                        f"Top-2: {class_names[top1_idx]} ({avg_probs[top1_idx]*100:.0f}%) | "
                        f"{class_names[top2_idx]} ({avg_probs[top2_idx]*100:.0f}%)"
                    )

                chosen_idx = None
                for idx in sorted_indices:
                    idx = int(idx)
                    cls_name = class_names[idx]
                    thresh = CLASS_THRESHOLDS.get(cls_name, DEFAULT_THRESHOLD)
                    if float(avg_probs[idx]) >= thresh:
                        chosen_idx = idx
                        break

                if chosen_idx is None:
                    best_conf = float(avg_probs[top1_idx])
                    status_text = f"STATUS: OBJEK TERDETEKSI ({fg_ratio*100:.0f}% area)"
                    pred_text = f"Tidak Yakin / Asing ({best_conf*100:.1f}%)"
                    box_color = (0, 165, 255)  # Oranye
                else:
                    chosen_conf = float(avg_probs[chosen_idx])
                    status_text = f"STATUS: TERKLASIFIKASI ({fg_ratio*100:.0f}% area)"
                    pred_text = f"{class_names[chosen_idx].upper()} ({chosen_conf*100:.1f}%)"
                    box_color = (0, 220, 0)    # Hijau

        # 3. Hitung FPS real-time
        now = time.perf_counter()
        inst_fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        fps_smooth = inst_fps if fps_smooth == 0.0 else (0.9 * fps_smooth + 0.1 * inst_fps)

        # 4. Visualisasi HUD di Layar
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)
        cv2.rectangle(frame, (10, 10), (w - 10, 122), (20, 20, 20), -1)

        cv2.putText(frame, status_text, (22, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 2)
        cv2.putText(frame, pred_text, (22, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.88, box_color, 2)
        if top2_text:
            cv2.putText(frame, top2_text, (22, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 230, 255), 1)

        cv2.putText(frame, f"FPS: {fps_smooth:.1f}", (w - 155, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(
            frame,
            "[B] Reset BG  |  [M] Mask FG  |  [Q] Keluar",
            (15, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

        if show_mask:
            mask_bgr = cv2.cvtColor(cv2.resize(fg_mask, (140, 140)), cv2.COLOR_GRAY2BGR)
            frame[h - 180 : h - 40, w - 160 : w - 20] = mask_bgr
            cv2.rectangle(frame, (w - 160, h - 180), (w - 20, h - 40), (0, 255, 255), 1)

        cv2.imshow("Proyek 6 - Smart Waste Classifier (ONNX)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("b"):
            reset_bg_frames = 15
            bg_accum = None
            bg_count = 0
            is_active = False
            stable_frames = 0
            prob_buffer.clear()
            print("[INFO] Kalibrasi ulang background...")
        elif key == ord("m"):
            show_mask = not show_mask

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()