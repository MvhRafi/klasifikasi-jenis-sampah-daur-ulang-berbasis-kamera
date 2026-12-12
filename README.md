# Smart Waste Classifier — Klasifikasi Sampah 5 Kelas (PyTorch, ONNX & OpenCV Real-Time)

Proyek klasifikasi sampah berbasis Computer Vision untuk mengenali **5 kategori sampah** (**Kaca**, **Kertas**, **Logam**, **Plastik**, dan **Residu**) secara *real-time* menggunakan webcam. Pipeline proyek mencakup persiapan dan penggabungan dataset (`dataset_gabungan.zip`), pelatihan serta perbandingan arsitektur CNN dengan PyTorch & `timm` (`training_data_sampah.py` / `training_data_sampah.ipynb`), ekspor ke format ONNX, hingga aplikasi deteksi & klasifikasi *real-time* berbasis ONNX Runtime (`test_klasifikasi.py`).

---

## Daftar Isi

- [Struktur Direktori](#struktur-direktori)
- [Dataset (`dataset_gabungan.zip`)](#dataset-dataset_gabunganzip)
- [Pipeline Training (`training_data_sampah.py`)](#pipeline-training-training_data_sampahpy)
- [Aplikasi Klasifikasi Real-Time (`test_klasifikasi.py`)](#aplikasi-klasifikasi-real-time-test_klasifikasipy)
- [Skrip Pengolahan Dataset Pendukung](#skrip-pengolahan-dataset-pendukung)
- [Instalasi & Cara Menjalankan](#instalasi--cara-menjalankan)

---

## Struktur Direktori

| File / Folder | Deskripsi |
|---|---|
| `training_data_sampah.py` | Skrip training, evaluasi, diagnosa model, dan ekspor ONNX (hasil ekspor dari `training_data_sampah.ipynb`). |
| `training_data_sampah.ipynb` | Notebook Google Colab untuk training dan evaluasi model. |
| `test_klasifikasi.py` | Aplikasi klasifikasi sampah *real-time* via webcam menggunakan ONNX Runtime dan OpenCV. |
| `dataset_gabungan.zip` | Dataset gabungan siap latih berisi 2.440 gambar (Train & Validasi). |
| `best_model(2).onnx` | Model ONNX final (`mobilenetv3_large_100`) yang digunakan oleh `test_klasifikasi.py`. |
| `model_metadata(2).json` | Metadata model final (`model_name`, `class_names`, `img_size`, `use_clahe`, `mean`, `std`). |
| `ambilgambar.py` | Skrip pengambilan gambar dataset mandiri via webcam (mendukung mode *burst*). |
| `Kelompokan_kelas.py` | Skrip pemetaan sub-folder jenis sampah (`dataset_UAS.zip`) ke 5 kelas target + deduplikasi MD5. |
| `split_data.py` | Skrip pembersihan dan *stratified split* dataset (`dataset.zip` -> `dataset_clean.zip`). |
| `merge_data.py` | Skrip penggabungan dataset lama dan baru menjadi `dataset_gabungan.zip` (85% Train, 15% Validasi). |
| `models/` | Folder penyimpanan artefak/checkpoint model (`.pth`, `.onnx`, `class_names.json`). |
| `pengujian_1.mp4` – `pengujian_3.mp4`, `hasiltest.xlsx` | Video dokumentasi pengujian dan rekap hasil pengujian. |

---

## Dataset (`dataset_gabungan.zip`)

Arsip `dataset_gabungan.zip` berisi **2.440 gambar** berformat `.jpg` yang sudah dibagi ke dalam folder `dataset/Train/<kelas>/` dan `dataset/Validasi/<kelas>/` dengan rasio **85% Train** dan **15% Validasi**:

| Kelas | Train | Validasi | Total |
|---|---:|---:|---:|
| **Kaca** | 471 | 83 | 554 |
| **Kertas** | 398 | 70 | 468 |
| **Logam** | 489 | 86 | 575 |
| **Plastik** | 426 | 75 | 501 |
| **Residu** | 290 | 52 | 342 |
| **Total** | **2.074** | **366** | **2.440** |

---

## Pipeline Training (`training_data_sampah.py`)

Skrip `training_data_sampah.py` (diekspor dari `training_data_sampah.ipynb`) membaca gambar langsung dari `dataset_gabungan.zip` di RAM menggunakan `ZipImageDataset`.

### Konfigurasi Utama (`CONFIG`)
- **Ukuran Input**: `224 x 224` piksel
- **Arsitektur yang Dibandingkan**: `mobilenetv3_large_100` dan `efficientnet_b0` (pretrained via `timm`, `drop_rate=0.2`)
- **Prapemrosesan**: `ApplyCLAHE` pada kanal `L` ruang warna LAB (`clipLimit=2.0`, `tileGridSize=(8, 8)`) — diaktifkan (`use_clahe=True`) agar konsisten dengan inferensi webcam.
- **Augmentasi Train**: `RandomResizedCrop` (`scale=(0.75, 1.0)`), `RandomHorizontalFlip`, `RandomRotation(20)`, `ColorJitter`, `RandomPerspective`, dan normalisasi ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Hyperparameter**: `batch_size=32`, `epochs=20`, `lr=3e-4`, `weight_decay=1e-4`, optimizer `AdamW`, scheduler `CosineAnnealingLR` (`eta_min=1e-6`), dan *early stopping* (`patience=6`) berdasarkan `Val Macro-F1`.
- **Penanganan Ketidakseimbangan Kelas**: `CrossEntropyLoss` dengan `weight` seimbang (`compute_class_weight("balanced")`) dan `label_smoothing=0.05`.

### Output Training & Evaluasi
1. Memilih model terbaik berdasarkan `Val Macro-F1` tertinggi dan menyimpannya ke `models/best_model.pth` (berdasarkan `model_metadata(2).json`, model yang digunakan untuk deployment adalah **`mobilenetv3_large_100`**).
2. Menghasilkan grafik evaluasi di folder `models/`:
   - `training_curves.png` (Loss, Accuracy, Macro-F1, dan Generalization Gap)
   - `per_class_metrics.png` (Precision, Recall, F1-Score per kelas)
   - `confusion_matrix.png` (jumlah sampel & persentase)
   - `misclassified_samples.png` (sampel salah prediksi dengan *confidence* tertinggi)
3. Melakukan diagnosa otomatis (*Underfitting*, *Overfitting*, atau *Good Fit*) serta mengekspor model ke format ONNX (`models/best_model.onnx`, `opset_version=13`) dan `models/model_metadata.json`, lengkap dengan verifikasi akurasi dan benchmark FPS CPU pada ONNX Runtime.

> **Catatan Eksekusi Lokal:** Karena `training_data_sampah.py` merupakan hasil ekspor langsung dari Google Colab, di dalamnya masih terdapat perintah `!pip install -q onnx onnxruntime` (baris 628) dan fungsi `display(...)` (baris 159 & 407). Untuk menjalankan di lingkungan lokal, disarankan membuka `training_data_sampah.ipynb` di Jupyter/Colab atau menghapus/mengomentari baris tersebut sebelum menjalankan skrip `.py`.

---

## Aplikasi Klasifikasi Real-Time (`test_klasifikasi.py`)

Skrip `test_klasifikasi.py` menjalankan inferensi *real-time* menggunakan `onnxruntime` (`CPUExecutionProvider`) dan OpenCV pada zona deteksi (**ROI**) berukuran `300 x 300` piksel di tengah frame kamera (`640 x 480`).

### Fitur Utama
- **Deteksi Foreground Tahan Auto-Exposure (`compute_fg_mask_and_ratio`)**: Menggabungkan selisih luminansi LAB terkompensasi median (`l_diff > 16.0`), selisih krominansi (`ab_diff > 14.0`), serta selisih gradien tepi Sobel (`edge_diff > 35.0`) dengan operasi morfologi (*open* & *close*) sehingga tetap akurat untuk objek reflektif (logam) maupun bening (kaca/plastik).
- **State Machine Stabil**:
  - **IDLE**: Kotak kosong (`fg_ratio < 0.04`). Referensi background beradaptasi perlahan saat kotak benar-benar kosong dan diam.
  - **OBJEK BERGERAK / MENSTABILKAN FOKUS**: Saat objek masuk (`fg_ratio >= 0.075`) namun masih bergerak (`motion_ratio > 0.035`), buffer probabilitas di-reset dan sistem menunggu `3` frame stabil sebelum memprediksi.
  - **ACTIVE CLASSIFICATION**: Melakukan prapemrosesan (RGB, CLAHE jika `use_clahe=True`, resize `224x224`, normalisasi ImageNet), inferensi ONNX, dan *temporal smoothing* rata-rata `7` frame stabil terakhir.
- **Ambang Batas Confidence per Kelas (`CLASS_THRESHOLDS`)**:
  - `Kaca`: `0.52` | `Kertas`: `0.65` | `Logam`: `0.62` | `Plastik`: `0.58` | `Residu`: `0.62`
  - Jika tidak ada kelas yang memenuhi ambang batas, hasil ditampilkan sebagai `Tidak Yakin / Asing`.

### Kontrol Keyboard
- **`b`** — Kalibrasi ulang referensi background (tekan saat kotak ROI kosong).
- **`m`** — Tampilkan atau sembunyikan *mask* deteksi foreground di pojok kanan bawah.
- **`q`** — Keluar dari aplikasi.

---

## Skrip Pengolahan Dataset Pendukung

1. **`ambilgambar.py`**: Mengambil foto objek baru via webcam di dalam ROI `300x300` ke `data/raw_custom/<kelas>` dengan mode *burst* (maksimal 15 foto per tekan `SPASI`).
2. **`Kelompokan_kelas.py`**: Memetakan sub-kategori sampah (misalnya `botol_kaca`, `struk`, dll.) dari `dataset_UAS.zip` ke 5 kelas utama sekaligus melewati file duplikat berdasarkan hash MD5.
3. **`split_data.py`**: Membersihkan dan membagi `dataset.zip` secara *stratified* menjadi `dataset_clean.zip`.
4. **`merge_data.py`**: Menggabungkan dataset lama dan baru menjadi `dataset_gabungan.zip` dengan proporsi 85% Train dan 15% Validasi.

---

## Instalasi & Cara Menjalankan

### 1. Persiapan Environment

```bash
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi Klasifikasi Real-Time

Sebelum menjalankan `test_klasifikasi.py`, pastikan path `ONNX_PATH` dan `META_PATH` pada baris 13–14 sudah mengarah ke lokasi file di folder proyek ini (misalnya `Path("best_model(2).onnx")` dan `Path("model_metadata(2).json")`), serta sesuaikan `CAMERA_INDEX` (`0` untuk webcam bawaan, `1` untuk webcam eksternal):

```bash
python test_klasifikasi.py
```

### 3. Melatih Ulang Model (Opsional)

Untuk melatih ulang atau membandingkan arsitektur model menggunakan `dataset_gabungan.zip`, jalankan `training_data_sampah.ipynb` melalui Jupyter/Google Colab, atau sesuaikan baris `!pip` dan `display()` pada `training_data_sampah.py` lalu jalankan:

```bash
python training_data_sampah.py
```

### 4. Video Pengujian

URL = https://youtu.be/L_xnpHOcRQA?si=yAAxvXHGPG3HLVdo
