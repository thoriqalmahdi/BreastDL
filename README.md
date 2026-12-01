# BreastDL

**BreastDL** adalah repositori *deep learning* modular untuk tugas **klasifikasi** dan **segmentasi** citra medis payudara pada modalitas **Breast Ultrasound (USG)** dan **Breast Mammography (MG)**.

---

## 📌 Arsitektur Model

Proyek ini menyediakan dua *pipeline* utama berbasis *Transfer Learning* dengan *Partial Fine-Tuning* (membekukan seluruh bobot *backbone* kecuali blok konvolusi ke-5 / `conv5` untuk menjaga stabilitas fitur dasar sekaligus beradaptasi dengan citra medis):

### 1. Klasifikasi (`code_classification.ipynb`) — **ResNet50 + MLP**
- **Fungsi:** Mengklasifikasikan citra payudara ke dalam kategori diagnosis (`benign`, `malignant`, dan/atau `normal`).
- **Arsitektur:** 
  - *Backbone* **ResNet50** (*pre-trained* ImageNet, `include_top=False`) dengan *Global Average Pooling*.
  - *Classifier Head* berupa **3-Layer Multi-Layer Perceptron (MLP)** (`Dense(128)` $\rightarrow$ `Dense(64)` $\rightarrow$ `Dense(32)`) yang masing-masing dilengkapi `BatchNormalization`, `LeakyReLU`, dan `Dropout`, serta *output layer* `Softmax`.
- **Evaluasi:** Mendukung pelatihan standar maupun **Stratified K-Fold Cross Validation** ($K=5$) lengkap dengan laporan metrik *Accuracy*, *Macro Precision*, *Macro Recall*, dan *Macro F1-Score*.

### 2. Segmentasi (`code_segmentation.ipynb`) — **ResUNet**
- **Fungsi:** Melakukan segmentasi semantik biner untuk memisahkan area lesi/tumor (`1`) dari latar belakang (`0`).
- **Arsitektur:** 
  - *Encoder* **ResNet50** (*pre-trained* ImageNet) yang mengekstrak fitur multi-skala melalui *skip connections* (`conv1_relu`, `conv2_block3_out`, `conv3_block4_out`, `conv4_block6_out`) hingga *bottleneck* (`conv5_block3_out`).
  - *Decoder* simetris menggunakan `Conv2DTranspose` dan `Conv2D` untuk merekonstruksi *mask* ke resolusi penuh `224x224` dengan aktivasi akhir `Sigmoid`.
- **Metrik & Loss:** Menggunakan **Dice Coefficient** dan **Dice Loss**.

---

## 🖼️ Image Preprocessing

Sebelum masuk ke model, citra melalui tahapan *preprocessing* berikut:
1. **Zero-Padding Resize (`224x224`):** Mengubah ukuran citra secara proporsional mengikuti rasio aspek asli, lalu menambahkan *padding* hitam (*zero padding*) di sisi yang tersisa agar dimensi menjadi `224x224` piksel tanpa mendistorsi bentuk lesi/tumor.
2. **Contrast Enhancement (CLAHE):** Menggunakan *Contrast Limited Adaptive Histogram Equalization* (opsional melalui parameter `USE_CLAHE = True`) untuk memperjelas kontras lokal dan batas tepi jaringan pada citra USG maupun Mammografi.
3. **Normalisasi Input:** Disesuaikan dengan standar `preprocess_input` milik ResNet50.

---

## 📂 Struktur Dataset & Auto-Deteksi Kelas

Kode sudah dilengkapi fitur **auto-deteksi kelas** berdasarkan nama subfolder di dalam direktori dataset. Pengguna dapat menggunakan skenario **2 kelas** (misalnya `benign` dan `malignant`) maupun **3 kelas** (`benign`, `malignant`, dan `normal`) cukup dengan menyiapkan subfoldernya:

```text
path_ke_dataset/
├── benign/
│   ├── img_001.png
│   ├── img_001_mask.png      # Khusus untuk tugas segmentasi / ROI
│   └── ...
├── malignant/
│   ├── img_002.png
│   ├── img_002_mask.png
│   └── ...
└── normal/                   # Opsional (otomatis terdeteksi jika folder tersedia)
    ├── img_003.png
    └── ...
```

---

## 🚀 Cara Menjalankan Kode (Notebook)

Kedua *notebook* dapat dijalankan baik di **Google Colab** maupun **Jupyter Notebook (Lokal)**.

1. **Instalasi Dependensi (untuk lingkungan lokal):**
   ```bash
   pip install -r requirements.txt
   ```
2. **Penyesuaian Path Dataset:**
   - **Google Colab:** Aktifkan `drive.mount('/content/drive')` dan arahkan variabel `DRIVE_BASE_PATH` ke lokasi folder dataset di Google Drive Anda.
   - **Jupyter Notebook Lokal:** Hapus atau lewati sel `google.colab`, lalu sesuaikan variabel `DRIVE_BASE_PATH` atau `DATASET_DIR` agar mengarah ke direktori dataset lokal Anda.
3. **Konfigurasi Parameter:**
   Sesuaikan pengaturan di bagian atas *notebook* sebelum menjalankan pelatihan (seperti `SELECTED_DATASET`, `USE_CLAHE`, `TARGET_CLASSES`, dan `USE_KFOLD`), lalu jalankan seluruh sel secara berurutan (*Run All*).

---

## 🌐 Evaluasi Model via Web App (`streamlit/app_streamlit.py`)

Repositori ini juga dilengkapi antarmuka aplikasi web interaktif berbasis **Streamlit** di dalam subfolder `streamlit/` untuk mengevaluasi hasil model klasifikasi dan segmentasi secara visual menggunakan file model `.keras`.

### 1. Instalasi Dependensi Streamlit
Masuk ke subfolder `streamlit` dan pasang dependensi yang dibutuhkan:
```bash
cd streamlit
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi Web
Jalankan perintah berikut di terminal (dari dalam folder `streamlit/`):
```bash
streamlit run app_streamlit.py
```
Aplikasi akan terbuka secara otomatis di browser Anda pada alamat lokal `http://localhost:8501`.

### 3. Alur Penggunaan di Web App
1. **Pilih Tugas Evaluasi:** Tentukan mode evaluasi yang ingin dijalankan (**Klasifikasi** atau **Segmentasi**).
2. **Muat Model (`.keras`):** Otomatis mendeteksi file model terlatih berekstensi `.keras` yang dihasilkan dari proses pelatihan *notebook*.
3. **Unggah Citra Uji:** Masukkan citra payudara (USG atau Mammografi) berformat `.png`, `.jpg`, atau `.jpeg`. Citra akan otomatis diproses menggunakan *zero-padding resize* (`224x224`) dan opsi *preprocessing* yang sesuai sebelum diprediksi.
4. **Lihat Hasil Evaluasi:** 
   - **Klasifikasi:** Menampilkan kelas prediksi beserta distribusi probabilitas (*confidence score*) untuk setiap kelas.
   - **Segmentasi:** Menampilkan perbandingan citra asli, *predicted mask* biner area lesi/tumor, serta visualisasi *overlay* pada citra medis.

---

## 💾 Penjelasan Output Model (`.keras`)

Setelah proses pelatihan selesai, model dengan performa validasi terbaik akan disimpan secara otomatis ke penyimpanan dalam format standar Keras v3 berekstensi **`.keras`** (contoh: `best_resnet50_ugm_mg.keras`).

File `.keras` merupakan paket arsip tunggal yang menyimpan secara utuh:
1. **Arsitektur Model:** Konfigurasi lengkap seluruh *layer*, *skip connections*, dan fungsi aktivasi.
2. **Bobot Terlatih (*Weights*):** Parameter terbaik hasil *fine-tuning* selama proses pelatihan.
3. **Konfigurasi Kompilasi:** Pengaturan *optimizer*, *loss function*, dan metrik evaluasi.

### Memuat Kembali Model untuk Inferensi / Evaluasi (XAI):
- **Model Klasifikasi:**
  ```python
  import tensorflow as tf

  model = tf.keras.models.load_model("best_resnet50_ugm_mg.keras")
  predictions = model.predict(X_test)
  ```
- **Model Segmentasi (dengan *custom objects*):**
  ```python
  import tensorflow as tf

  model = tf.keras.models.load_model(
      "best_resunet_model.keras",
      custom_objects={"dice_coef": dice_coef, "dice_loss": dice_loss}
  )
  mask_pred = model.predict(X_test)
  ```