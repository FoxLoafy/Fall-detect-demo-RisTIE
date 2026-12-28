# 🚨 Real-Time Fall Detection Web App (End-to-End AI Deployment)

Aplikasi web publik berbasis **Computer Vision** untuk mendeteksi insiden **orang terjatuh/pingsan (*fall detection*)** secara otomatis dari video rekaman CCTV maupun siaran langsung webcam. Proyek ini dibuat sebagai **Tugas Besar Training Ristie: End-to-End AI Web Deployment**, yang mengintegrasikan proses pelatihan model Deep Learning (`YOLO26n`), optimasi inferensi (`ONNX Runtime`), pengembangan antarmuka web (`Streamlit` + `WebRTC`), dan *deployment* global ke cloud.

- 🌐 **Live Demo (Website Publik):** [https://fall-detect-demo-ristie.streamlit.app/](https://fall-detect-demo-ristie.streamlit.app/)
- 📂 **Repository GitHub:** [https://github.com/FoxLoafy/Fall-detect-demo-RisTIE/](https://github.com/FoxLoafy/Fall-detect-demo-RisTIE/)

---

## 📌 Fitur Utama Website

1. **Dual Mode Input:**
   - **Upload Video (`.mp4`, `.avi`, `.mov`):** Memproses seluruh frame video secara berurutan, menampilkan *live preview* setiap 5 frame, *progress bar* waktu nyata, serta tombol unduh video hasil anotasi.
   - **Live Webcam (`streamlit-webrtc`):** Menjalankan deteksi langsung dari kamera browser pengguna menggunakan protokol WebRTC secara *asynchronous*.
2. **Parameter Deteksi Interaktif (Sidebar):**
   - **Confidence Threshold** (`0.15 – 0.80`, default `0.35`): Batas minimal keyakinan deteksi orang.
   - **Kecepatan Jatuh (`H/W` per detik)** (`0.5 – 2.5`, default `1.1`): Menentukan seberapa cepat transisi postur agar dianggap jatuh (bukan tiduran pelan).
   - **Max Box Area Ratio** (`0.30 – 0.90`, default `0.45`): Menghindari *false alarm* saat objek terlalu dekat dengan kamera.
   - **Konfirmasi Frame `LYING`** (`1 – 8`, default `4`): Jumlah frame beruntun dalam kondisi berbaring sebelum alarm `FALL` dinyatakan valid.
   - **Reset ke Default:** Mengembalikan seluruh slider ke nilai awal melalui `st.session_state`.
3. **Log Kejadian & Snapshot Bukti:** Mencatat **satu kali di awal kejadian** per ID orang lengkap dengan *timestamp* (`HH:MM:SS`), Track ID, nilai *confidence*, tabel log (`pandas`), dan tangkapan layar (*snapshot*) bukti kejadian.
4. **Minim False Alarm:** Menggunakan kombinasi *object tracking* (IoU + jarak pusat), *EMA smoothing* rasio tinggi/lebar (`H/W`), serta *cooldown* pencatatan alarm.

---

## 🏗️ Arsitektur Sistem & Alur Jaringan

### 1. Diagram Arsitektur End-to-End

```text
[User Browser (HTTPS)]
   │
   ├── (Mode 1: Upload Video) HTTP POST (multipart/form-data)
   │      └──▶ Streamlit Server (app.py)
   │             └──▶ cv2.VideoCapture (tempfile) ──▶ FallDetector.process_frame()
   │                    └──▶ ONNX Runtime (CPUExecutionProvider: best_Fall_Detect.onnx)
   │                           └──▶ Return Annotated Video (.mp4), Log Table & Snapshots
   │
   └── (Mode 2: Live Webcam) WebRTC Signaling & STUN (stun:stun.l.google.com:19302)
          └──▶ video_frame_callback (av.VideoFrame -> BGR ndarray)
                 └──▶ FallDetector.process_frame() (async_processing=True)
                        └──▶ Streaming Frame Beranotasi kembali ke Browser
```

### 2. Penjelasan Alur Jaringan & Deployment
- **Komunikasi HTTP & HTTPS:** Pengguna mengakses aplikasi melalui URL publik HTTPS yang disediakan oleh **Streamlit Community Cloud**. Saat mengunggah video, browser mengirimkan data biner melalui `HTTP POST` ke server aplikasi, lalu server menyimpan file sementara dengan `tempfile` dan mengembalikan respons berupa progres UI, gambar pratinjau, tabel log, serta file `.mp4` hasil deteksi.
- **Komunikasi Real-Time WebRTC:** Pada mode webcam, koneksi *peer-to-peer* dibantu oleh server **STUN** publik Google (`stun:stun.l.google.com:19302`) untuk menembus NAT/firewall jaringan pengguna, menggunakan mode `WebRtcMode.SENDRECV` (kirim video mentah, terima video beranotasi).
- **Port Binding & Cloud Deployment:** Seluruh dependensi Python (`requirements.txt`), kode web (`app.py`), modul inferensi (`fall_detector.py`), dan bobot model (`models/best_Fall_Detect.onnx`) di-push ke repository GitHub. Platform cloud otomatis melakukan instalasi paket, menjalankan server Streamlit, dan mengekspos port internal aplikasi ke domain publik HTTPS.
- **Catatan Performa Web:** Inferensi pada *free tier* Streamlit Community Cloud berjalan di **CPU** (`CPUExecutionProvider`). Oleh karena itu, mode webcam dapat mengalami *delay* sekitar ±3 detik akibat keterbatasan CPU server dan latensi jaringan WebRTC. Untuk mode upload disarankan menggunakan video berdurasi pendek (10–60 detik).

---

## 🧪 Pipeline Pelatihan Model (8 Tahap di Google Colab)

Model AI dilatih sendiri menggunakan GPU **Tesla T4** di Google Colab dengan framework **Ultralytics YOLO (`yolo26n.pt`)** melalui 8 tahapan terstruktur:

| Tahap | Nama Proses | Penjelasan Ringkas |
| :--- | :--- | :--- |
| **1** | **Cek GPU Ready** | Instalasi/pembaruan pustaka `ultralytics` dan `kagglehub`, serta verifikasi ketersediaan akselerasi GPU (`torch.cuda.is_available()` → Tesla T4). |
| **2** | **Download 3 Dataset** | Mengunduh 3 dataset dari Kaggle secara otomatis menggunakan fungsi cache `get_dataset()` agar tidak mengunduh ulang: `uttejkumarkandagatla/fall-detection-dataset` (Dataset 1), `simuletic/cctv-incident-dataset-fall-and-lying-down-detection` (Dataset 2), dan `payutch/fall-video-dataset` (Dataset 3 - video). |
| **3** | **Cek Struktur & ID Kelas** | Memeriksa hierarki folder (kedalaman `level <= 3`) serta memindai ID kelas di file label `.txt`. Dataset 1 memiliki ID `[0, 1, 2]` (374 train, 111 val), Dataset 2 memiliki ID `[0, 1]` (111 gambar & 111 label), sedangkan Dataset 3 berupa kumpulan video `Fall` (3.140 video) dan `No_Fall` (3.848 video) tanpa label bounding box. |
| **4** | **Penggabungan Dataset 1 & 2** | Memverifikasi kesesuaian `dataset.yaml` Dataset 2 (`0: laying`, `1: standing`), lalu menyalin dan menggabungkan kedua dataset ke `/content/merged_fall_dataset`. Dataset 2 dibagi otomatis **80% train / 20% val** (`random.seed(42)`). File diberi awalan `ds1_` dan `ds2_` agar tidak bentrok. Total data: **462 train, 134 val** (DS1: 374/111, DS2: 88/23). |
| **5** | **Pembuatan `data.yaml`** | Membuat konfigurasi dataset `/content/data.yaml` yang menunjuk ke folder train/val gabungan dengan `nc: 3` (`0: lying`, `1: standing`, `2: sitting`). |
| **6** | **Training `yolo26n.pt`** | Melatih model (`name="fall_detection_model_v2"`) dengan `epochs=60`, `imgsz=640`, `batch=16`, `patience=15` (*early stopping*), dan optimizer `AdamW`. Training berhenti otomatis di **epoch 55** (durasi **0,178 jam**) karena tidak ada peningkatan signifikan dalam 15 epoch terakhir; bobot terbaik diambil dari **epoch 40** (`best.pt`, **5,5 MB**). |
| **7** | **Uji Model ke Dataset 3 (Opsional)** | Mengambil sampel acak 1 video `Fall` (`S_M_240.mp4`) dan 1 video `No_Fall` (`C_M_34_resized.mp4`) dari Dataset 3 (`Raw_Video`), menjalankan prediksi (`conf=0.30`, `stream=True`), lalu mengunduh hasilnya (`.avi`) untuk inspeksi visual di lokal. |
| **8** | **Export ke ONNX & Download** | Mengekspor `best.pt` menjadi format portabel **ONNX** (`imgsz=416`, opset 18, graf disederhanakan dari 405 ke 368 node) menghasilkan `best.onnx` (**9,3 MB**, output shape `(1, 7, 3549)`). Kedua file bobot (`best.onnx` dan `best.pt`) diunduh untuk kebutuhan integrasi web. |

### 📊 Hasil Evaluasi Validasi Model Terbaik (Epoch 40)
Evaluasi pada **134 gambar validasi (137 *instances*)** dengan kecepatan GPU `1.3ms preprocess, 3.2ms inference, 2.8ms postprocess`:

| Kelas | Images | Instances | Precision (P) | Recall (R) | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Classes** | **134** | **137** | **0.841** | **0.795** | **0.839** | **0.636** |
| `lying` | 95 | 95 | 0.971 | 0.926 | 0.970 | 0.806 |
| `standing` | 22 | 23 | 0.846 | 0.826 | 0.862 | 0.556 |
| `sitting` | 19 | 19 | 0.705 | 0.632 | 0.684 | 0.546 |

> **Alasan menggunakan ONNX (`imgsz=416`):** Format `.onnx` memungkinkan inferensi dijalankan langsung oleh `onnxruntime` tanpa harus memasang PyTorch/Ultralytics yang berat di server cloud. Ini membuat proses *deployment* lebih cepat, ukuran container jauh lebih ringan, dan penggunaan RAM tetap aman.

---

## 🔍 Bedah Kode Inti

### 1. Preprocessing Data (`letterbox` & Normalisasi di `fall_detector.py`)
Agar gambar tidak terdistorsi saat dimasukkan ke model berukuran `416×416`, setiap frame diubah ukurannya dengan mempertahankan rasio aspek asli lalu diberi *padding* abu-abu `(114, 114, 114)`:

```python
def letterbox(img, new_w, new_h, color=(114, 114, 114)):
    h, w = img.shape[:2]
    scale = min(new_w / w, new_h / h)
    rw, rh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)

    dw, dh = (new_w - rw) / 2.0, (new_h - rh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, dw, dh
```
Selanjutnya pada `detect_onnx()`, gambar dikonversi dari **BGR ke RGB**, dinormalisasi ke rentang `[0, 1]`, lalu diubah format sumbunya dari `HWC` menjadi `NCHW` (`(1, 3, 416, 416)`):
```python
blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]
```

### 2. Pemanggilan / Inferensi Model & Post-processing (`fall_detector.py`)
Model dimuat satu kali menggunakan `onnxruntime.InferenceSession` dengan `CPUExecutionProvider`. Setelah inferensi dijalankan, output didekodekan, dikembalikan ke skala piksel asli (mengurangi `dw/dh` dan membagi `scale`), lalu disaring dengan **Non-Maximum Suppression (`cv2.dnn.NMSBoxes`)** serta filter ukuran kotak minimal (`min_box_area_ratio`).

```python
outputs = self.session.run(None, {self.input_name: blob})[0]
preds = np.squeeze(outputs)
# ... decoding bounding box [cx, cy, w, h] -> [x1, y1, bw, bh] ...
indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, self.conf_thr, self.iou_thr)
```

### 3. Logika Tracking & Validasi Insiden `FALL` (`fall_detector.py`)
Berbeda dari deteksi statis satu frame, `process_frame()` menambahkan lapisan logika temporal agar sistem tahan *false alarm*:
- **Tracking ID Global:** Mencocokkan kotak antar-frame berdasarkan skor gabungan `IoU` (`min_iou_match=0.15`) dan jarak pusat (`match_dist_ratio=0.20`).
- **EMA Smoothing & Klasifikasi Postur:** Rasio tinggi/lebar (`H/W`) dihaluskan dengan `ema_alpha=0.35`, lalu dipetakan menjadi:
  - `UP` (Hijau): `H/W > 1.60`
  - `BENDING` (Kuning): `0.80 ≤ H/W ≤ 1.60`
  - `LYING` (Oranye): `H/W < 0.80`
- **Validasi `FALL` (Merah):** Hanya terpicu jika **seluruh syarat terpenuhi**:
  1. Postur saat ini `LYING` selama `lying_confirm_frames` berturut-turut.
  2. Dalam jendela waktu `1.2` detik sebelumnya (`fall_window`), objek pernah berstatus `UP`.
  3. Penurunan rasio `H/W` ≥ `0.55` dengan kecepatan jatuh ≤ `-fall_speed_thr` (`H/W` per detik).
  4. Pusat vertikal kotak turun minimal `6%` dari tinggi frame (`fall_min_dy_ratio=0.06`).
  5. Area kotak tidak terlalu besar/dekat kamera (`max_box_area_ratio`) dan tidak melonjak mendadak akibat kotak tergabung (`max_area_jump=1.7`).

### 4. Routing Web, Caching Resource & Callback (`app.py`)
- **Caching Model:** `@st.cache_resource` memastikan file `.onnx` hanya dimuat **sekali** ke memori server, bukan setiap kali user menggeser slider atau me-refresh interaksi.
- **Mode Upload Video:** File video disimpan sementara dengan `tempfile.NamedTemporaryFile`, diproses per frame oleh `detector.process_frame()`, dirender kembali dengan `cv2.VideoWriter` (`mp4v`), lalu disajikan sebagai tombol download, tabel `pandas`, dan galeri *snapshot*.
- **Mode Webcam Real-Time:** `webrtc_streamer()` menerima objek `av.VideoFrame`, mengonversinya menjadi array OpenCV (`bgr24`), memprosesnya secara asinkron di `video_frame_callback`, dan mengembalikannya sebagai `av.VideoFrame` ke browser.

```python
@st.cache_resource
def load_detector(model_path: str):
    return FallDetector(model_path=model_path)

def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    img = frame.to_ndarray(format="bgr24")
    annotated, _ = detector.process_frame(img, time.time())
    return av.VideoFrame.from_ndarray(annotated, format="bgr24")
```

---

## 📁 Struktur Repository

```text
├── app.py                         # Antarmuka web Streamlit (Upload Video & WebRTC)
├── fall_detector.py               # Modul inferensi ONNX, tracking ID, dan validasi FALL
├── models/
│   └── best_Fall_Detect.onnx      # Bobot model hasil export ONNX (imgsz=416)
├── training/
│   └── train_fall_detection.ipynb # Notebook Google Colab (8 tahap training & export)
├── requirements.txt               # Daftar dependensi untuk deployment cloud
└── README.md                      # Dokumentasi proyek
```

---

## 💻 Cara Menjalankan Secara Lokal

1. **Clone repository:**
   ```bash
   git clone [https://github.com/FoxLoafy/Fall-detect-demo-RisTIE.git](https://github.com/FoxLoafy/Fall-detect-demo-RisTIE.git)
   cd Fall-detect-demo-RisTIE
   ```
2. **Install dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Dependensi utama: `streamlit`, `onnxruntime`, `opencv-python-headless`, `numpy`, `pandas`, `streamlit-webrtc`, `av`)*
3. **Jalankan aplikasi:**
   ```bash
   streamlit run app.py
   ```
4. Buka URL lokal yang muncul di terminal (biasanya `http://localhost:8501`).
