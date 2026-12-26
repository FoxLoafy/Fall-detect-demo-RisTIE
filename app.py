import tempfile
import time
from pathlib import Path
import av
import cv2
import pandas as pd
import streamlit as st
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer
from fall_detector import FallDetector

st.set_page_config(page_title="Fall Detector Demo", layout="wide")

MODEL_PATH = Path(__file__).parent / "models" / "best_Fall_Detect.onnx"

RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# Nilai default parameter (sama seperti sebelumnya)
DEFAULTS = {
    "conf_thr": 0.35,
    "fall_speed_thr": 1.1,
    "max_box_area": 0.45,
    "lying_confirm": 4,
}

# Inisialisasi session_state untuk slider
for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val


def reset_defaults():
    for key, val in DEFAULTS.items():
        st.session_state[key] = val


st.title("Fall Detector Demo")
st.write("Pilih sumber video di bawah untuk mendeteksi insiden terjatuh/pingsan dan mencatat waktu kejadiannya.")

# ================= PETUNJUK & CARA KERJA =================
with st.expander("Petunjuk Penggunaan & Cara Kerja Sistem", expanded=False):
    st.markdown("""
    **Cara Kerja Fall Detection:**
    1. **Deteksi Orang (ONNX):** Setiap frame video dianalisis menggunakan model AI berformat `.onnx` untuk mendeteksi posisi orang dalam bentuk *bounding box*.
    2. **Pelacakan & Rasio Postur (`H/W`):** Sistem menghitung rasio tinggi terhadap lebar kotak (`H/W`) yang dihaluskan dengan *EMA smoothing* untuk mengelompokkan postur:
       * 🟢 **`UP` (Hijau):** Berdiri tegak (`H/W > 1.60`).
       * 🟡 **`BENDING` (Kuning):** Membungkuk/jongkok (`0.80 ≤ H/W ≤ 1.60`).
       * 🟠 **`LYING` (Oranye):** Berbaring/tergeletak (`H/W < 0.80`).
    3. **Validasi `FALL` (Merah):** Status **`FALL`** hanya dipicu jika tubuh berpindah cepat dari posisi **`UP` ke `LYING`** (penurunan rasio `H/W` dan posisi vertikal melewati ambang batas dalam waktu singkat) serta bertahan `LYING` beberapa frame beruntun. Pekerja yang sengaja tiduran pelan tetap terbaca `LYING` agar minim *false alarm*.
    4. **Pencatatan Awal Kejadian:** Waktu (`HH:MM:SS`) dan *snapshot* bukti hanya dicatat **satu kali di awal kejadian** per ID orang.

    **Tips Pengambilan Video / Kamera:**
    * **Jarak & Sudut Kamera:** Usahakan **seluruh tubuh terlihat penuh** (*head-to-toe*) baik saat berdiri maupun terjatuh, idealnya dari sudut agak tinggi (seperti CCTV).
    * **Pencahayaan:** Gunakan ruangan/area terang dan hindari gerakan kamera yang terlalu goyang agar *motion blur* minim.
    * **Durasi Video (Mode Web):** Karena inferensi berjalan di CPU server, gunakan video berdurasi pendek (misalnya 10–60 detik) agar proses analisis lebih cepat.

    **Penjelasan Singkat Parameter (Sidebar):**
    * **Confidence Threshold:** Batas keyakinan minimal deteksi kotak (makin besar makin selektif).
    * **Kecepatan Jatuh (H/W per detik):** Seberapa cepat perubahan postur agar dianggap jatuh (bukan tiduran pelan).
    * **Max Box Area Ratio:** Mengabaikan pemicu jatuh jika kotak terlalu besar/terlalu dekat lensa kamera.
    * **Konfirmasi Frame LYING:** Jumlah frame beruntun dalam posisi `LYING` sebelum alarm `FALL` dinyatakan sah.
    """)

with st.sidebar:
    st.header("Parameter Deteksi")
    conf_thr = st.slider(
        "Confidence Threshold", 0.15, 0.80, step=0.05, key="conf_thr"
    )
    fall_speed_thr = st.slider(
        "Kecepatan Jatuh (H/W per detik)", 0.5, 2.5, step=0.1, key="fall_speed_thr"
    )
    max_box_area = st.slider(
        "Max Box Area Ratio", 0.30, 0.90, step=0.05, key="max_box_area"
    )
    lying_confirm = st.slider(
        "Konfirmasi Frame LYING", 1, 8, step=1, key="lying_confirm"
    )

    st.button(
        "Reset ke Default",
        on_click=reset_defaults,
        use_container_width=True,
    )


@st.cache_resource
def load_detector(model_path: str):
    return FallDetector(model_path=model_path)


if not MODEL_PATH.exists():
    st.error(
        f"File model tidak ditemukan di `{MODEL_PATH}`. "
        "Pastikan `best_Fall_Detect.onnx` ada di dalam folder `models/`."
    )
    st.stop()

detector = load_detector(str(MODEL_PATH))

# Pilihan sumber input
input_mode = st.radio(
    "Pilih Sumber Input:",
    ["Upload Video (.mp4 / .avi / .mov)", "Buka Kamera (Webcam)"],
    horizontal=True,
)

# ================= MODE 1: UPLOAD VIDEO =================
if input_mode == "Upload Video (.mp4 / .avi / .mov)":
    uploaded = st.file_uploader(
        "Upload video CCTV (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"]
    )

    if uploaded is not None:
        detector.conf_thr = conf_thr
        detector.fall_speed_thr = fall_speed_thr
        detector.max_box_area_ratio = max_box_area
        detector.lying_confirm_frames = lying_confirm
        detector.reset()

        if st.button("Mulai Analisis Video", type="primary"):
            suffix = Path(uploaded.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
                tmp_in.write(uploaded.read())
                in_path = tmp_in.name

            cap = cv2.VideoCapture(in_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
            writer = cv2.VideoWriter(
                out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )

            progress = st.progress(0, text="Memproses video...")
            preview = st.empty()
            events = []

            frame_idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                timestamp_sec = (pos_msec / 1000.0) if pos_msec > 0 else (frame_idx / fps)

                annotated, new_events = detector.process_frame(frame, timestamp_sec)
                writer.write(annotated)
                events.extend(new_events)

                if frame_idx % 5 == 0:
                    preview.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True,
                    )

                frame_idx += 1
                progress.progress(
                    min(1.0, frame_idx / total_frames),
                    text=f"Memproses frame {frame_idx}/{total_frames} | Total Fall: {detector.fall_count}",
                )

            cap.release()
            writer.release()
            progress.empty()

            st.success(
                f"Selesai! Total kejadian jatuh/pingsan terdeteksi: **{detector.fall_count}**"
            )

            with open(out_path, "rb") as f:
                st.download_button(
                    "Download Video Hasil Deteksi (.mp4)",
                    data=f.read(),
                    file_name=f"hasil_{Path(uploaded.name).stem}.mp4",
                    mime="video/mp4",
                )

            if events:
                st.subheader("Log Kejadian Jatuh/Pingsan")
                df = pd.DataFrame([
                    {
                        "No": e["event_id"],
                        "Waktu (HH:MM:SS)": e["timestamp"],
                        "Track ID": e["track_id"],
                        "Confidence": e["confidence"],
                    }
                    for e in events
                ])
                st.dataframe(df, use_container_width=True, hide_index=True)

                st.subheader("Snapshot Bukti Kejadian")
                cols = st.columns(min(3, len(events)))
                for i, e in enumerate(events):
                    with cols[i % len(cols)]:
                        st.image(
                            e["snapshot"],
                            caption=f"Alert #{e['event_id']} — {e['timestamp']} (ID {e['track_id']})",
                            use_container_width=True,
                        )
            else:
                st.info("Tidak ada kejadian jatuh/pingsan yang terdeteksi pada video ini.")

# ================= MODE 2: BUKA KAMERA (WEBRTC) =================
else:
    st.caption(
        "Izinkan akses kamera pada browser untuk menjalankan deteksi secara langsung (berfungsi di lokal maupun web publik)."
    )
    st.warning(
        "**Catatan:** Mode webcam pada versi web publik (Streamlit Community Cloud) dapat mengalami "
        "**delay sekitar 3 detik** karena keterbatasan resource CPU server dan latensi jaringan WebRTC."
    )

    detector.conf_thr = conf_thr
    detector.fall_speed_thr = fall_speed_thr
    detector.max_box_area_ratio = max_box_area
    detector.lying_confirm_frames = lying_confirm

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        timestamp_sec = time.time()
        annotated, _ = detector.process_frame(img, timestamp_sec)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    webrtc_streamer(
        key="fall-detection-cam",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIG,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

# To run streamlit run app.py in terminal
