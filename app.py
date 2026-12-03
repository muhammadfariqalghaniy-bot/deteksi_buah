"""
Aplikasi inference deteksi buah (Pisang, Manggis, Rambutan)
Model A : YOLO11s       (yolo_best.pt)
Model B : Faster R-CNN  (frcnn_best.pth)

Bobot dicari di folder weights/. Jika belum ada, diunduh otomatis dari
Hugging Face Hub (HF_REPO di bawah).

Jalankan:  streamlit run app.py
"""
import io
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

# --------------------------------------------------------------------------
# Konfigurasi
# --------------------------------------------------------------------------
HF_REPO = "username/deteksi-buah"  # <-- GANTI dengan repo Hugging Face Anda

BASE_DIR = Path(__file__).parent
WEIGHTS_DIR = BASE_DIR / "weights"
YOLO_PATH = WEIGHTS_DIR / "yolo_best.pt"
FRCNN_PATH = WEIGHTS_DIR / "frcnn_best.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Warna per class (RGB)
PALETTE = [(255, 190, 0), (200, 40, 40), (40, 120, 220), (30, 160, 80), (150, 60, 200)]

st.set_page_config(page_title="Deteksi Buah", page_icon="🍌", layout="wide")


# --------------------------------------------------------------------------
# Bobot: pakai file lokal bila ada, jika tidak unduh dari Hugging Face
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Mengunduh bobot model (hanya sekali)...")
def ensure_weights(filename: str) -> str:
    path = WEIGHTS_DIR / filename
    if path.exists():
        return str(path)
    from huggingface_hub import hf_hub_download

    WEIGHTS_DIR.mkdir(exist_ok=True)
    hf_hub_download(repo_id=HF_REPO, filename=filename, local_dir=WEIGHTS_DIR)
    return str(path)


# --------------------------------------------------------------------------
# Loader model (di-cache agar tidak dimuat ulang tiap interaksi)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat YOLO...")
def load_yolo(path: str):
    from ultralytics import YOLO

    model = YOLO(path)
    return model, [model.names[i] for i in sorted(model.names)]


@st.cache_resource(show_spinner="Memuat Faster R-CNN...")
def load_frcnn(path: str):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn

    # weights_only=False karena checkpoint berisi list 'classes'.
    # Aman hanya untuk file milik sendiri.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    classes = list(ckpt["classes"])
    cat_ids = list(ckpt.get("cat_ids", range(1, len(classes) + 1)))
    imgsz = int(ckpt.get("imgsz", 512))

    # +1 untuk background. min_size/max_size mengikuti imgsz saat training
    # (ASUMSI: training memakai ukuran ini; sesuaikan jika berbeda).
    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=len(classes) + 1,
        min_size=imgsz,
        max_size=imgsz,
        box_score_thresh=0.01,  # difilter ulang oleh slider
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    label_to_name = {cid: classes[i] for i, cid in enumerate(cat_ids)}
    return model, classes, label_to_name


# --------------------------------------------------------------------------
# Inference -> daftar deteksi seragam: [(x1, y1, x2, y2, nama_class, skor), ...]
# --------------------------------------------------------------------------
def infer_yolo(model, img_rgb: np.ndarray, conf: float):
    res = model.predict(img_rgb, conf=conf, imgsz=512, device=DEVICE, verbose=False)[0]
    dets = []
    for b in res.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        dets.append((x1, y1, x2, y2, model.names[int(b.cls)], float(b.conf)))
    return dets


@torch.inference_mode()
def infer_frcnn(bundle, img_rgb: np.ndarray, conf: float):
    model, _, label_to_name = bundle
    t = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255).to(DEVICE)
    out = model([t])[0]
    dets = []
    for box, lab, sc in zip(out["boxes"].cpu(), out["labels"].cpu(), out["scores"].cpu()):
        if float(sc) >= conf:
            x1, y1, x2, y2 = box.tolist()
            dets.append((x1, y1, x2, y2, label_to_name.get(int(lab), str(int(lab))), float(sc)))
    return dets


def run_model(model_choice: str, img_rgb: np.ndarray, conf: float):
    """Return (detections, class_names, inference_seconds)."""
    if model_choice.startswith("Model A"):
        model, names = load_yolo(str(YOLO_PATH))
        t0 = time.perf_counter()
        dets = infer_yolo(model, img_rgb, conf)
    else:
        bundle = load_frcnn(str(FRCNN_PATH))
        names = bundle[1]
        t0 = time.perf_counter()
        dets = infer_frcnn(bundle, img_rgb, conf)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return dets, names, time.perf_counter() - t0


# --------------------------------------------------------------------------
# Visualisasi
# --------------------------------------------------------------------------
def draw(img_rgb: np.ndarray, dets, class_names):
    out = img_rgb.copy()
    h, w = out.shape[:2]
    thick = max(2, round(0.003 * max(h, w)))
    scale = max(0.5, 0.0007 * max(h, w))
    for x1, y1, x2, y2, name, sc in dets:
        idx = class_names.index(name) if name in class_names else 0
        color = PALETTE[idx % len(PALETTE)]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, thick)
        label = f"{name} {sc:.2f}"
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        y_top = max(p1[1] - th - bl - 4, 0)
        cv2.rectangle(out, (p1[0], y_top), (p1[0] + tw + 4, y_top + th + bl + 4), color, -1)
        cv2.putText(out, label, (p1[0] + 2, y_top + th + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), max(1, thick - 1), cv2.LINE_AA)
    return out


def to_png_bytes(img_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return buf.getvalue()


def show_result(img_rgb, model_choice, conf, key):
    dets, names, dt = run_model(model_choice, img_rgb, conf)
    annotated = draw(img_rgb, dets, names)

    col_img, col_info = st.columns([3, 1])
    with col_img:
        st.image(annotated, caption="Hasil deteksi")
    with col_info:
        st.metric("Total objek", len(dets))
        st.metric("Waktu inferensi", f"{dt * 1000:.0f} ms")
        st.caption(f"Device: {DEVICE}")
        counts = Counter(d[4] for d in dets)
        st.markdown("**Jumlah per class**")
        for n in names:  # tampilkan semua class, termasuk yang 0
            st.write(f"- {n}: **{counts.get(n, 0)}**")
        st.download_button("⬇️ Unduh hasil (PNG)", to_png_bytes(annotated),
                           file_name="hasil_deteksi.png", mime="image/png", key=f"dl_{key}")


def load_upload(file) -> np.ndarray:
    return np.array(Image.open(file).convert("RGB"))


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.title("Deteksi Buah: Pisang, Manggis, Rambutan")

with st.sidebar:
    st.header("Pengaturan")
    model_choice = st.radio("Model", ["Model A - YOLO11s", "Model B - Faster R-CNN"])
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    st.caption(f"Device: **{DEVICE}**")

# Pastikan bobot model terpilih tersedia (lokal atau unduh dari HF)
weight_file = "yolo_best.pt" if model_choice.startswith("Model A") else "frcnn_best.pth"
try:
    ensure_weights(weight_file)
except Exception as e:
    st.error(
        f"Bobot `{weight_file}` tidak ditemukan di `weights/` dan gagal diunduh dari "
        f"Hugging Face (`{HF_REPO}`).\n\nDetail: {e}"
    )
    st.stop()

# --------------------------------------------------------------------------
# Tab input
# --------------------------------------------------------------------------
tab_up, tab_cam, tab_rt = st.tabs(["📁 Upload gambar", "📷 Foto webcam", "🎥 Webcam real-time"])

with tab_up:
    files = st.file_uploader("Seret & lepas atau pilih gambar", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True)
    for i, f in enumerate(files or []):
        st.subheader(f.name)
        show_result(load_upload(f), model_choice, conf, key=f"up{i}")

with tab_cam:
    shot = st.camera_input("Ambil foto")
    if shot is not None:
        show_result(load_upload(shot), model_choice, conf, key="cam")

with tab_rt:
    try:
        import av
        from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer
    except ImportError:
        st.info("Fitur ini butuh `streamlit-webrtc` dan `av` (opsional, lihat requirements.txt).")
    else:
        st.caption("Real-time paling layak dengan Model A (YOLO). Faster R-CNN di CPU umumnya terlalu lambat. "
                   "Di hosting publik fitur ini bisa gagal tanpa TURN server.")

        class Processor(VideoProcessorBase):
            def __init__(self):
                self.model_choice = model_choice
                self.conf = conf

            def recv(self, frame):
                img = frame.to_ndarray(format="rgb24")
                dets, names, _ = run_model(self.model_choice, img, self.conf)
                return av.VideoFrame.from_ndarray(draw(img, dets, names), format="rgb24")

        ctx = webrtc_streamer(
            key="realtime",
            video_processor_factory=Processor,
            rtc_configuration=RTCConfiguration(
                {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
            ),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        if ctx.video_processor:  # sinkronkan slider/model ke thread video
            ctx.video_processor.conf = conf
            ctx.video_processor.model_choice = model_choice
