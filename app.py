import streamlit as st
import base64
import cv2
from pathlib import Path
from datetime import datetime

from ultralytics import YOLO
from utils.detector import run_detection
from utils.report import generate_report
from utils.vgg_refiner import refine_class   # ✅ NEW (VGG16 refinement)

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="AMWDS – Automated Medical Waste Detection System",
    layout="wide"
)

BASE = Path(__file__).resolve().parent
OUTPUTS = BASE / "outputs"
ASSETS = BASE / "assets"
MODELS = BASE / "models"

OUTPUTS.mkdir(exist_ok=True)

# -------------------------------------------------
# LOAD YOLO ONCE (IMPORTANT)
# -------------------------------------------------
YOLO_MODEL = YOLO(str(MODELS / "best.pt"))

# -------------------------------------------------
# BACKGROUND IMAGE
# -------------------------------------------------
def add_bg(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

bg_image = ASSETS / "ambulance_bg.jpg"
if bg_image.exists():
    add_bg(bg_image)

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown(
    """
    <h1 style="color:white; text-shadow:2px 2px 4px black;">
    🩺 AMWDS – Automated Medical Waste Detection System
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <p style="color:white; font-size:18px;">
    Real-time detection • Evidence logging • Compliance reporting • Healthcare safety
    </p>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.title("⚙️ AMWDS Controls")

mode = st.sidebar.radio(
    "Select Mode",
    [
        "Live Camera (YOLO)",
        "Upload Image (YOLO + VGG16)",
        "Upload Video (YOLO)"
    ]
)

# -------------------------------------------------
# CREATE RUN DIRECTORY
# -------------------------------------------------
run_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
run_dir = OUTPUTS / f"run_{run_time}"

# =================================================
# LIVE CAMERA (YOLO)
# =================================================
if mode == "Live Camera (YOLO)":
    st.subheader("📹 Live Camera Detection")

    if st.button("▶ Start Live Detection", key="live_start"):
        run_dir.mkdir(parents=True, exist_ok=True)

        with st.spinner("Running live detection... Press Q to stop"):
            csv_path = run_detection(0, run_dir)
            chart, pdf = generate_report(run_dir)

        st.success("✅ Live detection completed")

        if chart and chart.exists():
            st.image(str(chart), caption="Detection Summary")

        if pdf and pdf.exists():
            with open(pdf, "rb") as f:
                st.download_button(
                    "📄 Download PDF Report",
                    f,
                    file_name="AMWDS_Report.pdf",
                    mime="application/pdf"
                )

# =================================================
# IMAGE UPLOAD (YOLO + VGG16) ✅ MAIN FIX
# =================================================
elif mode == "Upload Image (YOLO + VGG16)":
    st.subheader("🖼 Upload Image – Detection + Refinement")

    img = st.file_uploader(
        "Upload medical waste image",
        type=["jpg", "png", "jpeg"]
    )

    if img:
        run_dir.mkdir(parents=True, exist_ok=True)
        img_path = run_dir / img.name

        with open(img_path, "wb") as f:
            f.write(img.read())

        frame = cv2.imread(str(img_path))

        results = YOLO_MODEL(
            frame,
            conf=0.25,
            iou=0.65,
            verbose=False
        )

        detected_any = False

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                # 🔥 FINAL CLASS FROM VGG16
                final_label, final_conf = refine_class(crop)
                detected_any = True

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{final_label} {final_conf:.2f}",
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        st.image(frame, caption="Final Output (YOLO + VGG16)")

        if not detected_any:
            st.warning("⚠️ No medical waste detected in the image")

# =================================================
# VIDEO UPLOAD (YOLO)
# =================================================
elif mode == "Upload Video (YOLO)":
    st.subheader("🎥 Upload Video Detection")

    video = st.file_uploader(
        "Upload video file",
        type=["mp4", "avi", "mov"]
    )

    if video:
        run_dir.mkdir(parents=True, exist_ok=True)
        video_dir = run_dir / "videos"
        video_dir.mkdir(exist_ok=True)

        video_path = video_dir / video.name
        with open(video_path, "wb") as f:
            f.write(video.read())

        st.video(str(video_path))

        if st.button("▶ Run Video Detection", key="video_detect"):
            with st.spinner("Processing video..."):
                csv_path = run_detection(str(video_path), run_dir)
                chart, pdf = generate_report(run_dir)

            st.success("✅ Video detection completed")

            if chart and chart.exists():
                st.image(str(chart), caption="Detection Summary")

            if pdf and pdf.exists():
                with open(pdf, "rb") as f:
                    st.download_button(
                        "📄 Download PDF Report",
                        f,
                        file_name="AMWDS_Report.pdf",
                        mime="application/pdf"
                    )

# -------------------------------------------------
# FOOTER – WHO RULES
# -------------------------------------------------
st.markdown(
    """
    <hr>
    <h3 style="color:white;">🌍 WHO Medical Waste Disposal Guidelines</h3>
    <ul style="color:white; font-size:16px;">
        <li><b>Syringe</b>: Yellow container – Incineration</li>
        <li><b>Mask</b>: Yellow bag – Incineration</li>
        <li><b>Glove</b>: Red bag – Autoclaving</li>
        <li><b>IV Bottle</b>: Red container – Recycling</li>
        <li><b>Pill Strip</b>: Blue container – Recycling</li>
        <li><b>Cotton Bandage</b>: Yellow bag – Incineration</li>
    </ul>
    """,
    unsafe_allow_html=True
)
