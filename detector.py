import cv2
import csv
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict, deque
from ultralytics import YOLO

from utils.vgg_refiner import refine_class

# =========================
# PATHS
# =========================
BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "best.pt"

model = YOLO(str(MODEL_PATH))
CLASS_NAMES = model.names

# =========================
# SAFE CLASS THRESHOLDS
# =========================
CONF_THRESH = {
    "Syringe": 0.45,
    "Mask": 0.40,
    "Glove": 0.35,
    "Cotton_Bandage": 0.30,
    "IV_Bottle": 0.25,
    "Pill_Strip": 0.25
}

GRID = 80
MIN_FRAMES = 4   # 🔒 stability frames

# =========================
# MAIN DETECTION
# =========================
def run_detection(source, run_dir):
    run_dir = Path(run_dir)

    snap_dir = run_dir / "snapshots"
    video_dir = run_dir / "videos"
    log_dir = run_dir / "logs"

    snap_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    csv_path = log_dir / "detections.csv"

    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["Date", "Time", "Class", "Confidence"])

    cap = cv2.VideoCapture(source)

    width, height = 640, 480
    out = cv2.VideoWriter(
        str(video_dir / "evidence.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        20,
        (width, height)
    )

    # 🔒 STABILITY MEMORY
    class_history = defaultdict(lambda: deque(maxlen=MIN_FRAMES))
    conf_history = defaultdict(lambda: deque(maxlen=MIN_FRAMES))
    confirmed = set()

    print("🎥 Stable Detection Started (Press Q to stop)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (width, height))

        results = model(
            frame,
            conf=0.20,
            iou=0.65,
            imgsz=640,
            max_det=25,
            verbose=False
        )

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                yolo_conf = float(box.conf[0])

                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                # 🔍 YOLO guess
                yolo_label = CLASS_NAMES[int(box.cls[0])]

                # 🔍 VGG referee
                vgg_label, vgg_conf = refine_class(crop)

                # 🔒 Choose label only if both agree OR YOLO is confident
                final_label = yolo_label
                if yolo_label == vgg_label:
                    final_label = yolo_label
                elif yolo_conf >= 0.55:
                    final_label = yolo_label
                else:
                    final_label = vgg_label

                if final_label not in CONF_THRESH:
                    continue
                if yolo_conf < CONF_THRESH[final_label]:
                    continue

                cell_key = f"{x1//GRID}_{y1//GRID}"

                class_history[cell_key].append(final_label)
                conf_history[cell_key].append(yolo_conf)

                if len(class_history[cell_key]) < MIN_FRAMES:
                    continue

                # 🧠 MAJORITY VOTE (KEY FIX)
                labels = list(class_history[cell_key])
                final_label = max(set(labels), key=labels.count)

                avg_conf = np.mean(conf_history[cell_key])
                if avg_conf < CONF_THRESH[final_label]:
                    continue

                if cell_key in confirmed:
                    continue

                confirmed.add(cell_key)

                color = (0, 0, 255) if final_label == "Syringe" else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    f"{final_label} {avg_conf:.2f}",
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

                ts = datetime.now()

                cv2.imwrite(
                    str(snap_dir / f"{final_label}_{ts.strftime('%Y%m%d_%H%M%S')}.jpg"),
                    frame
                )

                with open(csv_path, "a", newline="") as f:
                    csv.writer(f).writerow([
                        ts.date(),
                        ts.strftime("%H:%M:%S"),
                        final_label,
                        f"{avg_conf:.2f}"
                    ])

        out.write(frame)
        cv2.imshow("AMWDS – Stable Detection", frame)

        if cv2.waitKey(1) & 0xFF in [ord("q"), ord("Q")]:
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("✅ Stable Detection Completed")
    return csv_path
