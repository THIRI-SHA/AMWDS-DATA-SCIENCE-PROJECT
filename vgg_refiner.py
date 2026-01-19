import json
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from pathlib import Path

# -------------------------------------------------
# PATHS
# -------------------------------------------------
BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "model_vgg16.keras"
CLASS_JSON = BASE / "models" / "vgg_class_indices.json"

# -------------------------------------------------
# LOAD MODEL & CLASS MAP
# -------------------------------------------------
model = load_model(MODEL_PATH)

with open(CLASS_JSON, "r") as f:
    class_map = json.load(f)

# reverse mapping: index → class name
inv_map = {v: k for k, v in class_map.items()}

IMG_SIZE = (224, 224)

# -------------------------------------------------
# 🔥 REFINER FUNCTION (USED WITH YOLO CROPS)
# -------------------------------------------------
def refine_class(crop_img):
    """
    Input  : crop_img (NumPy array from YOLO bounding box)
    Output : (class_name, confidence)
    """

    # Safety check
    if crop_img is None or crop_img.size == 0:
        return "Unknown", 0.0

    try:
        # Resize crop to VGG16 input size
        img = cv2.resize(crop_img, IMG_SIZE)

        # Convert BGR (OpenCV) → RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Normalize
        img = img.astype("float32") / 255.0

        # Add batch dimension
        img = np.expand_dims(img, axis=0)

        # Predict
        preds = model.predict(img, verbose=0)[0]

        cls_id = int(np.argmax(preds))
        confidence = float(preds[cls_id])

        class_name = inv_map.get(cls_id, "Unknown")

        return class_name, confidence

    except Exception as e:
        print("VGG refine error:", e)
        return "Unknown", 0.0
