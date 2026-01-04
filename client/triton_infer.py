import os
import cv2
import time
import numpy as np
import tritonclient.http as httpclient
from PIL import Image

# ---------------- CONFIG ----------------
TRITON_URL = "localhost:8000"
MODEL_NAME = "resnet18"

INPUT_DIR = "input_images"
OUTPUT_DIR = "output_images"
IMG_SIZE = 224

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- LOAD LABELS ----------------
with open("imagenet_classes.txt") as f:
    CLASS_NAMES = [l.strip() for l in f.readlines()]

# ---------------- PREPROCESS ----------------
def preprocess(img_path):
    img = Image.open(img_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    img = np.array(img).astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = img.transpose(2, 0, 1)  # CHW
    img = np.expand_dims(img, axis=0)  # NCHW

    return np.ascontiguousarray(img)

# ---------------- POSTPROCESS ----------------
def postprocess(img_path, class_id, confidence):
    img = cv2.imread(img_path)
    label = f"{CLASS_NAMES[class_id]} ({confidence:.2f})"

    cv2.putText(
        img, label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 0), 2
    )

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(
        OUTPUT_DIR,
        f"{os.path.basename(img_path).split('.')[0]}_{ts}.jpg"
    )
    cv2.imwrite(out_path, img)

# ---------------- MAIN ----------------
client = httpclient.InferenceServerClient(url=TRITON_URL)

for img_name in os.listdir(INPUT_DIR):
    img_path = os.path.join(INPUT_DIR, img_name)

    input_data = preprocess(img_path)

    inputs = [
        httpclient.InferInput("input", input_data.shape, "FP32")
    ]
    inputs[0].set_data_from_numpy(input_data)

    outputs = [
        httpclient.InferRequestedOutput("output")
    ]

    response = client.infer(
        model_name=MODEL_NAME,
        inputs=inputs,
        outputs=outputs
    )

    logits = response.as_numpy("output")[0]
    class_id = int(np.argmax(logits))
    confidence = float(np.max(logits))

    postprocess(img_path, class_id, confidence)

print("✅ Inference completed")
