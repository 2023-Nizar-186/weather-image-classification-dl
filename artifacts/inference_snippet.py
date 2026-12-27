import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]      # untuk src/app.py
MODEL_DIR = ROOT / "artifacts" / "models"
INFO = json.loads((MODEL_DIR / "best_model_info.json").read_text())
MODEL = keras.models.load_model(MODEL_DIR / INFO["model_file"], compile=False)

PREPROCESS = {
    "custom_cnn": lambda x: x / 255.0,
    "resnet50": keras.applications.resnet50.preprocess_input,
    "vgg16": keras.applications.vgg16.preprocess_input,
    "inceptionv3": keras.applications.inception_v3.preprocess_input,
    "mobilenetv2": keras.applications.mobilenet_v2.preprocess_input,
}[INFO["architecture"]]


def predict_image(image_path, top_k=3):
    size = INFO["input_size"]
    img = tf.io.decode_image(tf.io.read_file(str(image_path)), channels=3, expand_animations=False)
    img = tf.image.resize(img, (size, size), antialias=True)
    img = tf.clip_by_value(tf.round(img), 0, 255)
    probs = MODEL.predict(PREPROCESS(img[None]), verbose=0)[0]
    order = np.argsort(probs)[::-1][:top_k]
    top = [{"label": INFO["class_names"][i], "confidence_%": round(float(probs[i]) * 100, 2)} for i in order]
    return {"prediksi": top[0]["label"], "confidence_%": top[0]["confidence_%"], "top_k": top}
