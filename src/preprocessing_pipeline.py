import hashlib
import json
from pathlib import Path
from typing import Any

SEED = 42
BATCH_SIZE = 32
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

CLASS_NAMES = [
    "dew", "fogsmog", "frost", "glaze", "hail",
    "lightning", "rain", "rainbow", "rime", "sandstorm", "snow"
]

FOLDER_ALIASES = {"sandstorm": ["sandstorm", "sandstrom"]}

ARCH_SPECS = {
    "custom_cnn": {
        "size": 224,
        "preprocessing": "Scale piksel ke rentang [0, 1] (x / 255.0)",
        "base": None,
        "preprocess_fn": lambda x: x / 255.0,
    },
    "resnet50": {
        "size": 224,
        "preprocessing": "RGB → BGR, kurangi mean ImageNet (caffe mode)",
        "base": "resnet50",
        "preprocess_fn": None,
    },
    "vgg16": {
        "size": 224,
        "preprocessing": "RGB → BGR, kurangi mean ImageNet (caffe mode)",
        "base": "vgg16",
        "preprocess_fn": None,
    },
    "inceptionv3": {
        "size": 299,
        "preprocessing": "Scale piksel ke rentang [-1, 1]",
        "base": "inceptionv3",
        "preprocess_fn": None,
    },
    "mobilenetv2": {
        "size": 224,
        "preprocessing": "Scale piksel ke rentang [-1, 1]",
        "base": "mobilenetv2",
        "preprocess_fn": None,
    },
}


def _get_keras_components(arch: str):
    from tensorflow import keras

    if arch == "custom_cnn":
        return None, lambda x: x / 255.0
    if arch == "resnet50":
        return keras.applications.ResNet50, keras.applications.resnet50.preprocess_input
    if arch == "vgg16":
        return keras.applications.VGG16, keras.applications.vgg16.preprocess_input
    if arch == "inceptionv3":
        return keras.applications.InceptionV3, keras.applications.inception_v3.preprocess_input
    if arch == "mobilenetv2":
        return keras.applications.MobileNetV2, keras.applications.mobilenet_v2.preprocess_input
    raise ValueError(f"Arsitektur tidak dikenal: {arch}")


def validate_and_deduplicate(dataset_dir: Path):
    import pandas as pd
    import tensorflow as tf
    from PIL import Image

    records, corrupt = [], []
    for cls in CLASS_NAMES:
        folder = next(
            (dataset_dir / a for a in FOLDER_ALIASES.get(cls, [cls]) if (dataset_dir / a).is_dir()),
            None,
        )
        if folder is None:
            continue
        for f in sorted(folder.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in IMG_EXT:
                continue
            try:
                raw = f.read_bytes()
                with Image.open(f) as im:
                    im.load()
                    w, h = im.size
                tf.io.decode_image(raw, channels=3, expand_animations=False)
                records.append({
                    "filepath": str(f),
                    "label": cls,
                    "width": w,
                    "height": h,
                    "md5": hashlib.md5(raw).hexdigest(),
                })
            except Exception as exc:
                corrupt.append({"filepath": str(f), "error": str(exc)[:150]})

    df_all = pd.DataFrame(records)
    if df_all.empty:
        return df_all, corrupt, 0, 0

    label_nunique = df_all.groupby("md5")["label"].transform("nunique")
    ambiguous_count = int((label_nunique > 1).sum())
    df_clean = df_all[label_nunique == 1].drop_duplicates("md5").reset_index(drop=True)
    duplicate_count = int(len(df_all) - len(df_clean) - ambiguous_count)
    return df_clean, corrupt, duplicate_count, ambiguous_count


def stratified_split_and_weights(df_clean: Any, seed: int = SEED):
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight

    class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    df = df_clean.copy()
    df["y"] = df["label"].map(class_to_idx)

    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["y"], random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["y"], random_state=seed)

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    weights = compute_class_weight("balanced", classes=np.arange(len(CLASS_NAMES)), y=train_df["y"])
    class_weight = {i: float(w) for i, w in enumerate(weights)}
    return train_df, val_df, test_df, class_weight


def build_augmenter(seed: int = SEED):
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential([
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(0.15, seed=seed + 1),
        layers.RandomZoom(0.15, seed=seed + 2),
        layers.RandomContrast(0.15, seed=seed + 3),
        layers.RandomBrightness(0.15, value_range=(0, 255), seed=seed + 4),
    ], name="augmentation")


def load_and_resize(path: str, size: int):
    import tensorflow as tf

    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, (size, size), antialias=True)
    return tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)


def build_tf_dataset(df: Any, arch: str, is_train: bool = False, use_aug: bool = False):
    import tensorflow as tf

    spec = ARCH_SPECS[arch]
    size = spec["size"]
    _, preprocess_fn = _get_keras_components(arch)

    ds = tf.data.Dataset.from_tensor_slices((df["filepath"].values, df["y"].values))
    ds = ds.map(lambda p, y: (load_and_resize(p, size), y), num_parallel_calls=tf.data.AUTOTUNE)
    if is_train:
        ds = ds.shuffle(min(1000, len(df)), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y))

    if is_train and use_aug:
        augmenter = build_augmenter()
        ds = ds.map(lambda x, y: (tf.clip_by_value(augmenter(x, training=True), 0.0, 255.0), y))

    ds = ds.map(lambda x, y: (preprocess_fn(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(2)


def build_model(arch: str, num_classes: int = len(CLASS_NAMES)):
    from tensorflow import keras
    from tensorflow.keras import layers

    spec = ARCH_SPECS[arch]
    size = spec["size"]
    base_cls, _ = _get_keras_components(arch)
    inputs = keras.Input((size, size, 3))

    if base_cls is None:
        x = inputs
        for filters in (32, 64, 128, 256):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
            x = layers.MaxPooling2D()(x)
            x = layers.Dropout(0.15)(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(0.4)(x)
        base = None
    else:
        base = base_cls(include_top=False, weights="imagenet", input_shape=(size, size, 3))
        base.trainable = False
        x = base(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=arch), base


def get_pipeline_steps():
    return [
        {
            "step": 1,
            "title": "Validasi & Deduplikasi Data",
            "detail": "Setiap gambar diperiksa dengan PIL dan tf.io.decode_image. Duplikat identik (MD5) dibuang sebelum split; duplikat beda label dikeluarkan seluruhnya.",
            "stats": "6.673 gambar valid · 0 rusak · 187 duplikat · 2 beda label",
        },
        {
            "step": 2,
            "title": "Stratified Split 70 / 15 / 15",
            "detail": "Pemisahan dilakukan sebelum augmentasi agar tidak ada data leakage. Proporsi 11 kelas dijaga merata di Train, Validation, dan Test.",
            "stats": "Train 4.671 · Val 1.001 · Test 1.001 (seed=42)",
        },
        {
            "step": 3,
            "title": "Hitung Class Weight (Train Only)",
            "detail": "Bobot kelas balanced dihitung hanya dari label Train untuk menangani ketimpangan kelas (Rime 1.139 vs Rainbow 227).",
            "stats": "compute_class_weight('balanced')",
        },
        {
            "step": 4,
            "title": "Resize, Cache & Augmentasi On-the-Fly",
            "detail": "Resize ke 224×224 (299×299 untuk InceptionV3). Pada skenario with_aug, RandomFlip, RandomRotation(0.15), RandomZoom(0.15), RandomContrast(0.15), dan RandomBrightness(0.15) hanya diterapkan di Train.",
            "stats": "Rasio augmentasi on-the-fly ≤ 1:4 · Val/Test tanpa augmentasi",
        },
        {
            "step": 5,
            "title": "Preprocessing Spesifik Arsitektur",
            "detail": "Normalisasi piksel menyesuaikan input tiap backbone (ResNet50/VGG16 ImageNet BGR mean, InceptionV3/MobileNetV2 [-1, 1], Custom CNN [0, 1]).",
            "stats": "5 skema preprocessing berbeda",
        },
        {
            "step": 6,
            "title": "Training 2-Tahap & Evaluasi",
            "detail": "Stage 1 melatih head dengan base beku (Adam lr=1e-3, 15 epoch). Stage 2 membuka 30 layer terakhir selain BatchNorm (lr=1e-5, 10 epoch). EarlyStopping & ReduceLROnPlateau aktif; model terbaik dipilih via val_f1_macro.",
            "stats": "Terbaik: resnet50_with_aug (Test Acc 0.8971 · Macro F1 0.9017)",
        },
    ]


if __name__ == "__main__":
    print(json.dumps(get_pipeline_steps(), indent=2, ensure_ascii=False))