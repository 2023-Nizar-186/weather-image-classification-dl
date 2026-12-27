"""WeatherVision - Flask API + web app untuk klasifikasi 11 kelas cuaca.

Halaman:
    GET  /                 Landing page
    GET  /predict          Halaman uji model (Single, Side-by-Side, Compare All)
    GET  /analytics        Dashboard analisis & eksperimen
    GET  /health           Health check deployment
    GET  /api/models       Katalog 5 arsitektur x 2 skenario augmentasi
    GET  /api/samples      Daftar contoh gambar bawaan
    GET  /api/metrics      Ringkasan metrik & data dashboard analisis
    POST /api/predict      Prediksi 1 model + Top-3 + Grad-CAM (base64)
    POST /api/predict/compare  Perbandingan 2 model atau semua model
    GET  /figures/<fn>     Menyajikan grafik dari artifacts/figures
"""

from __future__ import annotations

import base64
import binascii
import csv
import gc
import io
import json
import logging
import os
import sys
import threading
import time
import warnings
import zipfile
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

# Pastikan root proyek ada di sys.path sehingga `python src/app.py`,
# `python -m src.app`, dan `gunicorn src.app:app` semuanya bekerja.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# PENTING: impor modul Grad-CAM lebih dulu. Modul tersebut mengatur
# TF_ENABLE_ONEDNN_OPTS / TF_CPP_MIN_LOG_LEVEL sebelum TensorFlow dimuat.
from src.gradcam import GradCAMExplainer  # noqa: E402
from src.preprocessing_pipeline import ARCH_SPECS, get_pipeline_steps  # noqa: E402

from flask import Flask, jsonify, render_template, request, send_from_directory, url_for  # noqa: E402
from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402
from werkzeug.exceptions import HTTPException  # noqa: E402

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
APP_VERSION = "1.0.0"
APP_NAME = "WeatherVision"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
MODEL_INFO_FILE = MODEL_DIR / "best_model_info.json"

TEMPLATES_DIR = ROOT_DIR / "templates"
STATIC_DIR = ROOT_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "samples"

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB per gambar
MAX_CONTENT_LENGTH = MAX_FILE_SIZE + 2 * 1024 * 1024  # kelonggaran multipart
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

Image.MAX_IMAGE_PIXELS = 50_000_000  # lindungi dari decompression bomb

DEFAULT_CLASS_NAMES = [
    "dew",
    "fogsmog",
    "frost",
    "glaze",
    "hail",
    "lightning",
    "rain",
    "rainbow",
    "rime",
    "sandstorm",
    "snow",
]

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("weathervision")

# ---------------------------------------------------------------------------
# Pengetahuan domain (deskripsi 11 kelas cuaca)
# ---------------------------------------------------------------------------
CLASS_INFO: dict[str, dict[str, Any]] = {
    "dew": {
        "title": "Embun",
        "english": "Dew",
        "description": (
            "Embun adalah tetesan air kecil yang terbentuk ketika uap air di udara "
            "mengembun di permukaan benda yang lebih dingin, seperti daun atau rumput, "
            "biasanya pada pagi hari."
        ),
        "tags": ["Tetesan air", "Suhu rendah", "Pagi hari"],
    },
    "fogsmog": {
        "title": "Kabut / Smog",
        "english": "Fog / Smog",
        "description": (
            "Kabut adalah lapisan awan rendah yang menempel di permukaan dan menurunkan "
            "jarak pandang. Smog adalah kabut yang bercampur asap dan polutan sehingga "
            "langit tampak kelabu kecokelatan."
        ),
        "tags": ["Jarak pandang rendah", "Awan rendah", "Asap & polusi"],
    },
    "frost": {
        "title": "Embun Beku",
        "english": "Frost",
        "description": (
            "Embun beku berupa lapisan es tipis berbentuk kristal yang terbentuk di "
            "permukaan benda saat suhu udara turun di bawah titik beku."
        ),
        "tags": ["Kristal es", "Suhu beku", "Permukaan darat"],
    },
    "glaze": {
        "title": "Es Glasir",
        "english": "Glaze",
        "description": (
            "Es glasir adalah lapisan es bening dan licin yang terbentuk saat hujan beku "
            "atau tetesan air membeku di permukaan, seperti jalan, dahan, atau kabel."
        ),
        "tags": ["Es bening", "Permukaan licin", "Hujan beku"],
    },
    "hail": {
        "title": "Hujan Es",
        "english": "Hail",
        "description": (
            "Hujan es adalah butiran es yang jatuh dari awan cumulonimbus. Butiran "
            "terbentuk ketika tetesan air terangkat berulang oleh arus udara naik yang dingin."
        ),
        "tags": ["Butiran es", "Awan badai", "Curah lebat"],
    },
    "lightning": {
        "title": "Petir",
        "english": "Lightning",
        "description": (
            "Petir adalah pelepasan muatan listrik di atmosfer yang menghasilkan kilatan "
            "cahaya sangat terang, biasanya diikuti suara guntur."
        ),
        "tags": ["Kilatan listrik", "Awan badai", "Cahaya terang"],
    },
    "rain": {
        "title": "Hujan",
        "english": "Rain",
        "description": (
            "Hujan adalah tetesan air yang jatuh dari awan ke permukaan bumi, mulai dari "
            "gerimis ringan hingga hujan lebat yang sering disertai angin."
        ),
        "tags": ["Tetesan air", "Permukaan basah", "Awan hujan"],
    },
    "rainbow": {
        "title": "Pelangi",
        "english": "Rainbow",
        "description": (
            "Pelangi adalah busur spektrum warna di langit yang muncul ketika cahaya "
            "matahari dibiaskan dan dipantulkan oleh tetesan air di udara."
        ),
        "tags": ["Busur warna", "Setelah hujan", "Cahaya matahari"],
    },
    "rime": {
        "title": "Embun Rime",
        "english": "Rime",
        "description": (
            "Embun rime adalah kristal es putih buram yang menempel pada pohon, tiang, "
            "atau benda lain saat kabut dingin membeku di permukaannya."
        ),
        "tags": ["Es putih", "Buram", "Kabut dingin"],
    },
    "sandstorm": {
        "title": "Badai Pasir",
        "english": "Sandstorm",
        "description": (
            "Badai pasir adalah angin kencang yang mengangkat pasir dan debu ke udara "
            "sehingga jarak pandang menurun drastis, umumnya di wilayah kering."
        ),
        "tags": ["Debu & pasir", "Angin kencang", "Langit kecokelatan"],
    },
    "snow": {
        "title": "Salju",
        "english": "Snow",
        "description": (
            "Salju adalah kristal es yang jatuh dari awan dalam bentuk kepingan dan "
            "menutupi permukaan dengan lapisan putih."
        ),
        "tags": ["Kepingan es", "Suhu beku", "Lapisan putih"],
    },
}

FIGURE_CATALOG: list[tuple[str, str, str]] = [
    (
        "class_distribution.png",
        "Distribusi Kelas",
        "Jumlah gambar per kelas setelah pembersihan data (6.673 gambar valid).",
    ),
    (
        "sample_images_grid.png",
        "Contoh Gambar per Kelas",
        "Lima contoh gambar untuk masing-masing dari 11 kelas cuaca.",
    ),
    (
        "augmentation_preview.png",
        "Pratinjau Augmentasi",
        "Augmentasi on-the-fly pada data train: flip, rotasi, zoom, kontras, dan kecerahan.",
    ),
    (
        "comparison_bar_noaug_vs_aug.png",
        "No-Aug vs With-Aug",
        "Perbandingan Macro F1 dan accuracy test untuk setiap arsitektur.",
    ),
    (
        "training_curves_best_model.png",
        "Kurva Training Model Terbaik",
        "Loss dan accuracy train/validasi resnet50_with_aug, termasuk awal fine-tuning.",
    ),
    (
        "confusion_matrix_best.png",
        "Confusion Matrix Model Terbaik",
        "Sebaran prediksi benar dan salah pada test set (1.001 gambar).",
    ),
    (
        "per_class_f1_best.png",
        "F1-Score per Kelas",
        "F1-score tiap kelas pada test set untuk resnet50_with_aug.",
    ),
    (
        "prediction_samples_best.png",
        "Contoh Hasil Prediksi",
        "Contoh prediksi benar (atas) dan salah (bawah) beserta confidence.",
    ),
]

EXPERIMENT_INT_FIELDS = {"input_size", "epochs_run"}
EXPERIMENT_BOOL_FIELDS = {"fine_tuning_used", "is_best"}
EXPERIMENT_FLOAT_FIELDS = {
    "test_loss",
    "test_accuracy",
    "test_precision_macro",
    "test_recall_macro",
    "test_f1_macro",
    "test_precision_weighted",
    "test_recall_weighted",
    "test_f1_weighted",
    "val_accuracy",
    "val_precision_macro",
    "val_recall_macro",
    "val_f1_macro",
    "val_precision_weighted",
    "val_recall_weighted",
    "val_f1_weighted",
    "training_time_sec",
    "model_size_mb",
}

# ---------------------------------------------------------------------------
# Katalog arsitektur & konfigurasi model
# ---------------------------------------------------------------------------
ARCHITECTURES: dict[str, dict[str, Any]] = {
    "custom_cnn": {
        "name": "Custom CNN",
        "label": "Custom CNN",
        "input_size": 224,
        "description": (
            "CNN ringan dengan blok konvolusi dan pooling sebagai baseline "
            "eksperimen dari nol."
        ),
    },
    "resnet50": {
        "name": "ResNet50",
        "label": "ResNet50",
        "input_size": 224,
        "description": (
            "Residual Network 50 layer dengan koneksi skip. Konfigurasi "
            "ResNet50 + Aug adalah model terbaik pada penelitian ini."
        ),
    },
    "vgg16": {
        "name": "VGG16",
        "label": "VGG16",
        "input_size": 224,
        "description": (
            "VGG16 dengan tumpukan konvolusi 3x3 klasik dan transfer learning "
            "dari ImageNet."
        ),
    },
    "inceptionv3": {
        "name": "InceptionV3",
        "label": "InceptionV3",
        "input_size": 299,
        "description": (
            "Modul Inception multi-skala dengan input 299x299 untuk menangkap "
            "pola cuaca pada berbagai ukuran."
        ),
    },
    "mobilenetv2": {
        "name": "MobileNetV2",
        "label": "MobileNetV2",
        "input_size": 224,
        "description": (
            "Depthwise separable convolution yang ringan dan cepat untuk "
            "inferensi di perangkat terbatas."
        ),
    },
}

AUGMENTATIONS: dict[str, dict[str, Any]] = {
    "no_aug": {"label": "No-Aug", "use_aug": False},
    "with_aug": {"label": "With-Aug", "use_aug": True},
}

ARCHITECTURE_ALIASES = {
    "customcnn": "custom_cnn",
    "custom-cnn": "custom_cnn",
    "custom_cnn": "custom_cnn",
    "cnn": "custom_cnn",
    "resnet": "resnet50",
    "resnet-50": "resnet50",
    "resnet50": "resnet50",
    "vgg": "vgg16",
    "vgg-16": "vgg16",
    "vgg16": "vgg16",
    "inception": "inceptionv3",
    "inception-v3": "inceptionv3",
    "inceptionv3": "inceptionv3",
    "mobilenet": "mobilenetv2",
    "mobilenet-v2": "mobilenetv2",
    "mobilenetv2": "mobilenetv2",
}

TRUE_VALUES = {"1", "true", "yes", "y", "on", "with_aug", "aug", "augmented"}
FALSE_VALUES = {"0", "false", "no", "n", "off", "no_aug", "none", "tanpa_aug"}
DEFAULT_MODEL_CACHE_LIMIT = 1
MAX_COMPARE_MODELS = 10


# ---------------------------------------------------------------------------
# Util JSON & model
# ---------------------------------------------------------------------------
def _load_json(path: Path, default: Any = None) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def load_model_info() -> dict[str, Any]:
    info = _load_json(MODEL_INFO_FILE, {}) or {}
    if not isinstance(info, dict):
        info = {}
    info.setdefault("experiment", "resnet50_with_aug")
    info.setdefault("architecture", "resnet50")
    info.setdefault("input_size", 224)
    info.setdefault("model_file", "best_model.keras")
    info.setdefault("selected_on", "val_f1_macro")
    class_names = info.get("class_names")
    if not isinstance(class_names, list) or not class_names:
        info["class_names"] = list(DEFAULT_CLASS_NAMES)
    return info


MODEL_INFO: dict[str, Any] = load_model_info()


class ModelUnavailableError(RuntimeError):
    """Dilempar saat file model tidak ada dan tidak dapat diunduh."""


class ImageValidationError(ValueError):
    """Dilempar saat file upload bukan gambar yang valid."""


_download_lock = threading.Lock()


def model_file_path(info: Optional[dict[str, Any]] = None) -> Path:
    info = info or MODEL_INFO
    return MODEL_DIR / str(info.get("model_file") or "best_model.keras")


def is_model_available(info: Optional[dict[str, Any]] = None) -> bool:
    path = model_file_path(info)
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _is_gdrive_url(url: str) -> bool:
    host = (urlparse(url).netloc or "").lower()
    return "drive.google.com" in host or "docs.google.com" in host


def _download_model(url: str, destination: Path) -> None:
    """Unduh model dari Google Drive (gdown) atau URL langsung (requests)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(destination.name + ".part")
    try:
        logger.info("Mengunduh model dari MODEL_URL ke %s", destination)
        if _is_gdrive_url(url):
            try:
                import gdown
            except ImportError as exc:  # pragma: no cover - ada di requirements
                raise ModelUnavailableError(
                    "Paket 'gdown' belum terpasang. Instal dengan `pip install gdown` "
                    "atau gunakan URL unduhan langsung (mis. Hugging Face)."
                ) from exc

            result = gdown.download(url=url, output=str(tmp_path), quiet=False, fuzzy=True)
            if not result:
                raise ModelUnavailableError(
                    "Gagal mengunduh model dari Google Drive. Pastikan link dibagikan "
                    "untuk publik dan ID file benar."
                )
            downloaded = Path(result)
            if downloaded != tmp_path:
                if downloaded.is_file():
                    downloaded.replace(tmp_path)
                else:
                    raise ModelUnavailableError(
                        "Hasil unduhan Google Drive tidak ditemukan di disk."
                    )
        else:
            import requests

            with requests.get(
                url, stream=True, timeout=(15, 600), allow_redirects=True
            ) as response:
                response.raise_for_status()
                content_length = response.headers.get("content-length")
                expected = (
                    int(content_length)
                    if content_length and str(content_length).isdigit()
                    else 0
                )
                written = 0
                with tmp_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                            written += len(chunk)
                if expected and written != expected:
                    raise ModelUnavailableError(
                        "Unduhan model tidak lengkap. Silakan coba lagi."
                    )

        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise ModelUnavailableError("File model hasil unduhan kosong.")
        if not zipfile.is_zipfile(tmp_path):
            raise ModelUnavailableError(
                "File yang diunduh bukan model Keras (.keras) yang valid. "
                "Periksa kembali MODEL_URL."
            )
        tmp_path.replace(destination)
        logger.info(
            "Model berhasil diunduh (%.2f MB) ke %s",
            destination.stat().st_size / (1024 * 1024),
            destination,
        )
    except ModelUnavailableError:
        raise
    except Exception as exc:
        logger.error("Gagal mengunduh model dari MODEL_URL (%s).", type(exc).__name__)
        raise ModelUnavailableError(
            "Gagal mengunduh model dari MODEL_URL. Periksa koneksi, izin akses, "
            "dan nilai MODEL_URL."
        ) from exc
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def ensure_model_file(info: Optional[dict[str, Any]] = None) -> Path:
    """Pastikan file model tersedia; unduh otomatis dari ``MODEL_URL`` bila perlu."""
    info = info or MODEL_INFO
    path = model_file_path(info)
    if is_model_available(info):
        return path

    url = (os.environ.get("MODEL_URL") or "").strip()
    if not url:
        raise ModelUnavailableError(
            f"File model '{path}' tidak ditemukan. Letakkan best_model.keras di folder "
            "artifacts/models/ atau atur environment variable MODEL_URL (Google Drive "
            "atau URL langsung/Hugging Face) agar model diunduh otomatis."
        )

    with _download_lock:
        if is_model_available(info):
            return path
        _download_model(url, path)

    if not is_model_available(info):
        raise ModelUnavailableError("Model tidak tersedia setelah proses unduhan.")
    return path


def _preprocess_for(architecture: str):
    from tensorflow import keras

    mapping = {
        "custom_cnn": lambda x: x / 255.0,
        "resnet50": keras.applications.resnet50.preprocess_input,
        "vgg16": keras.applications.vgg16.preprocess_input,
        "inceptionv3": keras.applications.inception_v3.preprocess_input,
        "mobilenetv2": keras.applications.mobilenet_v2.preprocess_input,
    }
    return mapping.get(architecture, keras.applications.resnet50.preprocess_input)


# ---------------------------------------------------------------------------
# Registry 5 arsitektur x 2 skenario + cache LRU lazy loading
# ---------------------------------------------------------------------------
def _default_model_config() -> tuple[str, bool]:
    """Konfigurasi model default (mengikuti best_model_info.json)."""
    architecture = str(MODEL_INFO.get("architecture") or "resnet50").strip().lower()
    if architecture not in ARCHITECTURES:
        architecture = "resnet50"

    experiment = str(MODEL_INFO.get("experiment") or "").strip().lower()
    augmentation = str(MODEL_INFO.get("augmentation") or "").strip().lower()
    use_aug = True
    if experiment.endswith("_no_aug") or augmentation == "no_aug":
        use_aug = False
    elif experiment.endswith("_with_aug") or augmentation == "with_aug":
        use_aug = True
    return architecture, use_aug


def _experiment_key(architecture: str, use_aug: bool) -> str:
    return f"{architecture}_{'with_aug' if use_aug else 'no_aug'}"


def _augmentation_key(use_aug: bool) -> str:
    return "with_aug" if use_aug else "no_aug"


def _augmentation_label(use_aug: bool) -> str:
    return "With-Aug" if use_aug else "No-Aug"


def _architecture_name(architecture: str) -> str:
    meta = ARCHITECTURES.get(architecture) or {}
    return str(meta.get("name") or architecture)


def _model_display_name(architecture: str, use_aug: bool) -> str:
    suffix = "+ Aug" if use_aug else "· No-Aug"
    return f"{_architecture_name(architecture)} {suffix}"


def _best_experiment_key() -> str:
    experiment = str(MODEL_INFO.get("experiment") or "").strip()
    if experiment:
        return experiment
    architecture, use_aug = _default_model_config()
    return _experiment_key(architecture, use_aug)


def _is_best_config(architecture: str, use_aug: bool) -> bool:
    return _experiment_key(architecture, use_aug) == _best_experiment_key()


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _canonical_model_path(architecture: str, use_aug: bool) -> Path:
    return MODEL_DIR / f"{_experiment_key(architecture, use_aug)}.keras"


def _best_model_file_path() -> Path:
    return MODEL_DIR / str(MODEL_INFO.get("model_file") or "best_model.keras")


def _resolve_registry_path(architecture: str, use_aug: bool) -> Path:
    """Path file model; konfigurasi terbaik boleh memakai fallback best_model.keras."""
    canonical = _canonical_model_path(architecture, use_aug)
    if _nonempty_file(canonical):
        return canonical
    if (architecture, use_aug) == _default_model_config():
        legacy_best = _best_model_file_path()
        if _nonempty_file(legacy_best):
            return legacy_best
    return canonical


def _ensure_model_for(architecture: str, use_aug: bool) -> Path:
    path = _resolve_registry_path(architecture, use_aug)
    if _nonempty_file(path):
        return path

    if (architecture, use_aug) == _default_model_config():
        try:
            return ensure_model_file(MODEL_INFO)
        except ModelUnavailableError as exc:
            raise ModelUnavailableError(
                f"Model {_model_display_name(architecture, use_aug)} belum tersedia: {exc}"
            ) from exc

    canonical = _canonical_model_path(architecture, use_aug)
    raise ModelUnavailableError(
        f"Model {_model_display_name(architecture, use_aug)} "
        f"({_experiment_key(architecture, use_aug)}) tidak tersedia di server. "
        f"File '{canonical.name}' tidak ditemukan di artifacts/models/. "
        "Pilih model lain yang tersedia atau hubungi administrator."
    )


_model_cache: "OrderedDict[str, GradCAMExplainer]" = OrderedDict()
_model_cache_lock = threading.RLock()
# Alias kompatibilitas untuk kode lama: predictor konfigurasi default bila termuat.
_predictor: Optional[GradCAMExplainer] = None


def _cache_limit() -> int:
    raw = (os.environ.get("MODEL_CACHE_LIMIT") or "").strip()
    if not raw:
        return DEFAULT_MODEL_CACHE_LIMIT
    try:
        return max(1, min(32, int(raw)))
    except (TypeError, ValueError):
        logger.warning(
            "MODEL_CACHE_LIMIT='%s' tidak valid; memakai default %s.",
            raw,
            DEFAULT_MODEL_CACHE_LIMIT,
        )
        return DEFAULT_MODEL_CACHE_LIMIT


def clear_model_cache() -> None:
    """Kosongkan cache model (berguna untuk pengujian atau reset memori)."""
    global _predictor
    with _model_cache_lock:
        _model_cache.clear()
        _predictor = None
    gc.collect()


def cache_info() -> dict[str, Any]:
    with _model_cache_lock:
        keys = list(_model_cache.keys())
    return {
        "limit": _cache_limit(),
        "loaded": len(keys),
        "models": keys,
        "order": "LRU -> MRU",
    }


def _model_metadata(architecture: str, use_aug: bool, path: Path) -> dict[str, Any]:
    return {
        "experiment": _experiment_key(architecture, use_aug),
        "architecture": architecture,
        "architecture_name": _architecture_name(architecture),
        "augmentation": _augmentation_key(use_aug),
        "augmentation_label": _augmentation_label(use_aug),
        "use_aug": bool(use_aug),
        "display_name": _model_display_name(architecture, use_aug),
        "input_size": int(ARCHITECTURES[architecture]["input_size"]),
        "selected_on": MODEL_INFO.get("selected_on", "val_f1_macro"),
        "model_file": path.name,
        "is_best_model": _is_best_config(architecture, use_aug),
    }


def get_predictor(
    architecture: Optional[str] = None,
    use_aug: Optional[bool] = None,
) -> GradCAMExplainer:
    """Muat model secara malas dan simpan di cache LRU (thread-safe).

    ``get_predictor()`` tanpa argumen memakai konfigurasi model terbaik
    (default: ResNet50 + Aug) sehingga kompatibel dengan kode lama.
    """
    global _predictor
    default_arch, default_aug = _default_model_config()
    if architecture is None:
        arch = default_arch
    else:
        arch = _normalize_architecture(architecture, default=default_arch)
    aug = default_aug if use_aug is None else bool(use_aug)

    key = _experiment_key(arch, aug)
    should_gc = False
    predictor: Optional[GradCAMExplainer] = None

    with _model_cache_lock:
        cached = _model_cache.get(key)
        if cached is not None:
            _model_cache.move_to_end(key)
            if key == _experiment_key(default_arch, default_aug):
                _predictor = cached
            return cached

        from tensorflow import keras

        limit = _cache_limit()
        evicted_any = False
        while len(_model_cache) >= limit:
            evicted_key, evicted = _model_cache.popitem(last=False)
            if evicted is _predictor:
                _predictor = None
            logger.info(
                "Cache model penuh (limit=%s); model %s dikeluarkan dari memori.",
                limit,
                evicted_key,
            )
            evicted_any = True
        if evicted_any:
            try:
                keras.backend.clear_session()
            except Exception:
                pass
            gc.collect()

        model_path = _ensure_model_for(arch, aug)
        logger.info("Memuat model %s dari %s ...", key, model_path.name)
        started = time.time()

        model = keras.models.load_model(str(model_path), compile=False)
        info = {
            **_model_metadata(arch, aug, model_path),
            "class_names": list(MODEL_INFO["class_names"]),
        }
        loaded = GradCAMExplainer(
            model,
            list(MODEL_INFO["class_names"]),
            _preprocess_for(arch),
            info=info,
        )

        _model_cache[key] = loaded
        _model_cache.move_to_end(key)

        default_key = _experiment_key(default_arch, default_aug)
        _predictor = _model_cache.get(default_key)
        predictor = loaded
        logger.info(
            "Model %s siap dalam %.1f dtk (Grad-CAM: %s, layer: %s, cache %s/%s)",
            key,
            time.time() - started,
            loaded.gradcam_available,
            loaded.conv_layer_name,
            len(_model_cache),
            limit,
        )

    return predictor


def _parse_bool(value: Any, default: Optional[bool] = None, field: str = "nilai") -> Optional[bool]:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(value)
        raise ValueError(f"Field '{field}' harus bernilai true atau false.")
    text = str(value).strip().lower()
    if not text:
        return default
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    raise ValueError(
        f"Field '{field}' tidak valid ('{value}'). Gunakan true atau false."
    )


def _normalize_architecture(value: Any, default: Optional[str] = None) -> str:
    if value is None or str(value).strip() == "":
        if default is not None:
            return default
        raise ValueError(
            "Arsitektur model wajib diisi. Pilihan: "
            + ", ".join(ARCHITECTURES.keys())
            + "."
        )
    key = str(value).strip().lower().replace(" ", "_")
    resolved = ARCHITECTURE_ALIASES.get(key)
    if resolved is None:
        normalized = key.replace("-", "_")
        if normalized in ARCHITECTURES:
            resolved = normalized
    if resolved is None:
        raise ValueError(
            f"Arsitektur '{value}' tidak dikenal. Pilihan: "
            + ", ".join(ARCHITECTURES.keys())
            + "."
        )
    return resolved


def _normalize_compare_mode(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"all", "semua", "compare_all", "compare-all"}:
        return "all"
    if text in {"side", "side_by_side", "side-by-side", "pair"}:
        return "side"
    return "compare"


def all_model_configs() -> list[tuple[str, bool]]:
    return [
        (architecture, use_aug)
        for architecture in ARCHITECTURES
        for use_aug in (False, True)
    ]


def architecture_catalog() -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    metrics_by_experiment = {
        str(row.get("experiment")): row
        for row in _read_experiments()
        if row.get("experiment")
    }
    for architecture, meta in ARCHITECTURES.items():
        options: list[dict[str, Any]] = []
        for use_aug in (False, True):
            path = _resolve_registry_path(architecture, use_aug)
            available = _nonempty_file(path)
            size_mb = round(path.stat().st_size / (1024 * 1024), 2) if available else 0.0
            experiment = _experiment_key(architecture, use_aug)
            metrics = metrics_by_experiment.get(experiment, {})
            options.append(
                {
                    "experiment": experiment,
                    "architecture": architecture,
                    "architecture_name": meta["name"],
                    "use_aug": bool(use_aug),
                    "augmentation": _augmentation_key(use_aug),
                    "augmentation_label": _augmentation_label(use_aug),
                    "display_name": _model_display_name(architecture, use_aug),
                    "filename": path.name,
                    "available": available,
                    "size_mb": size_mb,
                    "input_size": int(meta["input_size"]),
                    "is_best": _is_best_config(architecture, use_aug),
                    "val_f1_macro": metrics.get("val_f1_macro"),
                    "test_f1_macro": metrics.get("test_f1_macro"),
                    "test_accuracy": metrics.get("test_accuracy"),
                }
            )
        catalog.append(
            {
                "id": architecture,
                "name": meta["name"],
                "input_size": int(meta["input_size"]),
                "description": meta["description"],
                "options": options,
                "available_count": sum(1 for option in options if option["available"]),
                "total_count": len(options),
            }
        )
    return catalog


def build_models_payload() -> dict[str, Any]:
    catalog = architecture_catalog()
    flat_models: list[dict[str, Any]] = []
    for arch in catalog:
        for option in arch["options"]:
            flat_models.append({**option, "architecture_description": arch["description"]})
    default_arch, default_aug = _default_model_config()
    return {
        "success": True,
        "architectures": catalog,
        "models": flat_models,
        "total_architectures": len(catalog),
        "total_models": len(flat_models),
        "available_models": sum(1 for model in flat_models if model["available"]),
        "best_model": {
            "experiment": _experiment_key(default_arch, default_aug),
            "architecture": default_arch,
            "architecture_name": _architecture_name(default_arch),
            "use_aug": default_aug,
            "augmentation": _augmentation_key(default_aug),
            "display_name": _model_display_name(default_arch, default_aug),
        },
        "cache": cache_info(),
    }


def _parse_single_model_options(params: dict[str, Any]) -> tuple[str, bool]:
    default_arch, default_aug = _default_model_config()
    architecture = _normalize_architecture(
        params.get("architecture")
        if params.get("architecture") is not None
        else params.get("arch"),
        default=default_arch,
    )
    if params.get("use_aug") is not None:
        use_aug = _parse_bool(params.get("use_aug"), default=default_aug, field="use_aug")
    elif params.get("augmentation") is not None:
        text = str(params.get("augmentation")).strip().lower()
        if not text:
            use_aug = default_aug
        elif text in {"with_aug", "aug", "augmented"}:
            use_aug = True
        elif text in {"no_aug", "tanpa_aug", "none"}:
            use_aug = False
        else:
            use_aug = _parse_bool(text, default=default_aug, field="augmentation")
    else:
        use_aug = default_aug
    return architecture, bool(use_aug)


def _parse_compare_configs(params: dict[str, Any]) -> tuple[list[tuple[str, bool]], str]:
    mode = _normalize_compare_mode(params.get("mode") or params.get("compare_mode"))
    raw_models = params.get("models")
    if raw_models is None:
        raw_models = params.get("configs")
    if raw_models is None and mode == "all":
        configs = all_model_configs()
        return configs, "all"

    if isinstance(raw_models, str):
        text = raw_models.strip()
        if not text:
            raw_models = None
        elif text.lower() in {"all", "semua"}:
            configs = all_model_configs()
            return configs, "all"
        else:
            try:
                raw_models = json.loads(text)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Field 'models' harus berupa JSON array berisi konfigurasi model."
                ) from exc

    if raw_models is None:
        raise ValueError(
            "Daftar model wajib dikirim melalui field 'models' (JSON array) "
            "atau gunakan mode='all' untuk membandingkan semua model."
        )
    if not isinstance(raw_models, list):
        raise ValueError("Field 'models' harus berupa array/list konfigurasi model.")
    if not raw_models:
        raise ValueError("Pilih minimal satu model untuk dibandingkan.")
    if len(raw_models) > MAX_COMPARE_MODELS:
        raise ValueError(f"Maksimal {MAX_COMPARE_MODELS} model dalam satu perbandingan.")

    configs: list[tuple[str, bool]] = []
    seen: set[str] = set()
    _default_arch, default_aug = _default_model_config()
    for index, item in enumerate(raw_models):
        if isinstance(item, str):
            text = item.strip()
            if not text:
                raise ValueError(f"Konfigurasi model ke-{index + 1} kosong.")
            if text.lower() in {"all", "semua"}:
                configs = all_model_configs()
                return configs, "all"
            architecture = _normalize_architecture(text)
            use_aug = default_aug
        elif isinstance(item, dict):
            architecture = _normalize_architecture(
                item.get("arch")
                if item.get("arch") is not None
                else (
                    item.get("architecture")
                    if item.get("architecture") is not None
                    else item.get("model")
                )
            )
            if item.get("use_aug") is not None:
                use_aug = bool(
                    _parse_bool(
                        item.get("use_aug"),
                        default=default_aug,
                        field=f"models[{index}].use_aug",
                    )
                )
            elif item.get("augmentation") is not None:
                aug_text = str(item.get("augmentation")).strip().lower()
                if aug_text in {"with_aug", "aug", "augmented"}:
                    use_aug = True
                elif aug_text in {"no_aug", "tanpa_aug", "none"}:
                    use_aug = False
                else:
                    use_aug = bool(
                        _parse_bool(
                            aug_text,
                            default=default_aug,
                            field=f"models[{index}].augmentation",
                        )
                    )
            elif item.get("aug") is not None:
                use_aug = bool(
                    _parse_bool(
                        item.get("aug"),
                        default=default_aug,
                        field=f"models[{index}].aug",
                    )
                )
            else:
                use_aug = default_aug
        else:
            raise ValueError(
                f"Konfigurasi model ke-{index + 1} harus berupa object "
                "{\"arch\": ..., \"use_aug\": ...}."
            )

        key = _experiment_key(architecture, use_aug)
        if key in seen:
            continue
        seen.add(key)
        configs.append((architecture, use_aug))

    if not configs:
        raise ValueError("Pilih minimal satu model yang valid untuk dibandingkan.")
    return configs, mode


def build_landing_stats() -> dict[str, Any]:
    dataset = _load_json(METRICS_DIR / "dataset_summary.json", {})
    if not isinstance(dataset, dict):
        dataset = {}
    try:
        total_valid = int(dataset.get("total_valid") or 6673)
    except (TypeError, ValueError):
        total_valid = 6673
    try:
        num_classes = int(dataset.get("num_classes") or len(MODEL_INFO["class_names"]))
    except (TypeError, ValueError):
        num_classes = len(MODEL_INFO["class_names"])

    test_accuracy = MODEL_INFO.get("test_accuracy")
    if not isinstance(test_accuracy, (int, float)):
        test_accuracy = 0.8971028971028971
    test_f1 = MODEL_INFO.get("test_f1_macro")
    if not isinstance(test_f1, (int, float)):
        test_f1 = 0.9017335014341247
    default_arch, default_aug = _default_model_config()

    return {
        "total_valid": total_valid,
        "total_valid_label": f"{total_valid:,}".replace(",", "."),
        "num_classes": num_classes,
        "best_experiment": _experiment_key(default_arch, default_aug),
        "best_model_label": _model_display_name(default_arch, default_aug),
        "test_accuracy": float(test_accuracy),
        "accuracy_label": f"{float(test_accuracy) * 100:.2f}".replace(".", ",") + "%",
        "test_f1_macro": float(test_f1),
        "macro_f1_label": f"{float(test_f1) * 100:.2f}".replace(".", ",") + "%",
        "total_experiments": len(all_model_configs()),
        "total_architectures": len(ARCHITECTURES),
    }


class RequestError(ValueError):
    """Kesalahan input request yang dikembalikan sebagai JSON error."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


# ---------------------------------------------------------------------------
# Validasi & decode gambar
# ---------------------------------------------------------------------------
def _safe_display_filename(filename: str) -> str:
    name = str(filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    return name or "gambar"


def _flatten_to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def decode_image(raw: bytes) -> Image.Image:
    """Validasi byte gambar dan kembalikan PIL Image RGB (orientasi sudah benar)."""
    if not raw:
        raise ImageValidationError("File gambar kosong. Silakan pilih gambar lain.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(raw))
            image.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError(
            "Resolusi gambar terlalu besar untuk diproses. Gunakan gambar yang lebih kecil."
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageValidationError(
            "File tidak dapat dibaca sebagai gambar yang valid. "
            "Pastikan formatnya JPG, JPEG, PNG, atau WEBP."
        ) from exc

    try:
        image = ImageOps.exif_transpose(image)
        image = _flatten_to_rgb(image)
    except Exception as exc:  # pragma: no cover - gambar aneh
        raise ImageValidationError("Gambar tidak dapat diproses.") from exc

    if image.width < 8 or image.height < 8:
        raise ImageValidationError(
            "Ukuran gambar terlalu kecil. Gunakan gambar minimal 8 x 8 piksel."
        )
    return image


# ---------------------------------------------------------------------------
# Data contoh, metrik, dan dashboard
# ---------------------------------------------------------------------------
def class_info(label: str) -> dict[str, Any]:
    info = CLASS_INFO.get(label)
    if info is None:
        return {
            "label": label,
            "title": label.capitalize(),
            "english": label,
            "description": "Fenomena cuaca yang dikenali oleh model.",
            "tags": [],
        }
    return {"label": label, **info}


def _list_samples() -> list[dict[str, Any]]:
    if not SAMPLES_DIR.is_dir():
        return []
    files = {
        path.stem.lower(): path
        for path in SAMPLES_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
    }
    ordered = [str(name) for name in MODEL_INFO["class_names"]]
    ordered += sorted(name for name in files if name not in {c.lower() for c in ordered})
    samples: list[dict[str, Any]] = []
    for label in ordered:
        path = files.get(label.lower())
        if path is None:
            continue
        meta = class_info(label)
        samples.append(
            {
                "label": label,
                "title": meta["title"],
                "filename": path.name,
                "url": f"/static/samples/{path.name}",
            }
        )
    return samples


def _resolve_sample(sample_name: str) -> Optional[Path]:
    needle = _safe_display_filename(sample_name)
    if not needle:
        return None
    for item in _list_samples():
        filename = item["filename"]
        if needle in {filename, item["label"], Path(filename).stem}:
            candidate = SAMPLES_DIR / filename
            if candidate.is_file():
                return candidate
    return None


def _parse_experiment_row(row: dict[str, str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for key, value in row.items():
        if key is None:
            continue
        if key in EXPERIMENT_INT_FIELDS:
            try:
                parsed[key] = int(float(value))
            except (TypeError, ValueError):
                parsed[key] = 0
        elif key in EXPERIMENT_BOOL_FIELDS:
            parsed[key] = str(value).strip().lower() in {"true", "1", "yes"}
        elif key in EXPERIMENT_FLOAT_FIELDS:
            try:
                parsed[key] = float(value)
            except (TypeError, ValueError):
                parsed[key] = 0.0
        else:
            parsed[key] = value
    return parsed


def _read_experiments() -> list[dict[str, Any]]:
    csv_path = METRICS_DIR / "experiment_results.csv"
    rows: list[dict[str, Any]] = []
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle):
                rows.append(_parse_experiment_row(raw))
    else:
        json_path = METRICS_DIR / "experiment_results.json"
        data = _load_json(json_path, [])
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    rows.append(_parse_experiment_row({k: v for k, v in item.items()}))
    rows.sort(key=lambda r: float(r.get("val_f1_macro", 0.0)), reverse=True)
    return rows


def _read_classification_report() -> dict[str, Any]:
    data = _load_json(METRICS_DIR / "classification_report_best.json", {})
    return data if isinstance(data, dict) else {}


def _read_confusion_matrix() -> dict[str, Any]:
    path = METRICS_DIR / "confusion_matrix_best.csv"
    if not path.is_file():
        return {"labels": [], "matrix": [], "top_errors": []}
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        return {"labels": [], "matrix": [], "top_errors": []}
    labels = [str(cell).strip() for cell in rows[0][1:]]
    matrix: list[list[int]] = []
    for row in rows[1:]:
        if not row:
            continue
        values: list[int] = []
        for cell in row[1 : 1 + len(labels)]:
            try:
                values.append(int(float(cell)))
            except (TypeError, ValueError):
                values.append(0)
        if len(values) == len(labels):
            matrix.append(values)

    errors: list[dict[str, Any]] = []
    for i, actual in enumerate(labels):
        if i >= len(matrix):
            break
        for j, predicted in enumerate(labels):
            if i != j and matrix[i][j] > 0:
                errors.append(
                    {"actual": actual, "predicted": predicted, "count": matrix[i][j]}
                )
    errors.sort(key=lambda item: (-item["count"], item["actual"], item["predicted"]))
    return {"labels": labels, "matrix": matrix, "top_errors": errors[:6]}


def _build_figures() -> list[dict[str, Any]]:
    figures: list[dict[str, Any]] = []
    for filename, title, description in FIGURE_CATALOG:
        path = FIGURES_DIR / filename
        exists = path.is_file()
        figures.append(
            {
                "name": filename,
                "title": title,
                "description": description,
                "url": f"/figures/{filename}",
                "available": exists,
                "size_bytes": path.stat().st_size if exists else 0,
            }
        )
    return figures


def _build_augmentation_comparison(experiments: list[dict[str, Any]]) -> dict[str, Any]:
    comparison: dict[str, Any] = {}
    for row in experiments:
        architecture = str(row.get("architecture", ""))
        augmentation = str(row.get("augmentation", ""))
        comparison.setdefault(architecture, {})[augmentation] = {
            key: row.get(key)
            for key in (
                "experiment",
                "test_accuracy",
                "test_f1_macro",
                "test_f1_weighted",
                "val_f1_macro",
                "test_loss",
                "training_time_sec",
                "model_size_mb",
            )
        }
    return comparison


def build_metrics_payload() -> dict[str, Any]:
    experiments = _read_experiments()
    report = _read_classification_report()
    confusion = _read_confusion_matrix()
    dataset_summary = _load_json(METRICS_DIR / "dataset_summary.json", {})
    if not isinstance(dataset_summary, dict):
        dataset_summary = {}

    analysis_path = METRICS_DIR / "analysis.md"
    try:
        analysis_markdown = analysis_path.read_text(encoding="utf-8")
    except OSError:
        analysis_markdown = ""

    best_experiment = next(
        (row for row in experiments if row.get("is_best")), experiments[0] if experiments else None
    )
    best_model = dict(MODEL_INFO)
    if best_experiment:
        for key in (
            "val_f1_macro",
            "test_accuracy",
            "test_precision_macro",
            "test_recall_macro",
            "test_f1_macro",
            "test_f1_weighted",
            "test_loss",
            "training_time_sec",
            "model_size_mb",
            "epochs_run",
            "fine_tuning_used",
            "augmentation",
            "model_file",
        ):
            best_model[key] = best_experiment.get(key)

    return {
        "success": True,
        "best_model": best_model,
        "class_names": list(MODEL_INFO["class_names"]),
        "total_experiments": len(experiments),
        "experiments": experiments,
        "augmentation_comparison": _build_augmentation_comparison(experiments),
        "classification_report": report,
        "confusion_matrix": confusion,
        "dataset_summary": dataset_summary,
        "analysis_markdown": analysis_markdown,
        "figures": _build_figures(),
    }


# ---------------------------------------------------------------------------
# Request gambar, inferensi, dan perbandingan model
# ---------------------------------------------------------------------------
def _read_sample_bytes(sample_name: str) -> tuple[bytes, str]:
    sample_path = _resolve_sample(sample_name)
    if sample_path is None:
        raise RequestError(
            "Contoh gambar tidak ditemukan. Pilih contoh yang tersedia di halaman.",
            404,
        )
    try:
        raw = sample_path.read_bytes()
    except OSError as exc:
        raise RequestError("Contoh gambar gagal dibaca.", 500) from exc
    if len(raw) > MAX_FILE_SIZE:
        raise RequestError("Ukuran file melebihi batas maksimal 10 MB.", 413)
    return raw, sample_path.name


def _decode_base64_payload(value: Any) -> bytes:
    if not isinstance(value, str) or not value.strip():
        raise RequestError("Data gambar base64 kosong.", 400)
    text = value.strip()
    if text.startswith("data:"):
        try:
            header, text = text.split(",", 1)
        except ValueError as exc:
            raise RequestError("Format data URL gambar tidak valid.", 400) from exc
        if ";base64" not in header.lower():
            raise RequestError("Data URL gambar harus memakai encoding base64.", 400)
    compact = "".join(text.split())
    try:
        raw = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise RequestError(
            "Data gambar base64 tidak valid. Pastikan gambar dikodekan dengan benar.",
            400,
        ) from exc
    if not raw:
        raise RequestError("File gambar kosong. Silakan pilih gambar lain.", 400)
    if len(raw) > MAX_FILE_SIZE:
        raise RequestError("Ukuran file melebihi batas maksimal 10 MB.", 413)
    return raw


def _extract_image_request() -> tuple[dict[str, Any], Image.Image, str]:
    """Ambil parameter + gambar dari multipart/form atau JSON (base64/sample)."""
    params: dict[str, Any]
    raw: Optional[bytes] = None
    display_name = ""

    if request.is_json:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise RequestError("Body JSON tidak valid atau kosong.", 400)
        params = dict(payload)
        sample_name = str(params.get("sample") or "").strip()
        if sample_name:
            raw, display_name = _read_sample_bytes(sample_name)
        else:
            encoded: Optional[str] = None
            for key in ("image", "image_base64", "file", "file_base64"):
                value = params.get(key)
                if isinstance(value, str) and value.strip():
                    encoded = value
                    break
            if encoded is None:
                raise RequestError(
                    "Tidak ada gambar yang dikirim. Sertakan field 'image' (base64/data URL) "
                    "atau field 'sample' pada body JSON.",
                    400,
                )
            display_name = _safe_display_filename(
                str(params.get("filename") or "gambar-upload.jpg")
            )
            extension = Path(display_name).suffix.lower()
            if extension and extension not in ALLOWED_EXTENSIONS:
                raise RequestError(
                    "Format file tidak didukung. Gunakan gambar JPG, JPEG, PNG, atau WEBP.",
                    400,
                )
            raw = _decode_base64_payload(encoded)
    else:
        params = {str(key): request.form.get(key) for key in request.form.keys()}
        upload = request.files.get("file") or request.files.get("image")
        sample_name = str(params.get("sample") or "").strip()

        if upload is not None and upload.filename:
            display_name = _safe_display_filename(upload.filename)
            extension = Path(display_name).suffix.lower()
            if extension not in ALLOWED_EXTENSIONS:
                raise RequestError(
                    "Format file tidak didukung. Gunakan gambar JPG, JPEG, PNG, atau WEBP.",
                    400,
                )
            raw = upload.stream.read(MAX_FILE_SIZE + 1)
            if not raw:
                raise RequestError(
                    "File gambar kosong. Silakan pilih gambar lain.", 400
                )
            if len(raw) > MAX_FILE_SIZE:
                raise RequestError(
                    "Ukuran file melebihi batas maksimal 10 MB.", 413
                )
        elif sample_name:
            raw, display_name = _read_sample_bytes(sample_name)
        else:
            raise RequestError(
                "Tidak ada gambar yang dikirim. Gunakan field 'file' (multipart/form-data) "
                "atau field 'sample'.",
                400,
            )

    try:
        pil_image = decode_image(raw or b"")
    except ImageValidationError as exc:
        raise RequestError(str(exc), 400) from exc
    return params, pil_image, display_name


def _parse_include_gradcam(
    params: dict[str, Any], configs: list[tuple[str, bool]], mode: str
) -> bool:
    raw = params.get("include_gradcam")
    if raw is None:
        raw = params.get("gradcam")
    if raw is None or str(raw).strip() == "":
        # Side-by-side (<= 2 model) default Grad-CAM aktif; Compare All default nonaktif.
        return mode != "all" and len(configs) <= 2
    try:
        return bool(
            _parse_bool(raw, default=False, field="include_gradcam")
        )
    except ValueError as exc:
        raise RequestError(str(exc), 400) from exc


def _run_single_prediction(
    predictor: GradCAMExplainer,
    pil_image: Image.Image,
    architecture: str,
    use_aug: bool,
    include_gradcam: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    result = predictor.predict(
        pil_image, top_k=3, with_gradcam=bool(include_gradcam)
    )
    pred_label = str(result["prediction"])
    pred_info = class_info(pred_label)

    top_k: list[dict[str, Any]] = []
    for item in result["top_k"]:
        meta = class_info(str(item["label"]))
        probability = float(item["probability"])
        top_k.append(
            {
                "label": item["label"],
                "title": meta["title"],
                "english": meta.get("english"),
                "probability": round(probability, 8),
                "confidence": round(probability * 100.0, 4),
            }
        )

    gradcam_payload: dict[str, Any]
    if not include_gradcam:
        gradcam_payload = {
            "available": False,
            "skipped": True,
            "target_class": pred_label,
            "reason": "Grad-CAM tidak diaktifkan untuk perbandingan ini.",
        }
    elif result.get("cam") is not None and predictor.gradcam_available:
        try:
            images = predictor.render_gradcam(pil_image, result["cam"])
            gradcam_payload = {
                "available": True,
                "layer": result.get("layer") or predictor.conv_layer_name,
                "target_class": pred_label,
                "original": images["original"],
                "heatmap": images["heatmap"],
                "overlay": images["overlay"],
            }
        except Exception:
            logger.exception("Gagal merender Grad-CAM")
            gradcam_payload = {
                "available": False,
                "target_class": pred_label,
                "reason": "Grad-CAM gagal dirender untuk gambar ini.",
            }
    else:
        gradcam_payload = {
            "available": False,
            "target_class": pred_label,
            "reason": "Grad-CAM tidak tersedia untuk model ini.",
        }

    inference_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
    probability = float(result["probability"])
    predictor_info = getattr(predictor, "info", {}) or {}
    expected_meta = _model_metadata(
        architecture, bool(use_aug), _resolve_registry_path(architecture, bool(use_aug))
    )
    model_payload = {
        key: predictor_info.get(key, expected_meta.get(key))
        for key in (
            "experiment",
            "architecture",
            "architecture_name",
            "augmentation",
            "augmentation_label",
            "use_aug",
            "display_name",
            "input_size",
            "selected_on",
            "model_file",
            "is_best_model",
        )
    }
    model_payload["input_size"] = int(model_payload.get("input_size") or 224)

    return {
        "success": True,
        "experiment": model_payload["experiment"],
        "architecture": model_payload["architecture"],
        "architecture_name": model_payload["architecture_name"],
        "augmentation": model_payload["augmentation"],
        "augmentation_label": model_payload["augmentation_label"],
        "use_aug": bool(use_aug),
        "display_name": model_payload["display_name"],
        "input_size": model_payload["input_size"],
        "is_best_model": _is_best_config(architecture, bool(use_aug)),
        "prediction": {
            "label": pred_label,
            "title": pred_info["title"],
            "english": pred_info.get("english"),
            "probability": round(probability, 8),
            "confidence": round(probability * 100.0, 4),
        },
        "top_k": top_k,
        "class_info": pred_info,
        "description": pred_info["description"],
        "gradcam": gradcam_payload,
        "model": model_payload,
        "inference_ms": inference_ms,
    }


def _build_consensus(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        return {
            "prediction": None,
            "label": None,
            "title": None,
            "count": 0,
            "total": 0,
            "percentage": 0.0,
            "unanimous": False,
            "has_majority": False,
            "summary": "Tidak ada model yang berhasil dijalankan.",
            "display_summary": "Tidak ada model yang berhasil dijalankan.",
            "distribution": [],
        }

    counts: Counter[str] = Counter()
    titles: dict[str, str] = {}
    first_seen: dict[str, int] = {}
    for index, item in enumerate(results):
        prediction = item.get("prediction") or {}
        label = str(prediction.get("label") or "")
        if not label:
            continue
        if label not in first_seen:
            first_seen[label] = index
        titles[label] = str(prediction.get("title") or class_info(label)["title"])
        counts[label] += 1

    if not counts:
        return {
            "prediction": None,
            "label": None,
            "title": None,
            "count": 0,
            "total": total,
            "percentage": 0.0,
            "unanimous": False,
            "has_majority": False,
            "summary": "Tidak ada prediksi yang valid.",
            "display_summary": "Tidak ada prediksi yang valid.",
            "distribution": [],
        }

    ordered_labels = sorted(counts, key=lambda label: (-counts[label], first_seen[label]))
    top_label = ordered_labels[0]
    count = counts[top_label]
    title = titles[top_label]
    percentage = round(count / total * 100.0, 2)
    distribution = [
        {
            "label": label,
            "title": titles[label],
            "count": counts[label],
            "percentage": round(counts[label] / total * 100.0, 2),
        }
        for label in ordered_labels
    ]
    return {
        "prediction": top_label,
        "label": top_label,
        "title": title,
        "english": class_info(top_label).get("english"),
        "count": count,
        "total": total,
        "percentage": percentage,
        "unanimous": count == total,
        "has_majority": count * 2 > total,
        "summary": f"{count}/{total} model sepakat memprediksi: {top_label}",
        "display_summary": f"{count}/{total} model sepakat memprediksi: {title} ({top_label})",
        "distribution": distribution,
    }


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(
    __name__,
    template_folder=str(TEMPLATES_DIR),
    static_folder=str(STATIC_DIR),
    static_url_path="/static",
)


@app.after_request
def _set_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["JSON_SORT_KEYS"] = False
try:  # Flask >= 2.2
    app.json.ensure_ascii = False
except Exception:  # pragma: no cover
    pass


def _error_response(message: str, status: int):
    return jsonify({"success": False, "error": message}), status


@app.get("/")
def landing():
    return render_template(
        "landing.html",
        active_page="landing",
        stats=build_landing_stats(),
        architectures=architecture_catalog(),
    )


@app.get("/predict")
def predict_page():
    payload = build_models_payload()
    return render_template(
        "predict.html",
        active_page="predict",
        architectures=payload["architectures"],
        best_model=payload["best_model"],
    )


@app.get("/preprocessing")
def preprocessing_page():
    dataset_summary = _load_json(METRICS_DIR / "dataset_summary.json", {})
    if not isinstance(dataset_summary, dict):
        dataset_summary = {}
    gallery = [
        {
            "filename": "sample_images_grid.png",
            "title": "Contoh Gambar per Kelas",
            "caption": "Lima sampel dari setiap kelas cuaca (11 kelas).",
        },
        {
            "filename": "augmentation_preview.png",
            "title": "Pratinjau Augmentasi",
            "caption": "Flip, rotasi, zoom, kontras, dan brightness khusus data train.",
        },
        {
            "filename": "class_distribution.png",
            "title": "Distribusi 11 Kelas",
            "caption": "Jumlah gambar valid setelah deduplikasi MD5.",
        },
    ]
    figures = [
        {
            **item,
            "url": url_for("figure_file", filename=item["filename"]),
            "available": (FIGURES_DIR / item["filename"]).is_file(),
        }
        for item in gallery
    ]
    arch_display = {
        "custom_cnn": "Custom CNN",
        "resnet50": "ResNet50",
        "vgg16": "VGG16",
        "inceptionv3": "InceptionV3",
        "mobilenetv2": "MobileNetV2",
    }
    arch_specs = [
        {
            "id": arch_id,
            "name": arch_display.get(arch_id, arch_id),
            "input_size": int(spec["size"]),
            "preprocessing": spec["preprocessing"],
            "fine_tuning": spec.get("base") is not None,
        }
        for arch_id, spec in ARCH_SPECS.items()
    ]
    return render_template(
        "preprocessing.html",
        active_page="preprocessing",
        steps=get_pipeline_steps(),
        arch_specs=arch_specs,
        dataset_summary=dataset_summary,
        figures=figures,
    )


@app.get("/analytics")
def analytics_page():
    return render_template("analytics.html", active_page="analytics")


@app.get("/health")
def health():
    default_arch, default_aug = _default_model_config()
    available = _nonempty_file(_resolve_registry_path(default_arch, default_aug))
    with _model_cache_lock:
        loaded_models = list(_model_cache.keys())
        gradcam_ready = any(
            predictor.gradcam_available for predictor in _model_cache.values()
        )
    loaded = bool(loaded_models)
    payload = {
        "status": "ok" if available or loaded else "degraded",
        "service": APP_NAME,
        "version": APP_VERSION,
        "model_available": available,
        "model_loaded": loaded,
        "loaded_models": loaded_models,
        "model_url_configured": bool((os.environ.get("MODEL_URL") or "").strip()),
        "gradcam_available": gradcam_ready,
        "cache": {"limit": _cache_limit(), "loaded": len(loaded_models)},
        "best_model": {
            "experiment": _experiment_key(default_arch, default_aug),
            "architecture": default_arch,
            "architecture_name": _architecture_name(default_arch),
            "use_aug": default_aug,
            "augmentation": _augmentation_key(default_aug),
            "display_name": _model_display_name(default_arch, default_aug),
            "input_size": int(ARCHITECTURES[default_arch]["input_size"]),
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return jsonify(payload), 200


@app.get("/api/models")
def api_models():
    try:
        return jsonify(build_models_payload())
    except Exception:
        logger.exception("Gagal membaca katalog model")
        return _error_response(
            "Gagal memuat katalog model. Pastikan folder artifacts/models dapat diakses.",
            500,
        )


@app.get("/api/samples")
def api_samples():
    return jsonify({"success": True, "samples": _list_samples()})


@app.get("/api/metrics")
def api_metrics():
    try:
        return jsonify(build_metrics_payload())
    except Exception:
        logger.exception("Gagal memuat data metrik")
        return _error_response(
            "Gagal memuat data metrik model. Pastikan folder artifacts/metrics lengkap.",
            500,
        )


@app.get("/figures/<path:filename>")
def figure_file(filename: str):
    return send_from_directory(FIGURES_DIR, filename, max_age=3600)


@app.post("/api/predict")
def api_predict():
    started = time.perf_counter()
    try:
        params, pil_image, display_name = _extract_image_request()
        architecture, use_aug = _parse_single_model_options(params)
    except RequestError as exc:
        return _error_response(exc.message, exc.status)
    except ValueError as exc:
        return _error_response(str(exc), 400)

    try:
        predictor = get_predictor(architecture, use_aug)
    except ModelUnavailableError as exc:
        logger.warning("Model tidak tersedia: %s", exc)
        return _error_response(str(exc), 503)
    except Exception:
        logger.exception(
            "Gagal memuat model %s", _experiment_key(architecture, use_aug)
        )
        return _error_response(
            "Model gagal dimuat di server. Periksa log server atau konfigurasi MODEL_URL.",
            500,
        )

    try:
        result = _run_single_prediction(
            predictor,
            pil_image,
            architecture,
            use_aug,
            include_gradcam=True,
        )
        elapsed_ms = max(1, int(round((time.perf_counter() - started) * 1000)))
        return jsonify(
            {
                "success": True,
                "filename": display_name,
                **result,
                "elapsed_ms": elapsed_ms,
            }
        )
    except Exception:
        logger.exception("Gagal melakukan prediksi")
        return _error_response(
            "Terjadi kesalahan saat memproses gambar. Silakan coba lagi.", 500
        )


@app.post("/api/predict/compare")
def api_predict_compare():
    started = time.perf_counter()
    try:
        params, pil_image, display_name = _extract_image_request()
        configs, compare_mode = _parse_compare_configs(params)
        include_gradcam = _parse_include_gradcam(params, configs, compare_mode)
    except RequestError as exc:
        return _error_response(exc.message, exc.status)
    except ValueError as exc:
        return _error_response(str(exc), 400)

    results: list[dict[str, Any]] = []
    successes: list[dict[str, Any]] = []

    for index, (architecture, use_aug) in enumerate(configs):
        experiment = _experiment_key(architecture, use_aug)
        base_meta = _model_metadata(
            architecture, use_aug, _resolve_registry_path(architecture, use_aug)
        )
        predictor: Optional[GradCAMExplainer] = None
        error_item: Optional[dict[str, Any]] = None
        try:
            predictor = get_predictor(architecture, use_aug)
        except ModelUnavailableError as exc:
            logger.warning("Model %s tidak tersedia untuk perbandingan: %s", experiment, exc)
            error_item = {
                "success": False,
                "index": index,
                **base_meta,
                "error": str(exc),
                "error_type": "unavailable",
                "prediction": None,
                "top_k": [],
                "description": "",
                "gradcam": {
                    "available": False,
                    "skipped": True,
                    "reason": str(exc),
                },
                "model": base_meta,
                "inference_ms": 0,
            }
        except Exception:
            logger.exception("Gagal memuat model %s untuk perbandingan", experiment)
            error_item = {
                "success": False,
                "index": index,
                **base_meta,
                "error": f"Model {_model_display_name(architecture, use_aug)} gagal dimuat di server.",
                "error_type": "load_error",
                "prediction": None,
                "top_k": [],
                "description": "",
                "gradcam": {
                    "available": False,
                    "skipped": True,
                    "reason": "Model gagal dimuat.",
                },
                "model": base_meta,
                "inference_ms": 0,
            }

        if error_item is not None:
            results.append(error_item)
            continue

        try:
            assert predictor is not None
            item = _run_single_prediction(
                predictor,
                pil_image,
                architecture,
                use_aug,
                include_gradcam=include_gradcam,
            )
            item["index"] = index
            results.append(item)
            successes.append(item)
        except Exception:
            logger.exception("Gagal memproses perbandingan untuk model %s", experiment)
            results.append(
                {
                    "success": False,
                    "index": index,
                    **base_meta,
                    "error": (
                        f"Terjadi kesalahan saat memproses gambar dengan model "
                        f"{_model_display_name(architecture, use_aug)}."
                    ),
                    "error_type": "inference_error",
                    "prediction": None,
                    "top_k": [],
                    "description": "",
                    "gradcam": {
                        "available": False,
                        "skipped": True,
                        "reason": "Inferensi gagal.",
                    },
                    "model": base_meta,
                    "inference_ms": 0,
                }
            )

    if not successes:
        all_unavailable = bool(results) and all(
            item.get("error_type") == "unavailable" for item in results
        )
        first_error = results[0].get("error") if results else ""
        status = 503 if all_unavailable else 500
        message = "Tidak ada model yang berhasil dijalankan."
        if first_error:
            message = f"{message} {first_error}"
        return _error_response(message, status)

    consensus = _build_consensus(successes)
    default_arch, default_aug = _default_model_config()
    succeeded_count = len(successes)
    failed_count = len(results) - succeeded_count
    effective_mode = (
        "all"
        if compare_mode == "all"
        else ("side" if len(configs) == 2 else compare_mode)
    )
    elapsed_ms = max(1, int(round((time.perf_counter() - started) * 1000)))

    return jsonify(
        {
            "success": True,
            "filename": display_name,
            "mode": effective_mode,
            "include_gradcam": include_gradcam,
            "requested_models": len(configs),
            "completed_models": succeeded_count,
            "failed_models": failed_count,
            "partial": failed_count > 0,
            "results": results,
            "consensus": consensus,
            "best_model": {
                "experiment": _experiment_key(default_arch, default_aug),
                "architecture": default_arch,
                "architecture_name": _architecture_name(default_arch),
                "use_aug": default_aug,
                "augmentation": _augmentation_key(default_aug),
                "display_name": _model_display_name(default_arch, default_aug),
            },
            "total_inference_ms": sum(
                int(item.get("inference_ms") or 0) for item in successes
            ),
            "elapsed_ms": elapsed_ms,
        }
    )


@app.errorhandler(HTTPException)
def handle_http_exception(error: HTTPException):
    if request.path.startswith("/api/"):
        code = error.code or 500
        if code == 413:
            message = "Ukuran file terlalu besar. Maksimal 10 MB."
        elif code == 404:
            message = "Endpoint API tidak ditemukan."
        elif code == 405:
            message = "Metode HTTP tidak didukung untuk endpoint ini."
        else:
            message = error.description or error.name
        return _error_response(message, code)
    return error.get_response()


def _preload_model_if_configured() -> None:
    # Default malas: model dimuat saat pertama kali dipakai. Set PRELOAD_MODEL=1
    # hanya bila ingin memanaskan model default saat server dijalankan.
    flag = os.environ.get("PRELOAD_MODEL", "0").strip().lower()
    if flag in {"0", "false", "no", "off", ""}:
        return
    try:
        started = time.time()
        predictor = get_predictor()
        print(
            f"[{APP_NAME}] Model default siap dalam {time.time() - started:.1f} dtk "
            f"(Grad-CAM layer: {predictor.conv_layer_name}).",
            flush=True,
        )
    except ModelUnavailableError as exc:
        logger.warning("Model belum tersedia saat startup: %s", exc)
    except Exception:
        logger.exception("Gagal memuat model saat startup")


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0").strip().lower() in {"1", "true", "yes"}
    _preload_model_if_configured()
    app.run(host=host, port=port, debug=debug, use_reloader=False)


if __name__ == "__main__":
    main()
