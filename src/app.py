"""WeatherVision - Flask API + web app untuk klasifikasi 11 kelas cuaca.

Endpoint:
    GET  /              Halaman utama (Custom Web)
    GET  /health        Health check deployment
    GET  /api/samples   Daftar contoh gambar bawaan
    GET  /api/metrics   Ringkasan metrik & data dashboard analisis
    POST /api/predict   Prediksi gambar + Top-3 + Grad-CAM (base64)
    GET  /figures/<fn>  Menyajikan grafik dari artifacts/figures
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import sys
import threading
import time
import warnings
import zipfile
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

from flask import Flask, jsonify, render_template, request, send_from_directory  # noqa: E402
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


_predictor: Optional[GradCAMExplainer] = None
_predictor_lock = threading.Lock()


def get_predictor() -> GradCAMExplainer:
    """Muat model + Grad-CAM sekali saja (thread-safe, lazy loading)."""
    global _predictor
    if _predictor is not None:
        return _predictor

    with _predictor_lock:
        if _predictor is not None:
            return _predictor

        info = MODEL_INFO
        model_path = ensure_model_file(info)
        logger.info("Memuat model %s ...", model_path)
        started = time.time()

        from tensorflow import keras

        model = keras.models.load_model(str(model_path), compile=False)
        preprocess = _preprocess_for(str(info.get("architecture", "resnet50")))
        predictor = GradCAMExplainer(
            model, info["class_names"], preprocess, info=info
        )
        _predictor = predictor
        logger.info(
            "Model siap dalam %.1f dtk (Grad-CAM: %s, layer: %s)",
            time.time() - started,
            predictor.gradcam_available,
            predictor.conv_layer_name,
        )
        return predictor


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
# Flask app
# ---------------------------------------------------------------------------
app = Flask(
    __name__,
    template_folder=str(TEMPLATES_DIR),
    static_folder=str(STATIC_DIR),
    static_url_path="/static",
)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["JSON_SORT_KEYS"] = False
try:  # Flask >= 2.2
    app.json.ensure_ascii = False
except Exception:  # pragma: no cover
    pass


def _error_response(message: str, status: int):
    return jsonify({"success": False, "error": message}), status


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    available = is_model_available()
    loaded = _predictor is not None
    payload = {
        "status": "ok" if available or loaded else "degraded",
        "service": APP_NAME,
        "version": APP_VERSION,
        "model_available": available,
        "model_loaded": loaded,
        "model_url_configured": bool((os.environ.get("MODEL_URL") or "").strip()),
        "gradcam_available": bool(_predictor and _predictor.gradcam_available),
        "best_model": {
            "experiment": MODEL_INFO.get("experiment"),
            "architecture": MODEL_INFO.get("architecture"),
            "input_size": MODEL_INFO.get("input_size"),
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return jsonify(payload), 200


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
    upload = request.files.get("file") or request.files.get("image")
    sample_name = (request.form.get("sample") or "").strip()
    raw: Optional[bytes] = None
    display_name = ""

    if upload is not None and upload.filename:
        display_name = _safe_display_filename(upload.filename)
        extension = Path(display_name).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            return _error_response(
                "Format file tidak didukung. Gunakan gambar JPG, JPEG, PNG, atau WEBP.",
                400,
            )
        raw = upload.stream.read(MAX_FILE_SIZE + 1)
        if not raw:
            return _error_response(
                "File gambar kosong. Silakan pilih gambar lain.", 400
            )
        if len(raw) > MAX_FILE_SIZE:
            return _error_response(
                "Ukuran file melebihi batas maksimal 10 MB.", 413
            )
    elif sample_name:
        sample_path = _resolve_sample(sample_name)
        if sample_path is None:
            return _error_response(
                "Contoh gambar tidak ditemukan. Pilih contoh yang tersedia di halaman.",
                404,
            )
        display_name = sample_path.name
        try:
            raw = sample_path.read_bytes()
        except OSError:
            return _error_response("Contoh gambar gagal dibaca.", 500)
        if len(raw) > MAX_FILE_SIZE:
            return _error_response(
                "Ukuran file melebihi batas maksimal 10 MB.", 413
            )
    else:
        return _error_response(
            "Tidak ada gambar yang dikirim. Gunakan field 'file' (multipart/form-data) "
            "atau field 'sample'.",
            400,
        )

    try:
        pil_image = decode_image(raw)
    except ImageValidationError as exc:
        return _error_response(str(exc), 400)

    try:
        predictor = get_predictor()
    except ModelUnavailableError as exc:
        logger.warning("Model tidak tersedia: %s", exc)
        return _error_response(str(exc), 503)
    except Exception:
        logger.exception("Gagal memuat model")
        return _error_response(
            "Model gagal dimuat di server. Periksa log server atau konfigurasi MODEL_URL.",
            500,
        )

    try:
        result = predictor.predict(pil_image, top_k=3, with_gradcam=True)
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
        if result.get("cam") is not None and predictor.gradcam_available:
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
                    "reason": "Grad-CAM gagal dirender untuk gambar ini.",
                }
        else:
            gradcam_payload = {
                "available": False,
                "reason": "Grad-CAM tidak tersedia untuk model ini.",
            }

        probability = float(result["probability"])
        elapsed_ms = int(round((time.perf_counter() - started) * 1000))
        return jsonify(
            {
                "success": True,
                "filename": display_name,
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
                "model": {
                    "experiment": MODEL_INFO.get("experiment"),
                    "architecture": MODEL_INFO.get("architecture"),
                    "input_size": MODEL_INFO.get("input_size"),
                    "selected_on": MODEL_INFO.get("selected_on"),
                },
                "elapsed_ms": elapsed_ms,
            }
        )
    except Exception:
        logger.exception("Gagal melakukan prediksi")
        return _error_response(
            "Terjadi kesalahan saat memproses gambar. Silakan coba lagi.", 500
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
    flag = os.environ.get("PRELOAD_MODEL", "1").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return
    try:
        started = time.time()
        predictor = get_predictor()
        print(
            f"[{APP_NAME}] Model siap dalam {time.time() - started:.1f} dtk "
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
