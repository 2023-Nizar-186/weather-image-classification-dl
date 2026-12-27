"""Pengujian endpoint dan validasi Custom Web AI WeatherVision."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import app as app_module  # noqa: E402

MODEL_FILE = app_module.model_file_path()
MODEL_AVAILABLE = MODEL_FILE.is_file() and MODEL_FILE.stat().st_size > 0
requires_model = pytest.mark.skipif(
    not MODEL_AVAILABLE,
    reason="artifacts/models/best_model.keras tidak tersedia; pengujian inferensi dilewati.",
)


@pytest.fixture(scope="module")
def client():
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as test_client:
        yield test_client


def test_index_returns_web_ui(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.content_type.startswith("text/html")
    html = response.get_data(as_text=True)
    assert "WeatherVision" in html
    assert "/static/style.css" in html
    assert "/static/app.js" in html


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["service"] == "WeatherVision"
    assert payload["status"] in {"ok", "degraded"}
    assert isinstance(payload["model_available"], bool)
    assert isinstance(payload["model_loaded"], bool)
    assert payload["version"] == app_module.APP_VERSION
    assert payload["best_model"]["experiment"] == "resnet50_with_aug"


def test_samples_endpoint_returns_all_classes(client):
    response = client.get("/api/samples")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    labels = [item["label"] for item in payload["samples"]]
    assert labels == app_module.MODEL_INFO["class_names"]
    for item in payload["samples"]:
        assert item["url"].startswith("/static/samples/")
        static_path = ROOT / "static" / "samples" / item["filename"]
        assert static_path.is_file()


def test_metrics_endpoint(client):
    response = client.get("/api/metrics")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["total_experiments"] == 10
    assert len(payload["experiments"]) == 10
    assert payload["best_model"]["experiment"] == "resnet50_with_aug"
    assert payload["best_model"]["architecture"] == "resnet50"
    assert payload["class_names"] == app_module.MODEL_INFO["class_names"]
    assert "resnet50" in payload["augmentation_comparison"]
    assert payload["classification_report"]
    assert len(payload["confusion_matrix"]["labels"]) == 11
    assert len(payload["confusion_matrix"]["matrix"]) == 11
    assert payload["confusion_matrix"]["top_errors"]
    assert payload["dataset_summary"]["total_valid"] == 6673
    assert payload["analysis_markdown"].strip()
    assert len(payload["figures"]) == 8
    assert any(figure["available"] for figure in payload["figures"])


def test_figure_endpoint(client):
    if not (app_module.FIGURES_DIR / "class_distribution.png").is_file():
        pytest.skip("Gambar artefak tidak tersedia.")
    response = client.get("/figures/class_distribution.png")
    assert response.status_code == 200
    assert response.content_type.startswith("image/png")
    assert len(response.data) > 0


def test_predict_rejects_unsupported_extension(client):
    response = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(b"data"), "catatan.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert "Format file tidak didukung" in payload["error"]


def test_predict_requires_file_or_sample(client):
    response = client.post("/api/predict")
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert "Tidak ada gambar" in payload["error"]


def test_predict_rejects_invalid_image_bytes(client):
    response = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(b"bukan gambar"), "palsu.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert "gambar yang valid" in payload["error"]


def test_predict_rejects_empty_upload(client):
    response = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(b""), "kosong.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert "kosong" in payload["error"].lower()


def test_predict_rejects_unknown_sample(client):
    response = client.post("/api/predict", data={"sample": "tidak-ada"})
    assert response.status_code == 404
    payload = response.get_json()
    assert payload["success"] is False
    assert "tidak ditemukan" in payload["error"].lower()


def test_predict_rejects_oversized_file(client):
    oversized = b"0" * (app_module.MAX_FILE_SIZE + 1)
    response = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(oversized), "besar.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 413
    payload = response.get_json()
    assert payload["success"] is False
    assert "10 MB" in payload["error"]


def test_unknown_api_endpoint_returns_json_404(client):
    response = client.get("/api/tidak-ada")
    assert response.status_code == 404
    payload = response.get_json()
    assert payload["success"] is False
    assert "tidak ditemukan" in payload["error"].lower()


@requires_model
def test_predict_sample_returns_top3_and_gradcam(client):
    response = client.post("/api/predict", data={"sample": "rain"})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    prediction = payload["prediction"]
    assert prediction["label"] in app_module.MODEL_INFO["class_names"]
    assert 0.0 <= prediction["confidence"] <= 100.0
    assert prediction["title"]
    assert len(payload["top_k"]) == 3
    assert payload["top_k"][0]["label"] == prediction["label"]
    assert payload["top_k"][0]["confidence"] >= payload["top_k"][1]["confidence"]
    assert payload["description"]
    assert payload["model"]["experiment"] == "resnet50_with_aug"
    assert payload["elapsed_ms"] >= 1

    gradcam = payload["gradcam"]
    assert gradcam["available"] is True
    assert gradcam["layer"]
    assert gradcam["target_class"] == prediction["label"]
    assert gradcam["original"].startswith("data:image/jpeg;base64,")
    assert gradcam["heatmap"].startswith("data:image/png;base64,")
    assert gradcam["overlay"].startswith("data:image/jpeg;base64,")


@requires_model
def test_predict_uploaded_file(client):
    sample_path = ROOT / "static" / "samples" / "snow.jpg"
    if not sample_path.is_file():
        pytest.skip("Contoh gambar snow.jpg tidak tersedia.")
    response = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(sample_path.read_bytes()), "salju-upload.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["filename"] == "salju-upload.jpg"
    assert payload["prediction"]["label"] in app_module.MODEL_INFO["class_names"]
    assert payload["prediction"]["label"] == "snow"
    assert len(payload["top_k"]) == 3
    assert payload["gradcam"]["available"] is True
