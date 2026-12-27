"""Pengujian endpoint dan validasi Custom Web AI WeatherVision."""

from __future__ import annotations

import io
import json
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


def _config_available(architecture: str, use_aug: bool) -> bool:
    path = app_module._resolve_registry_path(architecture, use_aug)
    return path.is_file() and path.stat().st_size > 0


CUSTOM_NOAUG_AVAILABLE = _config_available("custom_cnn", False)
CUSTOM_WITHAUG_AVAILABLE = _config_available("custom_cnn", True)
requires_custom_noaug = pytest.mark.skipif(
    not CUSTOM_NOAUG_AVAILABLE,
    reason="Model custom_cnn_no_aug.keras tidak tersedia.",
)
requires_custom_pair = pytest.mark.skipif(
    not (CUSTOM_NOAUG_AVAILABLE and CUSTOM_WITHAUG_AVAILABLE),
    reason="Model custom_cnn_no_aug/custom_cnn_with_aug tidak tersedia.",
)


@pytest.fixture(scope="module")
def client():
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as test_client:
        yield test_client


def test_landing_page_returns_web_ui(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.content_type.startswith("text/html")
    html = response.get_data(as_text=True)
    assert "WeatherVision" in html
    assert "Uji Model" in html
    assert "Lihat Analitik" in html
    assert "Gambar Valid" in html
    assert 'id="landing-aug-chart"' in html
    assert 'id="landing-eda-chart"' in html
    assert 'class="arch-strip-5"' in html
    assert 'id="right-top3-list"' in html
    assert 'id="right-eda-highlights"' in html
    assert "/static/style.css" in html
    assert "/static/app.js" in html
    assert 'class="page-landing"' in html


def test_predict_page_returns_modes_and_config_controls(client):
    response = client.get("/predict")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'class="page-predict"' in html
    assert "Single Model" in html
    assert "Side-by-Side Comparison" in html
    assert "Compare All" in html
    assert 'id="upload-area"' in html
    assert 'id="predict-btn"' in html
    assert 'id="model-checklist"' in html
    assert 'id="result-panel"' in html
    assert html.count('class="all-model-check"') == 10
    assert "Acak Lagi" not in html


def test_analytics_page_returns_dashboard(client):
    response = client.get("/analytics")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'class="page-analytics"' in html
    assert "Analisis Model" in html
    assert 'id="kpi-accuracy"' in html
    assert 'id="experiments-tbody"' in html
    assert 'id="confusion-matrix-wrap"' in html
    assert 'id="figures-gallery"' in html


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["service"] == "WeatherVision"
    assert payload["status"] in {"ok", "degraded"}
    assert isinstance(payload["model_available"], bool)
    assert isinstance(payload["model_loaded"], bool)
    assert isinstance(payload["gradcam_available"], bool)
    assert isinstance(payload["loaded_models"], list)
    assert payload["cache"]["limit"] >= 1
    assert payload["cache"]["loaded"] == len(payload["loaded_models"])
    assert payload["version"] == app_module.APP_VERSION
    assert payload["best_model"]["experiment"] == "resnet50_with_aug"
    assert payload["best_model"]["architecture"] == "resnet50"
    assert payload["best_model"]["use_aug"] is True


def test_models_endpoint_lists_registry_catalog(client):
    response = client.get("/api/models")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["total_architectures"] == 5
    assert payload["total_models"] == 10
    architectures = payload["architectures"]
    assert [arch["id"] for arch in architectures] == [
        "custom_cnn", "resnet50", "vgg16", "inceptionv3", "mobilenetv2",
    ]
    assert all(len(arch["options"]) == 2 for arch in architectures)
    by_id = {arch["id"]: arch for arch in architectures}
    assert by_id["inceptionv3"]["input_size"] == 299
    assert by_id["custom_cnn"]["input_size"] == 224
    assert by_id["resnet50"]["available_count"] == 2
    assert by_id["resnet50"]["total_count"] == 2
    models = payload["models"]
    assert len(models) == 10
    assert {model["experiment"] for model in models} == {
        f"{arch}_{scenario}"
        for arch in ("custom_cnn", "resnet50", "vgg16", "inceptionv3", "mobilenetv2")
        for scenario in ("no_aug", "with_aug")
    }
    assert payload["available_models"] == sum(1 for model in models if model["available"])
    assert payload["best_model"]["experiment"] == "resnet50_with_aug"
    assert payload["best_model"]["display_name"] == "ResNet50 + Aug"
    assert payload["cache"]["limit"] >= 1


def test_compare_mode_all_defaults_to_full_registry_without_loading_models():
    configs, mode = app_module._parse_compare_configs({"mode": "all"})
    assert mode == "all"
    assert len(configs) == 10
    assert configs[0] == ("custom_cnn", False)
    assert configs[-1] == ("mobilenetv2", True)


def test_compare_mode_requires_models(client):
    response = client.post("/api/predict/compare", data={"sample": "rain"})
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert "models" in payload["error"]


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


def test_predict_rejects_unknown_architecture(client):
    response = client.post(
        "/api/predict",
        data={"sample": "rain", "architecture": "model-ajaib"},
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert "tidak dikenal" in payload["error"]


def test_predict_rejects_invalid_use_aug_value(client):
    response = client.post(
        "/api/predict",
        data={"sample": "rain", "architecture": "custom_cnn", "use_aug": "mungkin"},
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert "use_aug" in payload["error"]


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


@requires_custom_noaug
def test_predict_architecture_and_no_aug_override(client):
    response = client.post(
        "/api/predict",
        data={"sample": "rain", "architecture": "custom_cnn", "use_aug": "false"},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["experiment"] == "custom_cnn_no_aug"
    assert payload["architecture"] == "custom_cnn"
    assert payload["architecture_name"] == "Custom CNN"
    assert payload["use_aug"] is False
    assert payload["augmentation_label"] == "No-Aug"
    assert payload["is_best_model"] is False
    assert payload["model"]["experiment"] == "custom_cnn_no_aug"
    assert payload["model"]["use_aug"] is False
    assert len(payload["top_k"]) == 3
    assert payload["gradcam"]["available"] is True
    assert payload["gradcam"]["layer"]
    assert payload["gradcam"]["original"].startswith("data:image/jpeg;base64,")


@requires_custom_pair
def test_compare_side_by_side_returns_cards_consensus_and_gradcam(client):
    models = [
        {"arch": "custom_cnn", "use_aug": False},
        {"arch": "custom_cnn", "use_aug": True},
    ]
    response = client.post(
        "/api/predict/compare",
        data={"sample": "rain", "mode": "side", "models": json.dumps(models)},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["mode"] == "side"
    assert payload["include_gradcam"] is True
    assert payload["requested_models"] == 2
    assert payload["completed_models"] == 2
    assert payload["failed_models"] == 0
    assert payload["partial"] is False
    results = payload["results"]
    assert len(results) == 2
    assert [item["experiment"] for item in results] == [
        "custom_cnn_no_aug", "custom_cnn_with_aug",
    ]
    for item in results:
        assert item["success"] is True
        assert item["architecture"] == "custom_cnn"
        assert item["input_size"] == 224
        assert item["is_best_model"] is False
        assert item["prediction"]["label"] in app_module.MODEL_INFO["class_names"]
        assert len(item["top_k"]) == 3
        assert item["description"]
        assert item["gradcam"]["available"] is True
        assert item["gradcam"]["layer"]
        assert item["gradcam"]["overlay"].startswith("data:image/jpeg;base64,")
        assert item["inference_ms"] >= 0

    consensus = payload["consensus"]
    assert consensus["total"] == 2
    assert 1 <= consensus["count"] <= 2
    assert consensus["prediction"] in app_module.MODEL_INFO["class_names"]
    assert consensus["display_summary"]
    assert sum(entry["count"] for entry in consensus["distribution"]) == 2
    assert payload["elapsed_ms"] >= 1
    assert payload["total_inference_ms"] >= 0


@requires_custom_pair
def test_compare_all_defaults_to_no_gradcam(client):
    models = [
        {"arch": "custom_cnn", "use_aug": False},
        {"arch": "custom_cnn", "use_aug": True},
    ]
    response = client.post(
        "/api/predict/compare",
        data={"sample": "rain", "mode": "all", "models": json.dumps(models)},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["mode"] == "all"
    assert payload["include_gradcam"] is False
    assert payload["partial"] is False
    assert len(payload["results"]) == 2
    for item in payload["results"]:
        assert item["success"] is True
        assert item["gradcam"]["available"] is False
        assert item["gradcam"]["skipped"] is True
        assert "tidak diaktifkan" in item["gradcam"]["reason"]


@requires_custom_noaug
def test_compare_partial_failure_keeps_successful_models(client, monkeypatch):
    original_get_predictor = app_module.get_predictor

    def fake_get_predictor(architecture=None, use_aug=None):
        if architecture == "vgg16":
            raise app_module.ModelUnavailableError("Model VGG16 sedang tidak tersedia.")
        return original_get_predictor(architecture, use_aug)

    monkeypatch.setattr(app_module, "get_predictor", fake_get_predictor)
    models = [
        {"arch": "custom_cnn", "use_aug": False},
        {"arch": "vgg16", "use_aug": False},
    ]
    response = client.post(
        "/api/predict/compare",
        data={"sample": "rain", "mode": "side", "models": json.dumps(models)},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["partial"] is True
    assert payload["requested_models"] == 2
    assert payload["completed_models"] == 1
    assert payload["failed_models"] == 1
    assert payload["results"][0]["success"] is True
    failed = payload["results"][1]
    assert failed["success"] is False
    assert failed["experiment"] == "vgg16_no_aug"
    assert failed["error_type"] == "unavailable"
    assert "tidak tersedia" in failed["error"]
    assert failed["prediction"] is None
    assert failed["gradcam"]["skipped"] is True
    consensus = payload["consensus"]
    assert consensus["total"] == 1
    assert consensus["count"] == 1
    assert consensus["unanimous"] is True


def test_compare_all_unavailable_returns_503(client, monkeypatch):
    def unavailable_predictor(architecture=None, use_aug=None):
        raise app_module.ModelUnavailableError("Model sedang offline untuk pengujian.")

    monkeypatch.setattr(app_module, "get_predictor", unavailable_predictor)
    models = [
        {"arch": "custom_cnn", "use_aug": False},
        {"arch": "vgg16", "use_aug": False},
    ]
    response = client.post(
        "/api/predict/compare",
        data={"sample": "rain", "mode": "side", "models": json.dumps(models)},
    )
    assert response.status_code == 503
    payload = response.get_json()
    assert payload["success"] is False
    assert "Tidak ada model yang berhasil dijalankan" in payload["error"]


def test_base_layout_preserves_ui_storage_and_reference_contracts(client):
    html = client.get("/").get_data(as_text=True)
    assert "weatherTheme" in html
    assert "weather-theme" in html
    assert 'id="starsLayer"' in html
    assert 'id="fxCanvas"' in html
    assert 'class="side-dock"' in html
    assert 'id="dock-models-btn"' in html
    assert 'id="open-settings-btn"' in html
    assert 'id="settings-modal"' in html
    assert 'id="settings-ref-model"' in html
    assert 'id="settings-health-status"' in html
    assert "weather-reset" in html
    assert 'id="reference-model-name"' in html
    assert 'name="theme-color"' in html
    assert 'class="mini-city pink reference-card"' in html
    assert 'class="mini-city orange"' in html
    assert "Eksplorasi Cepat" not in html
    assert "Acak Lagi" not in html


def test_analytics_page_includes_interactive_tabs_and_preserves_ids(client):
    html = client.get("/analytics").get_data(as_text=True)
    assert 'id="analytics-tabs"' in html
    assert 'role="tablist"' in html
    assert 'data-tab="overview"' in html
    assert 'data-tab="experiments"' in html
    assert 'data-tab="visuals"' in html
    assert 'id="panel-overview"' in html
    assert 'id="panel-experiments"' in html
    assert 'id="panel-visuals"' in html
    assert "Ringkasan" in html
    assert "Tabel 10 Eksperimen" in html
    assert "Grafik &amp; Confusion Matrix" in html
    assert 'id="kpi-accuracy"' in html
    assert 'id="experiments-tbody"' in html
    assert 'id="confusion-matrix-wrap"' in html
    assert 'id="figures-gallery"' in html


def test_models_endpoint_exposes_reference_priority_scores(client):
    payload = client.get("/api/models").get_json()
    by_exp = {model["experiment"]: model for model in payload["models"]}
    assert "resnet50_with_aug" in by_exp
    assert "resnet50_no_aug" in by_exp
    assert "vgg16_with_aug" in by_exp
    assert "mobilenetv2_no_aug" in by_exp
    vgg_score = by_exp["vgg16_with_aug"].get("val_f1_macro") or by_exp["vgg16_with_aug"].get("test_f1_macro")
    mb_score = by_exp["mobilenetv2_no_aug"].get("val_f1_macro") or by_exp["mobilenetv2_no_aug"].get("test_f1_macro")
    assert vgg_score is not None and mb_score is not None
    assert vgg_score > mb_score


def test_static_js_preserves_globals_and_storage_keys():
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "window.setWeatherCondition" in js
    assert "window.setTheme" in js
    assert "weatherTheme" in js
    assert "weather-theme" in js
    assert "lastWeatherCondition" in js
    assert "weatherReferenceModel" in js
    assert "resnet50_with_aug" in js
    assert "resnet50_no_aug" in js
    assert "initAnalyticsTabs" in js


def test_preprocessing_page_renders_steps_specs_and_figures(client):
    response = client.get("/preprocessing")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'class="page-preprocessing"' in html
    assert "Pipeline Preprocessing" in html
    assert html.find('aria-label="Beranda"') < html.find('aria-label="Preprocessing"') < html.find('aria-label="Uji Model"')
    assert 'href="/preprocessing"' in html
    assert "Validasi &amp; Deduplikasi Data" in html
    assert "Training 2-Tahap &amp; Evaluasi" in html
    for arch in ("Custom CNN", "ResNet50", "VGG16", "InceptionV3", "MobileNetV2"):
        assert arch in html
    for fig in ("sample_images_grid.png", "augmentation_preview.png", "class_distribution.png"):
        assert fig in html
