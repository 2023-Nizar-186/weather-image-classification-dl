"""Inferensi model cuaca dan Explainable AI (Grad-CAM).

Modul ini dipakai oleh ``src/app.py``. TensorFlow diimpor sekali di sini
(dengan pengaturan lingkungan yang ramah CPU) sedangkan bobot model tetap
dimuat secara malas oleh aplikasi.
"""

from __future__ import annotations

import base64
import io
import logging
import os
from typing import Any, Callable, Optional

# GradientTape dengan oneDNN pada beberapa build TensorFlow (mis. TF 2.22)
# bisa sangat lambat untuk ResNet50 di CPU. Nonaktifkan secara default.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras

logger = logging.getLogger(__name__)

try:  # pragma: no cover - bergantung versi TensorFlow
    tf.get_logger().setLevel("ERROR")
except Exception:
    pass


def _find_conv2d(container: keras.Model) -> Optional[keras.layers.Layer]:
    """Cari layer Conv2D terakhir secara rekursif (termasuk model bersarang)."""
    for layer in reversed(container.layers):
        if isinstance(layer, keras.layers.Conv2D):
            return layer
    for layer in reversed(container.layers):
        if isinstance(layer, keras.Model):
            found = _find_conv2d(layer)
            if found is not None:
                return found
    return None


def _find_nested_base(model: keras.Model) -> tuple[int, Optional[keras.Model]]:
    """Temukan model dasar (mis. ResNet50) yang tertanam di dalam model akhir."""
    for index, layer in enumerate(model.layers):
        if isinstance(layer, keras.Model) and _find_conv2d(layer) is not None:
            return index, layer
    return -1, None


def _to_pil_rgb(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    return Image.fromarray(array.astype(np.uint8), mode="RGB")


def _image_to_data_url(
    image: Image.Image,
    fmt: str = "JPEG",
    quality: int = 86,
    max_side: Optional[int] = None,
) -> str:
    """Ubah gambar menjadi data URL base64 (JPEG/PNG)."""
    img = image.convert("RGB")
    if max_side is not None and max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    if fmt.upper() == "PNG":
        img.save(buffer, format="PNG", optimize=True)
        mime = "image/png"
    else:
        img.save(
            buffer,
            format="JPEG",
            quality=quality,
            optimize=True,
            progressive=True,
        )
        mime = "image/jpeg"
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class GradCAMExplainer:
    """Wrapper inferensi + Grad-CAM untuk model klasifikasi cuaca.

    Parameter
    ---------
    model:
        Model Keras yang sudah dimuat (``compile=False``).
    class_names:
        Daftar nama kelas sesuai urutan output softmax.
    preprocess_fn:
        Fungsi preprocessing yang sesuai arsitektur (mis.
        ``keras.applications.resnet50.preprocess_input``).
    info:
        Metadata model dari ``best_model_info.json``.
    """

    def __init__(
        self,
        model: keras.Model,
        class_names: list[str],
        preprocess_fn: Callable[[tf.Tensor], tf.Tensor],
        info: Optional[dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.class_names = list(class_names)
        self.preprocess = preprocess_fn
        self.info = dict(info or {})
        self.input_size = int(self.info.get("input_size", 224))

        self.base_model: Optional[keras.Model] = None
        self.grad_model: Optional[keras.Model] = None
        self.conv_layer_name: Optional[str] = None
        self._grad_fn: Optional[Callable[[tf.Tensor], tuple]] = None
        self._forward_fn: Optional[Callable[[tf.Tensor], tf.Tensor]] = None

        self._build()

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        base_index, base_model = _find_nested_base(self.model)

        if base_model is not None:
            self.base_model = base_model
            conv_layer: Optional[keras.layers.Layer] = None

            # ResNet50: layer aktivasi terakhir blok konvolusi terakhir.
            names = {layer.name for layer in base_model.layers}
            if "conv5_block3_out" in names:
                candidate = base_model.get_layer("conv5_block3_out")
                if len(getattr(candidate.output, "shape", ())) == 4:
                    conv_layer = candidate
            if conv_layer is None:
                conv_layer = _find_conv2d(base_model)

            if conv_layer is not None:
                try:
                    head = base_model.output
                    for layer in list(self.model.layers)[base_index + 1 :]:
                        head = layer(head)
                    # Satu model fungsional end-to-end: input gambar -> [fitur konvolusi, probabilitas]
                    self.grad_model = keras.Model(
                        base_model.input, [conv_layer.output, head]
                    )
                    self.conv_layer_name = conv_layer.name
                except Exception:  # pragma: no cover - fallback untuk arsitektur lain
                    logger.exception("Gagal membangun graf Grad-CAM dari base model.")
                    self.grad_model = None
        else:
            conv_layer = _find_conv2d(self.model)
            if conv_layer is not None:
                try:
                    self.grad_model = keras.Model(
                        self.model.input, [conv_layer.output, self.model.output]
                    )
                    self.conv_layer_name = conv_layer.name
                except Exception:  # pragma: no cover
                    logger.exception("Gagal membangun graf Grad-CAM.")
                    self.grad_model = None

        self._build_functions()

    def _build_functions(self) -> None:
        grad_model = self.grad_model

        if grad_model is not None:

            @tf.function(reduce_retracing=True)
            def _grad_step(batch: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
                with tf.GradientTape() as tape:
                    conv_outputs, probs = grad_model(batch, training=False)
                    tape.watch(conv_outputs)
                    pred_index = tf.argmax(probs[0])
                    class_score = probs[:, pred_index]

                grads = tape.gradient(class_score, conv_outputs)
                if grads is None:  # pragma: no cover - seharusnya terhubung
                    weights = tf.zeros(
                        [tf.shape(conv_outputs)[-1]], dtype=conv_outputs.dtype
                    )
                else:
                    weights = tf.reduce_mean(grads, axis=(0, 1, 2))

                cam = tf.reduce_sum(conv_outputs[0] * weights, axis=-1)
                cam = tf.nn.relu(cam)
                cam = cam / (tf.reduce_max(cam) + 1e-8)
                return probs[0], pred_index, cam

            self._grad_fn = _grad_step

        @tf.function(reduce_retracing=True)
        def _forward(batch: tf.Tensor) -> tf.Tensor:
            return self.model(batch, training=False)[0]

        self._forward_fn = _forward

    # ------------------------------------------------------------- properties
    @property
    def gradcam_available(self) -> bool:
        return self._grad_fn is not None and self.conv_layer_name is not None

    # ------------------------------------------------------------ preprocessing
    def prepare_input(self, image: Any) -> tf.Tensor:
        """Ubah gambar PIL/array RGB menjadi tensor siap inferensi.

        Mengikuti pipeline training: resize antialias ke ``input_size``,
        clip/round ke rentang 0-255, lalu ``preprocess_input`` arsitektur.
        """
        if isinstance(image, Image.Image):
            array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        else:
            array = np.asarray(image)
            if array.ndim == 2:
                array = np.stack([array] * 3, axis=-1)
            array = array.astype(np.uint8, copy=False)

        tensor = tf.convert_to_tensor(array)
        size = (self.input_size, self.input_size)
        tensor = tf.image.resize(tensor, size, antialias=True)
        tensor = tf.clip_by_value(tf.round(tensor), 0.0, 255.0)
        tensor = tf.expand_dims(tensor, axis=0)
        return tf.cast(self.preprocess(tensor), tf.float32)

    # ---------------------------------------------------------------- inference
    def predict(
        self,
        image: Any,
        top_k: int = 3,
        with_gradcam: bool = True,
    ) -> dict[str, Any]:
        """Jalankan prediksi dan (bila memungkinkan) hitung Grad-CAM.

        Mengembalikan ``top_k`` (label + probability), indeks prediksi,
        ``cam`` (array 2D 0-1) bila tersedia, serta nama layer konvolusi.
        """
        pil_image = _to_pil_rgb(image)
        batch = self.prepare_input(pil_image)

        probabilities: Optional[np.ndarray] = None
        pred_index: Optional[int] = None
        cam: Optional[np.ndarray] = None

        if with_gradcam and self._grad_fn is not None:
            try:
                probs_tensor, pred_tensor, cam_tensor = self._grad_fn(batch)
                probabilities = np.asarray(probs_tensor.numpy(), dtype=np.float64)
                pred_index = int(pred_tensor.numpy())
                cam = np.asarray(cam_tensor.numpy(), dtype=np.float32)
            except Exception:  # pragma: no cover - fallback aman
                logger.exception("Grad-CAM gagal dihitung, memakai inferensi biasa.")
                cam = None

        if probabilities is None:
            if self._forward_fn is None:  # pragma: no cover
                raise RuntimeError("Model tidak memiliki fungsi inferensi.")
            probabilities = np.asarray(
                self._forward_fn(batch).numpy(), dtype=np.float64
            )

        probabilities = np.clip(probabilities, 0.0, None)
        total = float(np.sum(probabilities))
        if total > 0:
            probabilities = probabilities / total
        if pred_index is None or not (0 <= pred_index < len(self.class_names)):
            pred_index = int(np.argmax(probabilities))

        k = max(1, min(int(top_k), len(self.class_names)))
        order = np.argsort(-probabilities)[:k]
        top = [
            {
                "label": self.class_names[int(i)],
                "probability": float(probabilities[int(i)]),
                "confidence": round(float(probabilities[int(i)]) * 100.0, 2),
            }
            for i in order
        ]

        return {
            "prediction": top[0]["label"],
            "pred_index": pred_index,
            "top_k": top,
            "cam": cam,
            "layer": self.conv_layer_name,
            "gradcam_available": cam is not None,
            "probability": float(probabilities[pred_index]),
        }

    # ------------------------------------------------------------------ Grad-CAM
    def render_gradcam(
        self,
        image: Any,
        cam: np.ndarray,
        overlay_alpha: float = 0.45,
    ) -> dict[str, str]:
        """Buat data URL base64 untuk gambar asli, heatmap, dan overlay Grad-CAM."""
        original = _to_pil_rgb(image)
        cam = np.asarray(cam, dtype=np.float32)
        cam = np.clip(cam, 0.0, None)
        max_value = float(np.max(cam))
        if max_value > 0:
            cam = cam / max_value
        else:  # pragma: no cover - heatmap datar
            cam = np.zeros_like(cam)

        # Heatmap berdiri sendiri (JET colormap)
        cam_small = np.uint8(np.round(cam * 255.0))
        heat_small = cv2.applyColorMap(cam_small, cv2.COLORMAP_JET)
        heat_small = cv2.cvtColor(heat_small, cv2.COLOR_BGR2RGB)
        heat_display = Image.fromarray(
            cv2.resize(heat_small, (448, 448), interpolation=cv2.INTER_CUBIC)
        )

        # Overlay di resolusi gambar asli
        rgb = np.asarray(original, dtype=np.uint8)
        height, width = rgb.shape[:2]
        cam_large = cv2.resize(cam, (width, height), interpolation=cv2.INTER_CUBIC)
        heat_large = cv2.applyColorMap(
            np.uint8(np.round(np.clip(cam_large, 0.0, 1.0) * 255.0)),
            cv2.COLORMAP_JET,
        )
        heat_large = cv2.cvtColor(heat_large, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(
            rgb, 1.0 - overlay_alpha, heat_large, overlay_alpha, 0.0
        )
        overlay_image = Image.fromarray(overlay.astype(np.uint8), mode="RGB")

        return {
            "original": _image_to_data_url(original, fmt="JPEG", quality=86, max_side=1024),
            "heatmap": _image_to_data_url(heat_display, fmt="PNG"),
            "overlay": _image_to_data_url(overlay_image, fmt="JPEG", quality=86, max_side=1024),
        }
