from __future__ import annotations

import json
import math
import os
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow.keras.models import load_model


class PredictionPipeline:
    """Production-friendly predictor with lazy loading, metadata-aware preprocessing,
    calibrated confidence helpers, and Grad-CAM explainability.
    """

    def __init__(
        self,
        filename: Optional[str] = None,
        model_path: str = os.path.join("model", "model.h5"),
        metadata_path: Optional[str] = None,
        image_size: Tuple[int, int] = (224, 224),
        class_names: Optional[List[str]] = None,
    ):
        self.filename = filename
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path) if metadata_path else self.model_path.with_name("model_metadata.json")
        self._metadata = self._load_metadata()
        self.image_size = tuple(self._metadata.get("image_size", image_size))[:2]
        self.class_names = self._metadata.get("class_names", class_names or ["Normal", "Tumor"])
        self.preprocessing = self._metadata.get("preprocessing", "rescale_1_255")
        self.decision_threshold = float(self._metadata.get("decision_threshold", 0.5))
        self.temperature = float(self._metadata.get("temperature", 1.0))
        self._model = None
        self._lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    def _load_metadata(self) -> Dict[str, Any]:
        if self.metadata_path.exists():
            try:
                return json.loads(self.metadata_path.read_text())
            except Exception:
                return {}
        return {}

    def load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    if not self.model_path.exists():
                        raise FileNotFoundError(
                            f"Model file not found at '{self.model_path}'. Train the model or place model.h5 there."
                        )
                    self._model = load_model(self.model_path)
        return self._model

    def preprocess(self, image: Image.Image) -> np.ndarray:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize(self.image_size)
        array = np.asarray(image, dtype=np.float32)

        if self.preprocessing == "efficientnet":
            # EfficientNet Keras preprocessing is built into the model in TF 2.x.
            pass
        elif self.preprocessing == "mobilenet_v2":
            array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
        elif self.preprocessing == "vgg16":
            array = tf.keras.applications.vgg16.preprocess_input(array)
        else:
            array = array / 255.0

        return np.expand_dims(array, axis=0)

    def predict_image(self, image: Image.Image) -> Dict[str, Any]:
        model = self.load()
        batch = self.preprocess(image)
        raw = model.predict(batch, verbose=0)
        probabilities = self._normalize_output(raw)
        index = int(np.argmax(probabilities))
        label = self.class_names[index]
        confidence = float(probabilities[index])
        entropy = self._entropy(probabilities)
        margin = self._margin(probabilities)

        return {
            "label": label,
            "confidence": round(confidence, 6),
            "probabilities": {
                self.class_names[i]: round(float(probabilities[i]), 6)
                for i in range(len(self.class_names))
            },
            "uncertainty": {
                "entropy": round(entropy, 6),
                "margin": round(margin, 6),
                "risk_level": self._risk_level(confidence, margin, entropy),
            },
            "classes": self.class_names,
            "input_size": self.image_size,
            "preprocessing": self.preprocessing,
            "decision_threshold": self.decision_threshold,
            "model_metadata": self.metadata,
        }

    def explain_image(self, image: Image.Image, class_index: Optional[int] = None) -> Dict[str, Any]:
        """Return a Grad-CAM heatmap as a uint8 array and class metadata."""
        model = self.load()
        batch = self.preprocess(image)
        raw = model.predict(batch, verbose=0)
        probabilities = self._normalize_output(raw)
        if class_index is None:
            class_index = int(np.argmax(probabilities))

        conv_layer = self._find_last_conv_layer(model)
        if conv_layer is None:
            raise ValueError("No convolutional layer found for Grad-CAM.")

        grad_model = tf.keras.models.Model(model.inputs, [conv_layer.output, model.output])
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(batch)
            if predictions.shape[-1] == 1:
                target = predictions[:, 0]
            else:
                target = predictions[:, class_index]

        grads = tape.gradient(target, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()
        heatmap = np.uint8(255 * heatmap)
        return {
            "class_index": class_index,
            "class_name": self.class_names[class_index],
            "probability": round(float(probabilities[class_index]), 6),
            "heatmap": heatmap,
        }

    def predict(self):
        """Backward compatible method used by the old Flask route."""
        if not self.filename:
            raise ValueError("filename is required for predict(); use predict_image() for PIL images.")
        image = Image.open(self.filename)
        result = self.predict_image(image)
        return [{"image": result["label"], "confidence": result["confidence"], "probabilities": result["probabilities"]}]

    def _normalize_output(self, raw_prediction) -> np.ndarray:
        values = np.asarray(raw_prediction).reshape(-1).astype(np.float64)
        if self.temperature and self.temperature > 0 and self.temperature != 1.0:
            values = values / self.temperature

        if values.size == 1:
            tumor_probability = float(values[0])
            if tumor_probability < 0 or tumor_probability > 1:
                tumor_probability = 1.0 / (1.0 + np.exp(-tumor_probability))
            values = np.array([1.0 - tumor_probability, tumor_probability], dtype=np.float64)
            if self.decision_threshold != 0.5:
                label_idx = 1 if tumor_probability >= self.decision_threshold else 0
                # Keep probabilities honest, threshold is surfaced separately.
        elif values.size >= len(self.class_names):
            values = values[: len(self.class_names)]
            total = values.sum()
            if total <= 0 or np.any(values < 0):
                exp = np.exp(values - np.max(values))
                values = exp / exp.sum()
            elif not np.isclose(total, 1.0, atol=1e-3):
                values = values / total
        else:
            raise ValueError(f"Unsupported model output shape: {np.asarray(raw_prediction).shape}")
        return values

    @staticmethod
    def _entropy(probabilities: np.ndarray) -> float:
        values = np.clip(probabilities, 1e-12, 1.0)
        entropy = -float(np.sum(values * np.log(values)))
        max_entropy = math.log(len(values)) if len(values) > 1 else 1.0
        return entropy / max_entropy

    @staticmethod
    def _margin(probabilities: np.ndarray) -> float:
        values = np.sort(probabilities)[::-1]
        return float(values[0] - values[1]) if len(values) > 1 else float(values[0])

    @staticmethod
    def _risk_level(confidence: float, margin: float, entropy: float) -> str:
        if confidence < 0.60 or margin < 0.20 or entropy > 0.80:
            return "high_uncertainty"
        if confidence < 0.75 or margin < 0.40 or entropy > 0.55:
            return "medium_uncertainty"
        return "low_uncertainty"

    @staticmethod
    def _find_last_conv_layer(model):
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                return layer
            # Functional backbones can appear as nested models.
            if isinstance(layer, tf.keras.Model):
                nested = PredictionPipeline._find_last_conv_layer(layer)
                if nested is not None:
                    return nested
        return None
