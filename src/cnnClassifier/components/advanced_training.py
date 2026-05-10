from __future__ import annotations

import json
import os
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight


@dataclass
class AdvancedTrainingConfig:
    data_dir: str = "artifacts/data_ingestion/kidney-ct-scan-image"
    output_dir: str = "artifacts/advanced_training"
    export_model_path: str = "model/model.h5"
    image_size: Tuple[int, int] = (224, 224)
    batch_size: int = 16
    epochs: int = 20
    fine_tune_epochs: int = 10
    learning_rate: float = 1e-3
    fine_tune_learning_rate: float = 1e-5
    backbone: str = "EfficientNetB0"
    validation_split: float = 0.20
    seed: int = 42
    use_class_weights: bool = True
    label_smoothing: float = 0.05
    dropout: float = 0.35
    patience: int = 6


class AdvancedTrainer:
    """Advanced transfer-learning trainer.

    Adds: reproducible tf.data pipelines, stronger augmentation, class weighting,
    two-phase fine-tuning, richer metrics, checkpointing, confusion matrix,
    classification report, and model metadata for inference.
    """

    def __init__(self, config: AdvancedTrainingConfig):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        Path(config.export_model_path).parent.mkdir(parents=True, exist_ok=True)
        self._set_seed(config.seed)

    def run(self) -> Dict[str, object]:
        train_ds, val_ds, class_names = self._load_datasets()
        train_ds = self._configure_dataset(train_ds, training=True)
        val_ds = self._configure_dataset(val_ds, training=False)
        class_weight = self._class_weights(class_names) if self.config.use_class_weights else None

        model = self._build_model(num_classes=len(class_names))
        callbacks = self._callbacks()

        history_1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.epochs,
            class_weight=class_weight,
            callbacks=callbacks,
        )

        self._unfreeze_for_fine_tuning(model)
        history_2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.epochs + self.config.fine_tune_epochs,
            initial_epoch=len(history_1.history.get("loss", [])),
            class_weight=class_weight,
            callbacks=callbacks,
        )

        best_model_path = self.output_dir / "best_model.h5"
        if best_model_path.exists():
            model = tf.keras.models.load_model(best_model_path)

        metrics = self.evaluate(model, val_ds, class_names)
        model.save(self.config.export_model_path)
        shutil.copy2(self.config.export_model_path, self.output_dir / "final_model.h5")
        metadata = self._write_metadata(class_names, metrics)
        self._plot_history(history_1.history, history_2.history)

        return {"metrics": metrics, "metadata": metadata, "model_path": self.config.export_model_path}

    def _load_datasets(self):
        data_dir = Path(self.config.data_dir)
        if not data_dir.exists():
            raise FileNotFoundError(f"Training data not found: {data_dir}")

        common = dict(
            directory=str(data_dir),
            labels="inferred",
            label_mode="categorical",
            image_size=self.config.image_size,
            batch_size=self.config.batch_size,
            seed=self.config.seed,
            validation_split=self.config.validation_split,
        )
        train_ds = tf.keras.utils.image_dataset_from_directory(subset="training", shuffle=True, **common)
        val_ds = tf.keras.utils.image_dataset_from_directory(subset="validation", shuffle=False, **common)
        return train_ds, val_ds, list(train_ds.class_names)

    def _configure_dataset(self, ds, training: bool):
        autotune = tf.data.AUTOTUNE
        if training:
            ds = ds.shuffle(1024, seed=self.config.seed, reshuffle_each_iteration=True)
        return ds.cache().prefetch(autotune)

    def _build_model(self, num_classes: int) -> tf.keras.Model:
        inputs = tf.keras.Input(shape=(*self.config.image_size, 3))
        x = tf.keras.layers.RandomFlip("horizontal")(inputs)
        x = tf.keras.layers.RandomRotation(0.06)(x)
        x = tf.keras.layers.RandomZoom(0.12)(x)
        x = tf.keras.layers.RandomContrast(0.12)(x)

        backbone_name = self.config.backbone.lower()
        if backbone_name == "mobilenetv2":
            preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
            base = tf.keras.applications.MobileNetV2(
                include_top=False, weights="imagenet", input_shape=(*self.config.image_size, 3)
            )
        else:
            preprocess = tf.keras.applications.efficientnet.preprocess_input
            base = tf.keras.applications.EfficientNetB0(
                include_top=False, weights="imagenet", input_shape=(*self.config.image_size, 3)
            )

        base.trainable = False
        x = preprocess(x)
        x = base(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(self.config.dropout)(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
        model = tf.keras.Model(inputs, outputs, name="kidney_ct_advanced_classifier")
        self.base_model = base
        self._compile(model, self.config.learning_rate)
        return model

    def _compile(self, model: tf.keras.Model, learning_rate: float) -> None:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=self.config.label_smoothing),
            metrics=[
                "accuracy",
                tf.keras.metrics.AUC(name="auc"),
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
            ],
        )

    def _unfreeze_for_fine_tuning(self, model: tf.keras.Model) -> None:
        self.base_model.trainable = True
        # Keep early generic layers frozen; fine-tune only the more task-specific top.
        freeze_until = int(len(self.base_model.layers) * 0.70)
        for layer in self.base_model.layers[:freeze_until]:
            layer.trainable = False
        self._compile(model, self.config.fine_tune_learning_rate)

    def _callbacks(self):
        return [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(self.output_dir / "best_model.h5"),
                monitor="val_auc",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_auc",
                mode="max",
                patience=self.config.patience,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.3, patience=max(2, self.config.patience // 2), min_lr=1e-7, verbose=1
            ),
            tf.keras.callbacks.CSVLogger(str(self.output_dir / "training_log.csv")),
            tf.keras.callbacks.TensorBoard(log_dir=str(self.output_dir / "tensorboard")),
        ]

    def _class_weights(self, class_names: List[str]) -> Dict[int, float]:
        labels = []
        for idx, name in enumerate(class_names):
            labels.extend([idx] * len(list((Path(self.config.data_dir) / name).glob("*"))))
        weights = compute_class_weight(class_weight="balanced", classes=np.arange(len(class_names)), y=np.array(labels))
        return {i: float(w) for i, w in enumerate(weights)}

    def evaluate(self, model: tf.keras.Model, val_ds, class_names: List[str]) -> Dict[str, object]:
        y_true: List[int] = []
        y_prob: List[np.ndarray] = []
        for images, labels in val_ds:
            probs = model.predict(images, verbose=0)
            y_prob.extend(probs)
            y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_prob_arr = np.asarray(y_prob)
        y_pred = np.argmax(y_prob_arr, axis=1)
        y_true_arr = np.asarray(y_true)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true_arr, y_pred, average="weighted", zero_division=0
        )
        auc = None
        try:
            if len(class_names) == 2:
                auc = float(roc_auc_score(y_true_arr, y_prob_arr[:, 1]))
            else:
                auc = float(roc_auc_score(y_true_arr, y_prob_arr, multi_class="ovr"))
        except Exception:
            auc = None

        cm = confusion_matrix(y_true_arr, y_pred).tolist()
        report = classification_report(y_true_arr, y_pred, target_names=class_names, output_dict=True, zero_division=0)
        metrics = {
            "accuracy": float(np.mean(y_true_arr == y_pred)),
            "precision_weighted": float(precision),
            "recall_weighted": float(recall),
            "f1_weighted": float(f1),
            "auc": auc,
            "confusion_matrix": cm,
            "classification_report": report,
        }
        (self.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        self._plot_confusion_matrix(cm, class_names)
        return metrics

    def _write_metadata(self, class_names: List[str], metrics: Dict[str, object]) -> Dict[str, object]:
        preprocessing = "mobilenet_v2" if self.config.backbone.lower() == "mobilenetv2" else "efficientnet"
        metadata = {
            "class_names": class_names,
            "image_size": list(self.config.image_size),
            "backbone": self.config.backbone,
            "preprocessing": preprocessing,
            "decision_threshold": 0.5,
            "temperature": 1.0,
            "validation_metrics": metrics,
            "training_config": asdict(self.config),
        }
        meta_path = Path(self.config.export_model_path).with_name("model_metadata.json")
        meta_path.write_text(json.dumps(metadata, indent=2))
        (self.output_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
        return metadata

    def _plot_confusion_matrix(self, cm: List[List[int]], class_names: List[str]) -> None:
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm)
        ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
        ax.set_yticks(range(len(class_names)), class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i, row in enumerate(cm):
            for j, value in enumerate(row):
                ax.text(j, i, str(value), ha="center", va="center")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(self.output_dir / "confusion_matrix.png", dpi=160)
        plt.close(fig)

    def _plot_history(self, history_1: Dict[str, List[float]], history_2: Dict[str, List[float]]) -> None:
        merged = {k: history_1.get(k, []) + history_2.get(k, []) for k in set(history_1) | set(history_2)}
        (self.output_dir / "history.json").write_text(json.dumps(merged, indent=2))
        for key in ["loss", "accuracy", "auc", "precision", "recall"]:
            if key not in merged:
                continue
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(merged[key], label=key)
            val_key = f"val_{key}"
            if val_key in merged:
                ax.plot(merged[val_key], label=val_key)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(key)
            ax.legend()
            fig.tight_layout()
            fig.savefig(self.output_dir / f"{key}.png", dpi=160)
            plt.close(fig)

    @staticmethod
    def _set_seed(seed: int) -> None:
        os.environ["PYTHONHASHSEED"] = str(seed)
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
