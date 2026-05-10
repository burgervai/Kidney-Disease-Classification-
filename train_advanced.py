from __future__ import annotations

import argparse
from pathlib import Path

from cnnClassifier.components.advanced_training import AdvancedTrainer, AdvancedTrainingConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the advanced Kidney CT classifier.")
    parser.add_argument("--data-dir", default="artifacts/data_ingestion/kidney-ct-scan-image")
    parser.add_argument("--output-dir", default="artifacts/advanced_training")
    parser.add_argument("--export-model-path", default="model/model.h5")
    parser.add_argument("--backbone", default="EfficientNetB0", choices=["EfficientNetB0", "MobileNetV2"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, nargs=2, default=[224, 224])
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--no-class-weights", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = AdvancedTrainingConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        export_model_path=args.export_model_path,
        backbone=args.backbone,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        image_size=tuple(args.image_size),
        learning_rate=args.learning_rate,
        fine_tune_learning_rate=args.fine_tune_learning_rate,
        use_class_weights=not args.no_class_weights,
    )
    result = AdvancedTrainer(config).run()
    print("Advanced training finished")
    print(f"Model exported to: {result['model_path']}")
    print(f"Artifacts saved in: {Path(config.output_dir).resolve()}")
    print(result["metrics"])


if __name__ == "__main__":
    main()
