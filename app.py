from __future__ import annotations

import base64
import binascii
import io
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from flask import Flask, jsonify, render_template, request, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import BadRequest, HTTPException, RequestEntityTooLarge
from werkzeug.utils import secure_filename

from cnnClassifier.pipeline.prediction import PredictionPipeline

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.h5"
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
INSTANCE_DIR = BASE_DIR / "instance"
DB_PATH = INSTANCE_DIR / "predictions.sqlite3"
MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", 10 * 1024 * 1024))
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
APP_VERSION = os.getenv("APP_VERSION", "2.0.0")

CLASS_DESCRIPTIONS = {
    "Normal": "No tumor-like pattern was detected by the model.",
    "Tumor": "Tumor-like pattern was detected by the model.",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_runtime_dirs() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)


def create_app() -> Flask:
    ensure_runtime_dirs()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    predictor = PredictionPipeline(model_path=str(MODEL_PATH))
    init_db()

    @app.get("/")
    def home():
        return render_template("index.html", version=APP_VERSION)

    @app.get("/health")
    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "version": APP_VERSION,
                "model_exists": MODEL_PATH.exists(),
                "model_path": str(MODEL_PATH.relative_to(BASE_DIR)) if MODEL_PATH.exists() else None,
                "model_loaded": predictor.is_loaded,
                "time": utc_now(),
            }
        )

    @app.get("/api/model-info")
    def model_info():
        return jsonify(
            {
                "name": "Kidney CT Tumor Classifier",
                "version": APP_VERSION,
                "classes": predictor.class_names,
                "input_size": list(predictor.image_size),
                "backend": "TensorFlow/Keras",
                "preprocessing": predictor.preprocessing,
                "decision_threshold": predictor.decision_threshold,
                "metadata": predictor.metadata,
                "ml_features": [
                    "metadata-aware preprocessing",
                    "uncertainty score",
                    "Grad-CAM explainability",
                    "advanced transfer-learning trainer",
                    "validation reports and confusion matrix",
                ],
                "threshold_note": "The displayed confidence is the model probability for the predicted class. Use uncertainty.risk_level to detect borderline results.",
                "disclaimer": "Educational demo only. Not a medical diagnosis.",
            }
        )

    @app.post("/predict")
    @app.post("/api/predict")
    def predict_route():
        started = time.perf_counter()
        image_bytes, original_filename, source = extract_image_from_request(request)
        image, width, height = validate_image(image_bytes)
        saved_path = save_upload(image, original_filename)
        prediction = predictor.predict_image(image)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        record_id = insert_prediction(
            filename=saved_path.name,
            original_filename=original_filename,
            source=source,
            predicted_class=prediction["label"],
            confidence=prediction["confidence"],
            probabilities=prediction["probabilities"],
            width=width,
            height=height,
            latency_ms=latency_ms,
        )

        response = build_prediction_response(
            record_id=record_id,
            filename=saved_path.name,
            source=source,
            original_filename=original_filename,
            prediction=prediction,
            width=width,
            height=height,
            latency_ms=latency_ms,
        )
        return jsonify(response)

    @app.post("/api/explain")
    def explain_route():
        image_bytes, original_filename, source = extract_image_from_request(request)
        image, width, height = validate_image(image_bytes)
        explanation = predictor.explain_image(image)
        overlay = make_gradcam_overlay(image, explanation["heatmap"])
        return jsonify(
            {
                "ok": True,
                "filename": original_filename,
                "source": source,
                "width": width,
                "height": height,
                "class_name": explanation["class_name"],
                "probability": explanation["probability"],
                "overlay": overlay,
                "note": "The heatmap highlights regions that most influenced the selected class prediction.",
            }
        )

    @app.post("/api/predict/batch")
    def batch_predict_route():
        if "files" not in request.files:
            raise BadRequest("Upload one or more files using the form field name 'files'.")

        results: List[Dict[str, Any]] = []
        files = request.files.getlist("files")
        if not files:
            raise BadRequest("No files were uploaded.")
        if len(files) > 10:
            raise BadRequest("Batch limit is 10 images per request.")

        for file_storage in files:
            started = time.perf_counter()
            original_filename = secure_filename(file_storage.filename or "upload.png")
            try:
                image_bytes = file_storage.read()
                image, width, height = validate_image(image_bytes)
                saved_path = save_upload(image, original_filename)
                prediction = predictor.predict_image(image)
                latency_ms = round((time.perf_counter() - started) * 1000, 2)
                record_id = insert_prediction(
                    filename=saved_path.name,
                    original_filename=original_filename,
                    source="batch-file",
                    predicted_class=prediction["label"],
                    confidence=prediction["confidence"],
                    probabilities=prediction["probabilities"],
                    width=width,
                    height=height,
                    latency_ms=latency_ms,
                )
                results.append(
                    build_prediction_response(
                        record_id=record_id,
                        filename=saved_path.name,
                        source="batch-file",
                        original_filename=original_filename,
                        prediction=prediction,
                        width=width,
                        height=height,
                        latency_ms=latency_ms,
                    )
                )
            except Exception as exc:  # keep batch useful even if one image fails
                results.append(
                    {
                        "ok": False,
                        "filename": original_filename,
                        "error": str(exc),
                    }
                )
        return jsonify({"ok": True, "count": len(results), "results": results})

    @app.get("/api/history")
    def history_route():
        limit = min(int(request.args.get("limit", 20)), 100)
        rows = fetch_history(limit=limit)
        return jsonify({"ok": True, "count": len(rows), "items": rows})

    @app.delete("/api/history")
    def clear_history_route():
        clear_history()
        return jsonify({"ok": True, "message": "Prediction history cleared."})

    @app.get("/uploads/<path:filename>")
    def uploaded_file(filename: str):
        return send_from_directory(UPLOAD_DIR, filename)

    @app.errorhandler(Exception)
    def handle_error(error: Exception):
        status_code = 500
        message = "Internal server error"
        if isinstance(error, RequestEntityTooLarge):
            status_code = 413
            message = f"File is too large. Max upload size is {MAX_CONTENT_LENGTH // (1024 * 1024)} MB."
        elif isinstance(error, HTTPException):
            status_code = error.code or 500
            message = error.description
        elif isinstance(error, FileNotFoundError):
            status_code = 503
            message = str(error)
        elif isinstance(error, ValueError):
            status_code = 400
            message = str(error)
        return jsonify({"ok": False, "error": message, "status_code": status_code}), status_code

    return app


def allowed_filename(filename: str) -> bool:
    suffix = Path(filename).suffix.lower().replace(".", "")
    return suffix in ALLOWED_EXTENSIONS


def extract_image_from_request(req) -> Tuple[bytes, str, str]:
    if "file" in req.files:
        file_storage = req.files["file"]
        filename = secure_filename(file_storage.filename or "upload.png")
        if not allowed_filename(filename):
            raise BadRequest("Unsupported image extension. Use jpg, jpeg, png, or webp.")
        return file_storage.read(), filename, "multipart-file"

    payload = req.get_json(silent=True) or {}
    image_value = payload.get("image")
    filename = secure_filename(payload.get("filename") or "base64-upload.png")
    if not image_value:
        raise BadRequest("Send an image as multipart field 'file' or JSON field 'image'.")

    if isinstance(image_value, str) and image_value.startswith("data:"):
        image_value = image_value.split(",", 1)[-1]

    try:
        return base64.b64decode(image_value, validate=True), filename, "base64-json"
    except (binascii.Error, ValueError):
        raise BadRequest("Invalid base64 image data.")


def validate_image(image_bytes: bytes) -> Tuple[Image.Image, int, int]:
    if not image_bytes:
        raise BadRequest("Uploaded image is empty.")
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except UnidentifiedImageError:
        raise BadRequest("Uploaded file is not a valid image.")
    width, height = image.size
    if width < 64 or height < 64:
        raise BadRequest("Image is too small. Minimum size is 64x64 pixels.")
    return image, width, height


def save_upload(image: Image.Image, original_filename: str) -> Path:
    suffix = Path(original_filename).suffix.lower() or ".jpg"
    if suffix.replace(".", "") not in ALLOWED_EXTENSIONS:
        suffix = ".jpg"
    filename = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{uuid4().hex[:10]}{suffix}"
    path = UPLOAD_DIR / filename
    image.save(path, quality=92)
    return path


def build_prediction_response(
    *,
    record_id: int,
    filename: str,
    source: str,
    original_filename: str,
    prediction: Dict[str, Any],
    width: int,
    height: int,
    latency_ms: float,
) -> Dict[str, Any]:
    label = prediction["label"]
    return {
        "ok": True,
        "id": record_id,
        "prediction": label,
        "description": CLASS_DESCRIPTIONS.get(label, ""),
        "confidence": prediction["confidence"],
        "probabilities": prediction["probabilities"],
        "uncertainty": prediction.get("uncertainty", {}),
        "latency_ms": latency_ms,
        "input": {
            "filename": original_filename,
            "stored_as": filename,
            "source": source,
            "width": width,
            "height": height,
            "url": f"/uploads/{filename}",
        },
        "model": {
            "classes": prediction["classes"],
            "input_size": list(prediction["input_size"]),
            "preprocessing": prediction.get("preprocessing"),
            "decision_threshold": prediction.get("decision_threshold"),
        },
        "disclaimer": "This is an AI demo, not a clinical diagnosis.",
        "created_at": utc_now(),
    }



def make_gradcam_overlay(image: Image.Image, heatmap_array) -> str:
    """Create a base64 PNG overlay from a Grad-CAM heatmap."""
    base = ImageOps.exif_transpose(image).convert("RGBA")
    heat = Image.fromarray(heatmap_array).resize(base.size, Image.BILINEAR).convert("L")
    red = Image.new("RGBA", base.size, (255, 45, 45, 0))
    red.putalpha(heat.point(lambda px: int(px * 0.55)))
    blended = Image.alpha_composite(base, red)
    buffer = io.BytesIO()
    blended.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("utf-8")

def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                original_filename TEXT,
                source TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities TEXT NOT NULL,
                width INTEGER,
                height INTEGER,
                latency_ms REAL
            )
            """
        )
        conn.commit()


def insert_prediction(**kwargs) -> int:
    with get_db() as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                created_at, filename, original_filename, source, predicted_class,
                confidence, probabilities, width, height, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                utc_now(),
                kwargs["filename"],
                kwargs.get("original_filename"),
                kwargs["source"],
                kwargs["predicted_class"],
                float(kwargs["confidence"]),
                json.dumps(kwargs["probabilities"]),
                kwargs.get("width"),
                kwargs.get("height"),
                kwargs.get("latency_ms"),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def fetch_history(limit: int = 20) -> List[Dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, filename, original_filename, source, predicted_class,
                   confidence, probabilities, width, height, latency_ms
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        item["probabilities"] = json.loads(item["probabilities"])
        item["url"] = f"/uploads/{item['filename']}"
        items.append(item)
    return items


def clear_history() -> None:
    with get_db() as conn:
        conn.execute("DELETE FROM predictions")
        conn.commit()


app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8080))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
