import sys
import uuid
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_MODEL = BASE_DIR / "models" / "pose_lstm.pt"
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

sys.path.insert(0, str(SRC_DIR))

from video_inference import process_video  # noqa: E402


app = Flask(__name__)
app.secret_key = "fall-detection-demo"
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024


def allowed_video(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def parse_float(value, default, minimum, maximum):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def parse_int(value, default, minimum, maximum):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", default_model=DEFAULT_MODEL, model_exists=DEFAULT_MODEL.exists())


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("video")
    if not file or file.filename == "":
        flash("Hãy chọn một tệp video.")
        return redirect(url_for("index"))

    if not allowed_video(file.filename):
        flash("Chỉ hỗ trợ video MP4, AVI, MOV, MKV hoặc WEBM.")
        return redirect(url_for("index"))

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    upload_id = uuid.uuid4().hex
    safe_name = secure_filename(file.filename)
    input_path = UPLOAD_DIR / f"{upload_id}_{safe_name}"
    output_name = f"{upload_id}_result.mp4"
    output_path = OUTPUT_DIR / output_name
    file.save(input_path)

    threshold = parse_float(request.form.get("threshold"), 0.5, 0.0, 1.0)
    smoothing_window = parse_int(request.form.get("smoothing_window"), 12, 1, 60)
    min_consecutive = parse_int(request.form.get("min_consecutive"), 8, 1, 60)
    model_path = request.form.get("pose_model") or str(DEFAULT_MODEL)

    try:
        result = process_video(
            input_path,
            output_path,
            pose_model_path=model_path,
            threshold=threshold,
            smoothing_window=smoothing_window,
            min_consecutive=min_consecutive,
        )
    except Exception as exc:
        flash(str(exc))
        return redirect(url_for("index"))

    return render_template(
        "result.html",
        result=result,
        output_name=output_name,
        video_url=url_for("output_file", filename=output_name),
        model_path=model_path,
    )


@app.route("/outputs/<path:filename>")
def output_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
