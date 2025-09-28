from __future__ import annotations
import json
from typing import Any, Dict, List
from flask import Flask, jsonify, render_template, request
from filters import (
    load_image_to_array,
    array_to_image_response,
    apply_pipeline,
    FILTERS_SPECS,
    NAME_ALIASES,
)

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25MB

@app.get("/")
def index():
    return render_template("index.html")

@app.get("/ping")
def ping():
    return jsonify({"ok": True, "message": "pong"})

@app.get("/filters")
def filters_info():
    def spec_of(name: str, spec: Dict[str, Any]):
        params = {}
        for k, v in spec.get("params", {}).items():
            _type, lo, hi = v
            params[k] = {"type": _type.__name__, "min": lo, "max": hi}
        return {"name": name, "params": params}
    data = [spec_of(n, s) for n, s in FILTERS_SPECS.items()]
    return jsonify({"filters": data, "aliases": NAME_ALIASES})

@app.post("/apply")
def apply_filters():
    if "image" not in request.files:
        return jsonify({"error": "Falta archivo 'image'"}), 400
    file = request.files["image"]

    pipeline_raw = request.form.get("pipeline")
    if not pipeline_raw:
        return jsonify({"error": "Falta 'pipeline' (JSON)"}), 400

    try:
        pipeline = json.loads(pipeline_raw)
        if not isinstance(pipeline, list):
            raise ValueError
    except Exception:
        return jsonify({"error": "'pipeline' debe ser un JSON array válido"}), 400

    try:
        arr, fmt = load_image_to_array(file)
        out = apply_pipeline(arr, pipeline)
        return array_to_image_response(out, fmt)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.get("/favicon.ico")
def favicon():
    return ("", 204)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
