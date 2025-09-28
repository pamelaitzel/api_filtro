from __future__ import annotations
from io import BytesIO
from typing import Any, Dict, List, Tuple
import numpy as np
from PIL import Image
from flask import send_file

MAX_PIXELS = 12_000_000
SUPPORTED_FORMATS = {"PNG", "JPEG", "JPG", "WEBP", "BMP"}

def load_image_to_array(file_storage) -> Tuple[np.ndarray, str]:
    try:
        im = Image.open(file_storage.stream)
        fmt = (im.format or "PNG").upper()
        if fmt == "JPG":
            fmt = "JPEG"
        if fmt not in SUPPORTED_FORMATS:
            fmt = "PNG"
        im = im.convert("RGB")
        w, h = im.size
        if w * h > MAX_PIXELS:
            raise ValueError(f"La imagen es muy grande ({w*h} píxeles), límite {MAX_PIXELS}.")
        arr = np.array(im, dtype=np.uint8)
        return arr, fmt
    except Exception as e:
        raise ValueError(f"No se pudo leer la imagen: {e}")

def array_to_image_response(arr: np.ndarray, fmt: str = "PNG"):
    img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return send_file(buf, mimetype="image/png")

# -------- Filtros por píxel --------
def filtro_gris(arr: np.ndarray) -> np.ndarray:
    gray = arr.mean(axis=2, keepdims=True)
    out = np.repeat(gray, 3, axis=2)
    return out.astype(np.uint8)

def filtro_invertir(arr: np.ndarray) -> np.ndarray:
    return (255 - arr).astype(np.uint8)

def filtro_sepia(arr: np.ndarray) -> np.ndarray:
    tr = np.array([[0.393, 0.769, 0.189],
                   [0.349, 0.686, 0.168],
                   [0.272, 0.534, 0.131]])
    out = arr @ tr.T
    return np.clip(out, 0, 255).astype(np.uint8)

def filtro_brillo(arr: np.ndarray, factor: int = 40) -> np.ndarray:
    out = arr.astype(np.int16) + int(factor)
    return np.clip(out, 0, 255).astype(np.uint8)

def filtro_umbral(arr: np.ndarray, t: int = 128) -> np.ndarray:
    gray = arr.mean(axis=2, keepdims=True)
    mask = (gray >= float(t)).astype(np.uint8) * 255
    out = np.repeat(mask, 3, axis=2)
    return out

# -------- Convoluciones 3x3 --------
def _convolve3(arr: np.ndarray, kernel: np.ndarray, divisor: float | None = None, bias: float = 0.0) -> np.ndarray:
    import numpy as _np
    if kernel.shape != (3, 3):
        raise ValueError("Este helper sólo acepta kernels 3x3")
    k = kernel.astype(_np.float32)
    div = float(divisor) if divisor is not None else float(k.sum() or 1.0)
    pad = 1
    arr_f = arr.astype(_np.float32)
    padded = _np.pad(arr_f, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    H, W, _ = arr.shape
    out = _np.empty_like(arr_f)
    for y in range(H):
        ys = slice(y, y + 3)
        for x in range(W):
            xs = slice(x, x + 3)
            region = padded[ys, xs, :]
            val = (region * k[:, :, None]).sum(axis=(0, 1)) / div + bias
            out[y, x, :] = val
    return _np.clip(out, 0, 255).astype(_np.uint8)

def filtro_blur(arr: np.ndarray) -> np.ndarray:
    import numpy as _np
    kernel = _np.ones((3, 3), dtype=_np.float32)
    return _convolve3(arr, kernel, divisor=9.0, bias=0.0)

def filtro_sharpen(arr: np.ndarray) -> np.ndarray:
    import numpy as _np
    kernel = _np.array([[0, -1, 0],
                        [-1, 5, -1],
                        [0, -1, 0]], dtype=_np.float32)
    return _convolve3(arr, kernel)

def filtro_emboss(arr: np.ndarray) -> np.ndarray:
    import numpy as _np
    kernel = _np.array([[-2, -1, 0],
                        [-1,  1, 1],
                        [ 0,  1, 2]], dtype=_np.float32)
    return _convolve3(arr, kernel, bias=128.0)

def filtro_sobel(arr: np.ndarray) -> np.ndarray:
    import numpy as _np
    gray = filtro_gris(arr).astype(_np.float32)
    gx = _np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=_np.float32)
    gy = _np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]], dtype=_np.float32)
    imgx = _convolve3(gray, gx)
    imgy = _convolve3(gray, gy)
    mx = imgx.astype(_np.float32)
    my = imgy.astype(_np.float32)
    mag = _np.sqrt(mx ** 2 + my ** 2)
    mag = _np.clip(mag, 0, 255).astype(_np.uint8)
    return mag

# -------- Registro --------
FILTERS_SPECS: Dict[str, Dict[str, Any]] = {
    "grayscale": {"fn": filtro_gris, "params": {}},
    "invert": {"fn": filtro_invertir, "params": {}},
    "sepia": {"fn": filtro_sepia, "params": {}},
    "blur": {"fn": filtro_blur, "params": {}},
    "sharpen": {"fn": filtro_sharpen, "params": {}},
    "emboss": {"fn": filtro_emboss, "params": {}},
    "brightness": {"fn": filtro_brillo, "params": {"factor": (int, -255, 255)}},
    "threshold": {"fn": filtro_umbral, "params": {"t": (int, 0, 255)}},
    "sobel": {"fn": filtro_sobel, "params": {}},
}

NAME_ALIASES = {
    "gris": "grayscale",
    "blanco_y_negro": "grayscale",
    "bn": "grayscale",
    "invertir": "invert",
    "sepia": "sepia",
    "blur": "blur",
    "desenfoque": "blur",
    "sharpen": "sharpen",
    "enfocar": "sharpen",
    "emboss": "emboss",
    "relieve": "emboss",
    "brillo": "brightness",
    "umbral": "threshold",
    "sobel": "sobel",
}

def normalize_name(name: str) -> str:
    key = name.strip().lower()
    return NAME_ALIASES.get(key, key)

def apply_pipeline(arr: np.ndarray, pipeline: List[Dict[str, Any]]) -> np.ndarray:
    out = arr
    for step in pipeline:
        if not isinstance(step, dict) or "name" not in step:
            raise ValueError("Cada paso debe tener 'name'.")
        name = normalize_name(str(step["name"]))
        if name not in FILTERS_SPECS:
            raise ValueError(f"Filtro desconocido: {name}")
        spec = FILTERS_SPECS[name]
        fn = spec["fn"]
        params_spec = spec.get("params", {})
        raw_params = step.get("params", {}) or {}
        kwargs: Dict[str, Any] = {}
        for pname, rule in params_spec.items():
            ptype, lo, hi = rule
            if pname in raw_params:
                val = raw_params[pname]
                try:
                    val = ptype(val)
                except Exception:
                    raise ValueError(f"Parámetro '{pname}' debe ser {ptype.__name__}")
                if val < lo or val > hi:
                    raise ValueError(f"Parámetro '{pname}' fuera de rango [{lo}, {hi}]")
                kwargs[pname] = val
        out = fn(out, **kwargs) if kwargs else fn(out)
    return out
