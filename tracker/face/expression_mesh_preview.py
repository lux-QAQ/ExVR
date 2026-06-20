from __future__ import annotations

from pathlib import Path
from threading import get_ident
from threading import RLock

import cv2
import numpy as np

import utils.globals as g
from tracker.maxine.maxine_adapter import import_exvr_maxine, resolve_maxine_paths


_renderer_lock = RLock()
_renderer = None
_renderer_key: tuple[str, int, int, int] | None = None
_renderer_error: str | None = None


def _maxine_config() -> dict:
    return g.config.get("Model", {}).get("Maxine", {})


def _renderer_model_path() -> Path | None:
    maxine_cfg = _maxine_config()
    model_name = maxine_cfg.get("expression_render_model") or "face_model3.nvf"
    model_path = Path(model_name)
    if model_path.is_absolute():
        return model_path

    model_dir = resolve_maxine_paths(g.config).get("model_dir")
    if model_dir is None:
        return None
    return model_dir / model_path


def _preview_render_size(width: int, height: int) -> int:
    maxine_cfg = _maxine_config()
    configured = int(maxine_cfg.get("expression_preview_size", 720))
    return max(128, min(width, height, configured))


def close_expression_renderer() -> None:
    global _renderer, _renderer_key
    with _renderer_lock:
        if _renderer is not None:
            try:
                _renderer.close()
            except Exception:
                pass
        _renderer = None
        _renderer_key = None


def _get_renderer(size: int):
    global _renderer, _renderer_key, _renderer_error
    model_path = _renderer_model_path()
    if model_path is None or not model_path.exists():
        message = f"Expression preview mesh model was not found: {model_path}"
        if _renderer_error != message:
            print(message)
            _renderer_error = message
        return None

    key = (str(model_path), size, size, get_ident())
    with _renderer_lock:
        if _renderer is not None and _renderer_key == key and not _renderer.closed:
            return _renderer

        close_expression_renderer()
        try:
            exvr_maxine = import_exvr_maxine(g.config)
            _renderer = exvr_maxine.ExpressionRenderer(str(model_path), size, size)
            _renderer_key = key
            _renderer_error = None
            return _renderer
        except Exception as exc:
            message = f"Expression mesh preview disabled: {exc}"
            if _renderer_error != message:
                print(message)
                _renderer_error = message
            _renderer = None
            _renderer_key = None
            return None


def _current_face_payload():
    with g.data_lock:
        face_result = g.maxine_face_result
        if face_result is None or not getattr(face_result, "detected", False):
            return None
        expressions = list(getattr(face_result, "expressions", []))
        rotation = getattr(face_result, "head_rotation", None)

    if len(expressions) < 53:
        return None

    if rotation is None:
        rotation_xyzw = [0.0, 0.0, 0.0, 1.0]
    else:
        rotation_xyzw = [
            float(getattr(rotation, "x", 0.0)),
            float(getattr(rotation, "y", 0.0)),
            float(getattr(rotation, "z", 0.0)),
            float(getattr(rotation, "w", 1.0)),
        ]
    return expressions[:53], rotation_xyzw


def render_expression_mesh_preview(width: int, height: int) -> np.ndarray | None:
    if not _maxine_config().get("expression_mesh_preview", True):
        return None

    payload = _current_face_payload()
    if payload is None:
        return None

    size = _preview_render_size(width, height)
    renderer = _get_renderer(size)
    if renderer is None:
        return None

    expressions, rotation_xyzw = payload
    try:
        with _renderer_lock:
            rgba = np.asarray(renderer.render_rgba(expressions, rotation_xyzw, None))
    except Exception as exc:
        global _renderer_error
        message = f"Expression mesh preview render failed: {exc}"
        if _renderer_error != message:
            print(message)
            _renderer_error = message
        close_expression_renderer()
        return None

    if rgba.ndim != 3 or rgba.shape[2] != 4:
        return None

    rgb = np.ascontiguousarray(rgba[:, :, :3])
    panel = np.full((height, width, 3), 236, dtype=np.uint8)
    target = min(width, height)
    if target != size:
        rgb = cv2.resize(rgb, (target, target), interpolation=cv2.INTER_LINEAR)

    x0 = (width - target) // 2
    y0 = (height - target) // 2
    panel[y0:y0 + target, x0:x0 + target] = rgb
    return panel
