import time
import numpy as np
from utils.json_manager import load_json
import utils.globals as g


class VectorKalmanFilter:
    """Vector Kalman filter used for grouped smoothing channels."""

    def __init__(self, q_process: float, r_measure: float, dim: int):
        self.dim = dim
        self.Q = np.eye(dim) * q_process
        self.R = np.eye(dim) * r_measure
        self.x = None
        self.P = np.eye(dim)

    def predict(self, dt: float = 1.0):
        if self.x is None:
            return
        self.P += self.Q * dt * 60 / g.current_fps

    def update(self, z, is_rotation: bool = False):
        z = np.asarray(z, dtype=np.float64)
        if self.x is None:
            self.x = z.copy()
            return self.x.copy()

        if is_rotation:
            y = np.vectorize(angle_diff)(z, self.x)
        else:
            y = z - self.x

        s = self.P + self.R
        k = self.P @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.P = (np.eye(self.dim) - k) @ self.P
        return self.x.copy()


def angle_diff(current: float, target: float) -> float:
    diff = (current - target) % 360.0
    return diff - 360.0 if diff > 180.0 else diff


def update_target_value(target: dict, smoothed_delta: float, is_rotation: bool):
    if is_rotation:
        target["v"] = (target["v"] + smoothed_delta) % 360.0
    else:
        target["v"] += smoothed_delta


def setup_smoothing():
    smoothing_config = load_json("./settings/smoothing.json")

    g.kalman_filters = {}
    g.indices_map = {}
    g.smoothing_config = smoothing_config

    for action, params in smoothing_config["Parameters"].items():
        indices = params.get("indices", [])
        g.indices_map[action] = indices

        if action == "OtherBlendShapes":
            continue

        if "kalman_params" in params and indices:
            q = params["kalman_params"]["q_process"]
            r = params["kalman_params"]["r_measure"]
            g.kalman_filters[action] = VectorKalmanFilter(q, r, len(indices))

    return smoothing_config


def _update_indices(indices, filt_vec, params, dt):
    target_key = params["key"]
    shifting = params.get("shifting", 0)
    is_rotation = params.get("is_rotation", False)

    with g.data_lock:
        data_array = g.data[target_key]
        for local_i, idx in enumerate(indices):
            target_idx = idx - shifting
            if not (0 <= target_idx < len(data_array)):
                continue

            target = data_array[target_idx]
            raw = filt_vec[local_i]
            delta = angle_diff(raw, target["v"]) if is_rotation else raw - target["v"]
            update_target_value(target, delta * dt, is_rotation)


def _update_other_indices(latest_snapshot, handled_indices, params, dt):
    target_key = params.get("key", "BlendShapes")
    shifting = params.get("shifting", 0)
    is_rotation = params.get("is_rotation", False)

    with g.data_lock:
        data_array = g.data[target_key]
        for idx, raw in enumerate(latest_snapshot):
            if idx in handled_indices:
                continue

            target_idx = idx - shifting
            if not (0 <= target_idx < len(data_array)):
                continue

            target = data_array[target_idx]
            delta = angle_diff(raw, target["v"]) if is_rotation else raw - target["v"]
            update_target_value(target, delta * dt, is_rotation)


def apply_smoothing():
    last_time = time.perf_counter()
    frame_duration = 1.0 / 120.0

    while not g.stop_event.is_set() and g.config["Smoothing"]["enable"]:
        now = time.perf_counter()
        dt_base = now - last_time
        handled_indices: set[int] = set()

        for action, params in g.smoothing_config["Parameters"].items():
            indices = g.indices_map.get(action, [])
            if not indices:
                continue

            handled_indices.update(indices)
            dt = dt_base * params.get("dt_multiplier", 20)
            is_rotation = params.get("is_rotation", False)

            try:
                with g.data_lock:
                    obs_vec = [g.latest_data[idx] for idx in indices]
            except IndexError:
                continue

            if action in g.kalman_filters:
                kf = g.kalman_filters[action]
                kf.predict(dt_base)
                filt_vec = kf.update(obs_vec, is_rotation)
            else:
                filt_vec = obs_vec

            _update_indices(indices, filt_vec, params, dt)

        other_cfg = g.smoothing_config["Parameters"].get("OtherBlendShapes", {})
        if other_cfg:
            with g.data_lock:
                latest_snapshot = list(g.latest_data)
            dt = dt_base * other_cfg.get("dt_multiplier", 20)
            _update_other_indices(latest_snapshot, handled_indices, other_cfg, dt)

        last_time = now
        time.sleep(frame_duration)
