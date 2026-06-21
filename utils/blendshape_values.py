from __future__ import annotations


NON_NEGATIVE_BLENDSHAPE_END = 52


def get_value(value: dict, default_value: dict) -> float:
    if value.get("e", True):
        return float(value.get("v", 0.0)) + float(value.get("s", 0.0))
    return float(default_value.get("v", 0.0)) + float(default_value.get("s", 0.0))


def resolved_blendshape_value(value: dict, default_value: dict, blendshape_index: int) -> float:
    output = get_value(value, default_value) * float(value.get("w", 1.0))
    max_value = abs(float(value.get("max", 1.0)))
    if blendshape_index <= NON_NEGATIVE_BLENDSHAPE_END:
        return max(0.0, min(output, max_value))
    return max(-max_value, min(output, max_value))


def resolved_blendshape_snapshot(data: dict, default_data: dict) -> dict[str, float]:
    values = {}
    for idx, (value, default_value) in enumerate(zip(data.get("BlendShapes", []), default_data.get("BlendShapes", []))):
        key = value.get("k")
        if key is not None:
            values[key] = resolved_blendshape_value(value, default_value, idx)
    return values
