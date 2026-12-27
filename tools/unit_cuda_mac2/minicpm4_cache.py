"""Reconstruct MiniCPM4-0.5B short-context FP32 buffers without native tensors."""
import ctypes
import numpy as np


def build(config, sleef_path, mkl_path):
    rope = config["rope_scaling"]
    if (config["max_position_embeddings"] != 32768
            or rope["original_max_position_embeddings"] != 32768
            or config["hidden_size"] != 64 * config["num_attention_heads"]):
        raise ValueError("Expected MiniCPM4-0.5B short-context configuration")
    factors = np.asarray(rope["short_factor"], dtype=np.float32)
    if factors.shape != (32,) or not (np.isfinite(factors) & (factors > 0)).all():
        raise ValueError("Expected 32 positive frequency factors")

    power = ctypes.CDLL(str(sleef_path)).xpowf
    power.argtypes = [ctypes.c_float, ctypes.c_float]
    power.restype = ctypes.c_float
    theta = config.get("rope_theta", 10000.0)
    inv = np.reciprocal(np.array([power(theta, i / 32) for i in range(32)], dtype=np.float32))
    angles = np.outer(np.arange(32768, dtype=np.float32), np.reciprocal(factors)) * inv
    mkl = ctypes.CDLL(str(mkl_path))
    result = {}
    for name in ("Cos", "Sin"):
        func = getattr(mkl, "vms" + name)
        func.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong]
        func.restype = None
        output = np.empty_like(angles)
        func(output.size, angles.ctypes.data, output.ctypes.data, 2)
        if not np.isfinite(output).all():
            raise ArithmeticError(name)
        result[name.lower() + "_cached"] = np.tile(output, (1, 2))
    return result
