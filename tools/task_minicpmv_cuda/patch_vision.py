from pathlib import Path
import sys

helper = '''
from functools import lru_cache as _resize_cache


@_resize_cache(maxsize=128)
def _bicubic_uint8_weights(input_size, output_size):
    import numpy as np

    scale = input_size / output_size
    dilation = max(scale, 1.0)
    radius = 2 * dilation
    coefficients = np.zeros((output_size, 2 * int(np.ceil(radius)) + 1))
    indices = np.zeros(coefficients.shape, dtype=np.int32)
    for output in range(output_size):
        center = (output + 0.5) * scale
        start = max(0, int(center - radius + 0.5))
        stop = min(input_size, int(center + radius + 0.5))
        samples = np.arange(start, stop, dtype=np.int32)
        distance = np.abs((samples - center + 0.5) / dilation)
        weights = np.where(
            distance < 1,
            ((1.5 * distance - 2.5) * distance) * distance + 1,
            np.where(distance < 2, ((-0.5 * distance + 2.5) * distance - 4) * distance + 2, 0),
        )
        count = len(samples)
        indices[output, :count] = samples
        coefficients[output, :count] = weights / sum(weights)
    peak = float(coefficients.max())
    precision = next((p for p in range(22) if int(0.5 + peak * (1 << (p + 1))) >= 32768), 22)
    scaled = coefficients * (1 << precision)
    fixed = np.trunc(scaled + np.where(scaled < 0, -0.5, 0.5)).astype(np.int32)
    return indices, fixed, precision


def _bicubic_uint8_horizontal(image, output_width):
    if image.shape[-1] == output_width:
        return image
    indices, weights, precision = _bicubic_uint8_weights(int(image.shape[-1]), output_width)
    batch, channels, rows, _ = image.shape
    taps = indices.shape[-1]
    pixels = image.reindex(
        [batch, channels, rows, output_width, taps],
        ["i0", "i1", "i2", "@e0(i3,i4)"],
        extras=[_jt.array(indices)],
    ).int32()
    kernel = _jt.array(weights).reshape((1, 1, 1, output_width, taps))
    sums = (pixels * kernel).sum(dim=-1) + (1 << (precision - 1))
    return (sums // (1 << precision)).clamp(0, 255).uint8()


def _bicubic_uint8_antialias(image, height, width):
    image = _bicubic_uint8_horizontal(image, width).transpose(-2, -1)
    return _bicubic_uint8_horizontal(image, height).transpose(-2, -1)

'''
for name in ("event-queue-core/jittor/compat/shim/resources/stubs/torchvision/__init__.py",
             "mixed-jittor-shim/torchvision/__init__.py"):
    path = Path(sys.argv[1]) / name
    source = path.read_text()
    if "def _bicubic_uint8_antialias(" in source:
        continue
    anchor = "def _resize(img, size,"
    assert source.count(anchor) == 1
    source = source.replace(anchor, helper + "\n" + anchor)
    branch = '    was_uint8 = "uint8" in _jittor_dtype_name(x.dtype)\n'
    assert source.count(branch) == 1
    source = source.replace(branch, branch + '''    if was_uint8 and antialias and mode == "bicubic":
        y = _bicubic_uint8_antialias(x, nh, nw)
        return y.reshape(original_shape[:-2] + (nh, nw))
''')
    compile(source, str(path), "exec")
    temporary = path.with_name(".minicpm-vision.tmp")
    temporary.write_text(source)
    temporary.replace(path)
