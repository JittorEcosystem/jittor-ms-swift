import ast
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torchvision.transforms as T
from swift.dataset import load_dataset

src, config, output = map(Path, sys.argv[1:])
source = ast.parse(src.read_text())
functions = [node for node in source.body if isinstance(node, ast.FunctionDef) and
             node.name in ("dynamic_preprocess", "find_closest_aspect_ratio")]
scope = {}
exec(compile(ast.Module(body=functions, type_ignores=[]), str(src), "exec"), scope)
settings = json.loads(config.read_text())
size = settings["vision_config"]["image_size"]
mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)
convert = T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img)
resize = T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC)
reference = T.Compose([convert, resize, T.ToTensor(), T.Normalize(mean, std)])
channels = lambda x: np.asarray(x, dtype=np.float32).reshape(3, 1, 1)

_, data = load_dataset(["AI-ModelScope/captcha-images#1000"], split_dataset_ratio=1.0, shuffle=False, seed=42)
tiles = []
for row in islice(data, 4):
    image = row["images"][0]
    raw = Image.open(BytesIO(image["bytes"])) if image["bytes"] else Image.open(image["path"])
    tiles.extend(scope["dynamic_preprocess"](raw, settings["min_dynamic_patch"],
                                             settings["max_dynamic_patch"], size, settings["use_thumbnail"]))
baseline = np.stack([reference(tile).numpy() for tile in tiles])
candidate = np.stack([(np.asarray(resize(convert(tile)), dtype=np.float32).transpose(2, 0, 1) /
                       np.float32(255) - channels(mean)) / channels(std) for tile in tiles])
error = float(np.max(np.abs(baseline - candidate)))
assert error <= 1e-6, error
output.write_text(json.dumps({"official_images": 4, "tiles": len(tiles), "shape": list(candidate.shape),
                              "maximum_absolute_error": error, "equal": bool(np.array_equal(baseline, candidate))}) + "\n")
