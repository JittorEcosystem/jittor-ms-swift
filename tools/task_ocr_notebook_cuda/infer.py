import inspect
import json
import os
from copy import deepcopy
from pathlib import Path
import sys

notebook, checkpoint, output = map(Path, sys.argv[1:4])
assert (checkpoint / "adapter_model.safetensors").is_file()
assert (checkpoint / "trainer_state.json").is_file()
cells = json.loads(notebook.read_text())["cells"]
code = "\n\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
code = code.replace("os.environ['CUDA_VISIBLE_DEVICES'] = '0'", "")
code = code.replace("    InferEngine, InferRequest, TransformersEngine, RequestConfig, get_template, load_dataset, load_image",
                    "    InferEngine, InferRequest, TransformersEngine, RequestConfig")
code = code.replace("from swift.utils import get_model_parameter_info",
                    "from swift import get_template, load_dataset\nfrom swift.template import load_image\nfrom swift.utils import get_model_parameter_info")
code = code.replace("last_model_checkpoint = 'output/checkpoint-xxx'", "last_model_checkpoint = str(checkpoint)")
code = code.replace("get_template(engine.model_meta.template, engine.processor, default_system=system)",
                    "get_template(engine.processor, default_system=system)")
code = code.replace("from IPython.display import display", "def display(image):\n    pass")
code = code.replace("os.makedirs('images', exist_ok=True)", "output.mkdir(parents=True, exist_ok=True)")
code = code.replace("image.save(f'images/{i}.png')", "image.save(output / f'{i}.png')")
code = code.replace("    for resp in gen_list[0]:", "    chunks = []\n    for resp in gen_list[0]:")
code = code.replace("        print(resp.choices[0].delta.content, end='', flush=True)",
                    "        delta = resp.choices[0].delta.content or ''\n        chunks.append(delta)\n        print(delta, end='', flush=True)")
code = code.replace("    print()\n", "    print()\n    return ''.join(chunks)\n")
code = code.replace("    infer_stream(engine, InferRequest(**data))",
                    "    request, reference = make_request(InferRequest, data)\n    prediction = infer_stream(engine, request)\n    assert prediction.strip()\n    rows.append({'sample': i, 'prediction': prediction, 'reference': reference, 'size': image.size})")

def make_request(request_type, data):
    fields = inspect.signature(request_type).parameters
    values = {key: value for key, value in data.items() if key in fields}
    values["messages"] = deepcopy(values["messages"])
    reference = request_type.remove_response(values["messages"])
    assert isinstance(reference, str) and reference.strip()
    return request_type(**values), reference

def configure_generation(template):
    original_prepare = template.prepare_generate_kwargs

    def prepare(values, *, model=None):
        values = original_prepare(values, model=model)
        assert values.pop("position_ids").ndim == 3
        return values

    template.prepare_generate_kwargs = prepare


code = code.replace(
    "logger.info(f'model_parameter_info: {model_parameter_info}')",
    "logger.info(f'model_parameter_info: {model_parameter_info}')\nconfigure_generation(engine.template)",
)

import torch
from importlib import import_module

assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(0)
linear_module = import_module("jittor.nn.functional.linear")

def skip_shape_specialization(x, weight, bias):
    return None

linear_module._lt_linear_cuda = skip_shape_specialization

import textwrap
from transformers.models.qwen2_vl import modeling_qwen2_vl

original_mask = modeling_qwen2_vl.Qwen2VLModel.get_placeholder_mask
mask_source = textwrap.dedent(inspect.getsource(original_mask))
for kind in ("image", "video"):
    old = f"inputs_embeds[special_{kind}_mask].numel()"
    new = f"(int(n_{kind}_tokens.item()) * inputs_embeds.shape[-1])"
    assert mask_source.count(old) == 1
    mask_source = mask_source.replace(old, new)
namespace = {}
exec(compile(mask_source, inspect.getsourcefile(original_mask), "exec"), vars(modeling_qwen2_vl), namespace)
modeling_qwen2_vl.Qwen2VLModel.get_placeholder_mask = namespace["get_placeholder_mask"]

rows = []
assert "rows.append" in code
exec(compile(code, f"{notebook}:inference", "exec"), globals())
from PIL import Image
import jittor
assert jittor.core.backend_fallback_count() == 0
assert len(rows) == 10 and [row["sample"] for row in rows] == list(range(10))
for row in rows:
    with Image.open(output / f'{row["sample"]}.png') as image:
        assert image.format == "PNG" and image.size == tuple(row["size"])
        image.verify()
(output / "receipt.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
print("OCR_NOTEBOOK_INFER_PASS", len(rows), checkpoint, flush=True)
