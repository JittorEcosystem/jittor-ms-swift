import json
import inspect
import os
from pathlib import Path
import re
import sys
import shutil
import struct
notebook, output, role, *checkpoint_args = sys.argv[1:]
if len(checkpoint_args) > 1:
    raise ValueError("at most one trained checkpoint may be supplied")
if role not in {"jittor", "native"}:
    raise ValueError("role must be jittor or native")
for name in ("GROUNDING_DEPS", "GROUNDING_SWIFT_SOURCE"):
    if path := os.environ.get(name):
        sys.path.insert(0, path)
if role == "jittor" and (path := os.environ.get("GROUNDING_TORCHVISION_OVERLAY")):
    sys.path.insert(0, path)

import torch

assert torch.cuda.device_count() == 1
assert "4090" in torch.cuda.get_device_name(0)
nb = json.loads(Path(notebook).read_text())
code, = ["".join(c["source"]) for c in nb["cells"]
         if c["cell_type"]=="code" and "def draw_bbox_qwen2_vl" in "".join(c["source"])]
code = code.replace("os.environ['CUDA_VISIBLE_DEVICES'] = '0'", "")
code = code.replace("from IPython.display import display", "def display(image):\n    pass")
code = code.replace("response = infer_stream(engine, InferRequest(**data))", """response = infer_stream(engine, InferRequest(**data))
    assert response.strip()
    records.append({"sample": i, "response": response, "size": image.size,
                    "boxes": re.findall(box_pattern, response)})""")
code = code.replace("output_dir = 'images_bbox'", "output_dir = output")
def adapter_for_current_layout(source_path):
    source = Path(source_path)
    target = Path(os.environ["HF_HOME"]).parent / "remapped-grounding-adapter"
    if (target / "adapter_model.safetensors").is_file():
        return str(target)
    shutil.copytree(source, target)
    path = target / "adapter_model.safetensors"
    with path.open("rb") as src:
        length, = struct.unpack("<Q", src.read(8))
        header = json.loads(src.read(length))
        mapped = {}
        for key, spec in header.items():
            if key == "__metadata__":
                mapped[key] = spec
                continue
            old = "base_model.model.model.layers."
            assert key.startswith(old), key
            replacement = "base_model.model.model.language_model.layers." + key[len(old):]
            assert replacement not in mapped
            mapped[replacement] = spec
        assert sum(key != "__metadata__" for key in mapped) == 392
        encoded = json.dumps(mapped, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as dst:
            dst.write(struct.pack("<Q", len(encoded)))
            dst.write(encoded)
            shutil.copyfileobj(src, dst)
    tmp.replace(path)
    return str(target)

adapter_download = "adapter_path = safe_snapshot_download(model_id_or_path)"
assert code.count(adapter_download) == 1
if checkpoint_args:
    checkpoint = Path(checkpoint_args[0]).resolve()
    assert (checkpoint / "trainer_state.json").is_file()
    assert (checkpoint / "adapter_model.safetensors").is_file()
    code = code.replace(adapter_download, "adapter_path = str(checkpoint)")
else:
    code = code.replace(adapter_download,
                        "adapter_path = adapter_for_current_layout(safe_snapshot_download(model_id_or_path))")
# Prepare the identical seeded split before model loading to bound host memory.
engine_line = "engine = TransformersEngine(args.model, adapters=[adapter_path])"
dataset_line = "_, val_dataset = load_dataset(args.dataset, split_dataset_ratio=args.split_dataset_ratio, num_proc=4, seed=args.seed)"
assert code.count(engine_line) == code.count(dataset_line) == 1
code = code.replace(engine_line, "")
code = code.replace(dataset_line, dataset_line.replace("num_proc=4", "num_proc=1") + "\n" + engine_line)
code = code.replace(engine_line, engine_line + "\nconfigure_generation(engine.template)")

def configure_generation(template):
    original_prepare = template.prepare_generate_kwargs

    def prepare_generation(values, *, model=None):
        values = original_prepare(values, model=model)
        # Transformers computes visual RoPE and slices positions as the cache grows.
        # The template supplies a full prompt tensor, which is reused on decode.
        assert values.pop("position_ids").ndim == 3
        return values

    template.prepare_generate_kwargs = prepare_generation

box_pattern = r"<\|object_ref_start\|>(.*?)<\|object_ref_end\|><\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>"
code = code.replace("InferRequest(**data)", "notebook_request(InferRequest, data)")
def notebook_request(request_type, row):
    fields = inspect.signature(request_type).parameters
    assert "messages" in fields and "images" in fields
    from copy import deepcopy

    request_fields = {key: value for key, value in row.items() if key in fields}
    request_fields["messages"] = deepcopy(request_fields["messages"])
    reference = request_type.remove_response(request_fields["messages"])
    assert isinstance(reference, str) and reference.strip(), "Grounding reference is missing"
    return request_type(**request_fields)

if role == "jittor":
    original_unique_consecutive = torch.unique_consecutive

    def vision_unique_consecutive(values, *args, **kwargs):
        if values.is_cuda and values.ndim == 1 and values.dtype in (torch.int32, torch.int64) and not args and not kwargs:
            return original_unique_consecutive(values.cpu()).to(values.device)
        return original_unique_consecutive(values, *args, **kwargs)

    torch.unique_consecutive = vision_unique_consecutive

    import textwrap
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as model_code

    # Each placeholder broadcasts across the full hidden width.
    original_mask = model_code.Qwen2_5_VLModel.get_placeholder_mask
    mask_source = textwrap.dedent(inspect.getsource(original_mask))
    for kind in ("image", "video"):
        old = f"inputs_embeds[special_{kind}_mask].numel()"
        new = f"(int(n_{kind}_tokens.item()) * inputs_embeds.shape[-1])"
        assert mask_source.count(old) == 1
        mask_source = mask_source.replace(old, new)
    namespace = {}
    exec(compile(mask_source, inspect.getsourcefile(original_mask), "exec"), vars(model_code), namespace)
    model_code.Qwen2_5_VLModel.get_placeholder_mask = namespace["get_placeholder_mask"]

if os.environ.get("GROUND_TRACE", "0") == "1":
    from swift.infer_engine.transformers_engine import TokensIteratorStreamer

    original_put = TokensIteratorStreamer.put
    def trace_put(self, value):
        if not hasattr(self, "_ground_count"):
            self._ground_count = 0
        if self._ground_count < 10:
            print("GROUND_STREAM_IDS", self._ground_count, tuple(value.shape),
                  value.reshape(-1)[-12:].tolist(), flush=True)
        self._ground_count += 1
        return original_put(self, value)

    TokensIteratorStreamer.put = trace_put

assert "records.append" in code
records = []
exec(compile(code,notebook + ':grounding-inference',"exec"),globals())
assert len(records) == len(val_dataset) == 20
assert all(Path(output,f"{i}.png").stat().st_size for i in range(len(records)))
assert any(row["boxes"] for row in records), "No parsed boxes on the original validation split"
if role == "jittor":
    import jittor
    assert jittor.core.backend_fallback_count() == 0
Path(output, "receipt.json").write_text(json.dumps(records, ensure_ascii=False, indent=2)+"\n")
print("NOTEBOOK_GROUNDING_PASS", role, len(records), sum(len(row["boxes"]) for row in records), flush=True)
