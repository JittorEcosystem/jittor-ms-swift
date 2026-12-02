#!/bin/bash
set -euo pipefail
tool_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
S=$(realpath "${SWIFT_SOURCE:?Set SWIFT_SOURCE to the pinned upstream checkout}")
O=$(realpath "${PYTORCH_ORACLE_VENV:?Set PYTORCH_ORACLE_VENV to the native Python 3.11 environment}")
wheel_cache=$(realpath "${UNSLOTH_WHEEL_CACHE:?Set UNSLOTH_WHEEL_CACHE to the offline wheel directory}")
model=$(realpath "${UNSLOTH_MODEL_DIR:?Set UNSLOTH_MODEL_DIR to the original model snapshot}")
J=$(realpath "${JITTOR_SOURCE_ROOT:?Set JITTOR_SOURCE_ROOT to the tested Jittor checkout}")
test "$(git -C "$S" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
test "$(git -C "$J" rev-parse HEAD)" = f9f543e78bd135b73ce2a4d032cc1c7bfacba1a7
test -s "$model/config.json"
scratch=${UNSLOTH_RUN_ROOT:-${TMPDIR:-/tmp}}
R=$(mktemp -d "$scratch/swift-unsloth-receipt.XXXXXX")
export UNSLOTH_DRIVER="$tool_dir/run_sft.py"

echo "${SLURM_JOB_ID:-local}.${SLURM_STEP_ID:-0}" | tee "$R/step.txt"
W=$(mktemp -d "$scratch/swift-unsloth-runtime.XXXXXX")
export XDG_CACHE_HOME="$W/cache" TMPDIR="$W/tmp" PYTHONNOUSERSITE=1
mkdir "$TMPDIR"
unset JITTOR_TORCH_SHIM PYTHONPATH
"$O/bin/python" -m venv --without-pip "$W/venv"
echo "$O/lib/python3.11/site-packages" > "$W/venv/lib/python3.11/site-packages/oracle.pth"
printf 'torch==2.11.0\n' > "$W/constraints"
"$W/venv/bin/python" -m pip --disable-pip-version-check --no-cache-dir install --no-index --find-links "$wheel_cache" -c "$W/constraints" "$wheel_cache/unsloth-2026.8.20-py3-none-any.whl" "$wheel_cache/unsloth_zoo-2026.11.13-py3-none-any.whl" "peft==0.18.1" > "$R/install.log" 2>&1
# Inductor is absent on the Jittor backend, so no Inductor options apply.
python3 - "$W/venv/lib/python3.11/site-packages/unsloth_zoo/temporary_patches/common.py" <<'PATCH'
from pathlib import Path
import sys

file = Path(sys.argv[1])
source = file.read_text()
old = "inductor_config_source = inspect.getsource(torch._inductor.config)"
assert source.count(old) == 1
source = source.replace(old, """if getattr(torch._inductor.config, "__file__", None) is None:
    inductor_config_source = ""
else:
    inductor_config_source = inspect.getsource(torch._inductor.config)""")
compile(source, str(file), "exec")
file.write_text(source)
PATCH
"$W/venv/bin/python" "$tool_dir/patch_dense_init.py" "$W/venv/lib/python3.11/site-packages/unsloth_zoo/temporary_patches"
"$W/venv/bin/python" - "$W/venv/lib/python3.11/site-packages/unsloth_zoo/loss_utils.py" <<'SHAPES'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
old = "mark_static  = torch._dynamo.mark_static\n"
assert source.count(old) == 1
lines = source.replace(old, "").splitlines(keepends=True)
assert sum(line.lstrip().startswith("mark_static (") for line in lines) == 3
source = "".join(line for line in lines if not line.lstrip().startswith("mark_static ("))
compile(source, str(path), "exec")
path.write_text(source)
SHAPES
"$W/venv/bin/python" - "$W/venv/lib/python3.11/site-packages/unsloth_zoo/temporary_patches/misc.py" <<'BLOCKMASK'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
old = '    if hasattr(BlockMask.to, "_unsloth_original_to"):'
new = '    if not hasattr(BlockMask, "to") or hasattr(BlockMask.to, "_unsloth_original_to"):'
assert source.count(old) == 1
source = source.replace(old, new)
compile(source, str(path), "exec")
path.write_text(source)
BLOCKMASK
"$W/venv/bin/python" - "$W/venv/lib/python3.11/site-packages/unsloth/models/_utils.py" <<'INDUCTOR_HINTS'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
start = source.index("# Just remove max_autotune_gemm warning")
end = source.index("patch_torch_compile(", start)
assert "DeviceProperties" in source[start:end] and "torch._inductor.utils.is_big_gpu" in source[start:end]
end = source.index("\n)", end) + len("\n)")
source = source[:start] + source[end:]
compile(source, str(path), "exec")
path.write_text(source)
INDUCTOR_HINTS
"$W/venv/bin/python" - "$W/venv/lib/python3.11/site-packages/peft/tuners/lora/torchao.py" <<'DENSE_PEFT'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
old = "    if not is_torchao_available():"
new = "    if type(target_base_layer.weight) is torch.nn.Parameter or not is_torchao_available():"
assert source.count(old) == 1
source = source.replace(old, new)
compile(source, str(path), "exec")
path.write_text(source)
DENSE_PEFT
# This exact official recipe uses dense LoRA without TorchAO quantization.
mkdir "$W/unused-quantization"
mv -- "$W/venv/lib/python3.11/site-packages/torchao" "$W"/venv/lib/python3.11/site-packages/torchao-*.dist-info "$W/unused-quantization/"
"$W/venv/bin/python" - "$W/venv/lib/python3.11/site-packages/unsloth/kernels/flex_attention.py" <<'EAGER_FLEX'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
old = "@torch.compile(fullgraph = True, dynamic = True, options = torch_compile_options)\n"
assert source.count(old) == 1
source = "".join(line for line in source.splitlines(keepends=True) if line.lstrip() != old)
compile(source, str(path), "exec")
path.write_text(source)
EAGER_FLEX
"$W/venv/bin/python" - "$W/venv/lib/python3.11/site-packages/unsloth/models/llama.py" <<'GQA'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
old = 'SDPA_HAS_GQA = "enable_gqa" in scaled_dot_product_attention.__doc__'
new = 'SDPA_HAS_GQA = "enable_gqa" in __import__("inspect").signature(scaled_dot_product_attention).parameters'
assert source.count(old) == 1
source = source.replace(old, new)
compile(source, str(path), "exec")
path.write_text(source)
GQA
"$W/venv/bin/python" - "$W/venv/lib/python3.11/site-packages/unsloth_zoo/rl_replacements.py" <<'RL_PROBE'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
old = 'hasattr(torch.ops.aten.mm, "dtype")'
new = 'hasattr(getattr(torch.ops.aten, "mm", None), "dtype")'
assert source.count(old) == 5
source = source.replace(old, new)
compile(source, str(path), "exec")
path.write_text(source)
RL_PROBE
"$W/venv/bin/python" - "$W/venv/lib/python3.11/site-packages/unsloth_zoo/sequence_tiling.py" <<'TILING'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
old = "hasattr(torch._C.DispatchKey, k)"
new = 'hasattr(getattr(torch._C, "DispatchKey", None), k)'
assert source.count(old) == 2
source = source.replace(old, new)
compile(source, str(path), "exec")
path.write_text(source)
TILING
mv -- "$W/venv/lib/python3.11/site-packages/bitsandbytes" "$W"/venv/lib/python3.11/site-packages/bitsandbytes-*.dist-info "$W/unused-quantization/"
"$W/venv/bin/python" - "$W/venv/lib/python3.11/site-packages/unsloth_zoo/patching_utils.py" <<'DENSE_DTYPES'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
start = source.index("    # Patch all dtypes: BnB defaults")
end = source.index("    # Determine the model", start)
assert "Peft_Linear4bit" in source[start:end]
guard = """    if (getattr(model, "is_loaded_in_4bit", False)
            or getattr(model, "is_loaded_in_8bit", False)
            or getattr(model.config, "quantization_config", None) is not None):
        raise NotImplementedError("This Jittor Unsloth run supports unquantized dense LoRA")
    bnb_linear_types = ()

"""
source = source[:start] + guard + source[end:]
old = "isinstance(module, (Bnb_Linear4bit, Peft_Linear4bit))"
assert source.count(old) == 1
source = source.replace(old, "isinstance(module, bnb_linear_types)")
compile(source, str(path), "exec")
path.write_text(source)
DENSE_DTYPES
"$W/venv/bin/python" - "$W/venv/lib/python3.11/site-packages/unsloth/kernels/cross_entropy_loss.py" <<'CROSS_ENTROPY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
old = "dloss = tl.load(dloss_ptr)"
new = "dloss = tl.load(dloss_ptr).to(tl.float32)"
assert source.count(old) == 1
source = source.replace(old, new)
compile(source, str(path), "exec")
path.write_text(source)
CROSS_ENTROPY
export UNSLOTH_COMPILE_DISABLE=partial
export PYTHONPATH="$J/python:$S" JITTOR_SOURCE_ROOT="$J"
export JITTOR_TORCH_SHIM=1 JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export JITTOR_HOME="$W/jittor" JITTOR_TORCH_EXTENSIONS_DIR="$W/extensions"
"$W/venv/bin/python" -m jittor.compat.shim.deploy --target "$W/shim" > "$R/shim.log" 2>&1
test -f "$W/shim/torchvision/__init__.py"
export PYTHONPATH="$W/shim:$PYTHONPATH"
export UNSLOTH_PYTORCH_CHECKPOINT_SOURCE="$O/lib/python3.11/site-packages/torch/utils/checkpoint.py"
export UNSLOTH_DISABLE_STATISTICS=1 UNSLOTH_SWIFT_SOURCE="$S"
export MODELSCOPE_CACHE="$W/modelscope" HF_HOME="$W/hf" UNSLOTH_RUN_OUTPUT="$W/output"
mkdir "$W/bin"
cat > "$W/bin/swift" <<'CLI'
#!/bin/bash
set -euo pipefail
test "$1" = sft && shift
exec python "$UNSLOTH_DRIVER" "$UNSLOTH_SWIFT_SOURCE/swift/cli/sft.py" "$@" --output_dir "$UNSLOTH_RUN_OUTPUT" --save_steps 20 --report_to none
CLI
chmod 700 "$W/bin/swift"
export PATH="$W/bin:$W/venv/bin:$PATH"
sha256sum "$S/examples/train/tuners/unsloth/train.sh" > "$R/official-source.sha256"
nvidia-smi --query-gpu=timestamp,index,name,memory.total,memory.used --format=csv -l 1 > "$R/gpu.csv" &
sampler=$!
finish() {
    local code=$?
    kill "$sampler" 2>/dev/null || true
    printf 'UNSLOTH_RECEIPT %s\n' "$R"
    if [[ -f "$R/trainer_state.json" ]]; then cat "$R/trainer_state.json"; fi
    if [[ -f "$R/gpu.csv" ]]; then
        awk -F, 'NR>1 {if ($5 + 0 > peak) peak=$5 + 0} END {print "UNSLOTH_PEAK_MIB",peak}' "$R/gpu.csv"
    fi
    exit "$code"
}
trap finish EXIT
sed '/^CUDA_VISIBLE_DEVICES=0 /d' "$S/examples/train/tuners/unsloth/train.sh" > "$W/train.sh"
mkdir "$W/Qwen"
ln -s "$model" "$W/Qwen/Qwen2.5-7B-Instruct"
cd "$W"
bash "$W/train.sh"
"$W/venv/bin/python" - "$W/output" "$R" <<'VERIFY'
import json,math,sys
from pathlib import Path
state,=Path(sys.argv[1]).glob("**/checkpoint-63/trainer_state.json")
receipt=json.loads(state.read_text())
assert receipt["global_step"] == 63 and abs(receipt["epoch"] - 1.0) < .02
loss=[row["loss"] for row in receipt["log_history"] if "loss" in row]
assert loss and all(map(math.isfinite,loss))
norms = [row["grad_norm"] for row in receipt["log_history"] if "grad_norm" in row]
assert norms and all(math.isfinite(value) for value in norms) and any(value > 0 for value in norms), norms
with (state.parent / "adapter_model.safetensors").open("rb") as stream:
    length = int.from_bytes(stream.read(8), "little")
    metadata = json.loads(stream.read(length))
    payload = stream.read()
assert any("lora_B" in name and any(payload[item["data_offsets"][0]:item["data_offsets"][1]])
           for name, item in metadata.items() if name != "__metadata__"), "LoRA B stayed at its zero initialization"
assert (state.parent/"adapter_model.safetensors").stat().st_size>0
Path(sys.argv[2],"trainer_state.json").write_text(state.read_text())
print("UNSLOTH_JITTOR_FULL_EPOCH_PASS",loss,flush=True)
VERIFY
