#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
    printf 'Usage: %s SWIFT_CHECKOUT MODEL_DIR DEEPSEEK_VL2_CHECKOUT\n' "$0" >&2
    exit 2
fi
tool_dir=$(cd "$(dirname "$0")" && pwd -P)
swift_source=$(cd "$1" && pwd -P)
export DSVL2_MODEL=$(cd "$2" && pwd -P)
export DSVL2_MODEL_SOURCE=$(cd "$3" && pwd -P)
export DSVL2_PLUGIN="$tool_dir/swift_441.py"
export DSVL2_PYTHON=$(command -v python)
test "$(git -C "$swift_source" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
test "$(git -C "$DSVL2_MODEL_SOURCE" rev-parse HEAD)" = ef9f91e2b6426536b83294c11742c27be66361b1
git -C "$swift_source" diff --quiet HEAD -- examples/models/deepseek_vl2/train.sh
export PYTHONPATH="$swift_source${PYTHONPATH:+:$PYTHONPATH}"
export DSVL2_ALLOCATED_DEVICE="${CUDA_VISIBLE_DEVICES:-0}"
bin=$(mktemp -d)
trap 'rm -rf "$bin"' EXIT
cat > "$bin/pip" <<'PIP'
#!/usr/bin/env bash
set -euo pipefail
[[ "$#" -eq 3 && "$1" == install && "$2" == 'transformers==4.41.*' && "$3" == 'peft==0.11.*' ]]
"$DSVL2_PYTHON" -c 'from importlib.metadata import version; assert version("transformers") == "4.41.2" and version("peft") == "0.11.1"'
PIP
cat > "$bin/swift" <<'SWIFT'
#!/usr/bin/env python
import os
import sys

args = sys.argv[1:]
assert args[0] == "sft"
model_slot = args.index("--model") + 1
assert args[model_slot] == "deepseek-ai/deepseek-vl2-tiny"
args[model_slot] = os.environ["DSVL2_MODEL"]
args += ["--model_type", "deepseek_vl2", "--local_repo_path", os.environ["DSVL2_MODEL_SOURCE"],
         "--external_plugins", os.environ["DSVL2_PLUGIN"]]
extra = os.environ.get("DSVL2_PROBE_PLUGIN")
if extra:
    args += [extra, "--callbacks", "deepseek_vl2_parity", "--max_steps", "3",
             "--logging_steps", "1", "--save_steps", "3", "--eval_steps", "3"]
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["DSVL2_ALLOCATED_DEVICE"]
python = os.environ["DSVL2_PYTHON"]
os.execv(python, [python, "-u", "-m", "swift.cli.main", *args])
SWIFT
chmod +x "$bin/pip" "$bin/swift"
PATH="$bin:$PATH" bash "$swift_source/examples/models/deepseek_vl2/train.sh"
