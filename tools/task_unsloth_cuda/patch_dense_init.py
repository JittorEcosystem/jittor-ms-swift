"""Skip only the eager registrations that import unsupported MoE custom ops."""
import ast
from pathlib import Path
import sys

package = Path(sys.argv[1])
dependencies = {}
for module in package.glob("*.py"):
    if module.stem == "__init__":
        continue
    dependencies[module.stem] = {
        item.module for item in ast.walk(ast.parse(module.read_text()))
        if isinstance(item, ast.ImportFrom) and item.level == 1
    }

unsupported = {name for name in dependencies if "moe" in name or name.startswith("gpt_oss")}
while True:
    dependent = {name for name, imports in dependencies.items() if imports & unsupported}
    if dependent <= unsupported:
        break
    unsupported.update(dependent)

init = package / "__init__.py"
source = init.read_text()
filtered = [
    line for line in source.splitlines(keepends=True)
    if not any(line.startswith(f"from .{name} import ") for name in unsupported)
]
result = "".join(filtered)
assert result != source and "from .common import *" in result
compile(result, str(init), "exec")
init.write_text(result)
print("Unsloth dense Qwen2 excludes incompatible MoE registrations:", sorted(unsupported))

# Harmony is exported only by the excluded GPT-OSS patch and has no
# caller in the dense Qwen2 training path.
root = package.parent / "__init__.py"
source = root.read_text()
harmony_import = ("    from unsloth_zoo.temporary_patches import (\n"
                  "        encode_conversations_with_harmony,\n"
                  "    )\n")
assert source.count(harmony_import) == 1
result = source.replace(harmony_import, "")
compile(result, str(root), "exec")
root.write_text(result)

softmax = package.parent / "fused_losses" / "stable_softmax.py"
source = softmax.read_text()
old = '_ASSERT_ASYNC_MSG = "msg" in torch.ops.aten._assert_async.overloads()'
assert source.count(old) == 1
source = source.replace(old, """def _jittor_checked_scalar(condition, message="Unsloth: cross entropy target out of bounds"):
    if not bool(condition.item()):
        raise IndexError(message)
""")
start = source.index("    if target.is_cuda or torch.compiler.is_compiling():", source.index("def _check_targets"))
end = source.index("\n\n\ndef cross_entropy_rows", start)
source = (
    source[:start] +
    '    _jittor_checked_scalar(torch.logical_not(bad.any()), '
    'f"Unsloth: cross entropy target out of bounds for vocabulary {vocab_size}")' +
    source[end:]
)
compile(source, str(softmax), "exec")
softmax.write_text(source)

for name in ("cross_entropy_loss.py", "fused_linear.py"):
    path = softmax.with_name(name)
    source = path.read_text()
    assert source.count(old) == 1
    source = source.replace(old, "from .stable_softmax import _jittor_checked_scalar\n_ASSERT_ASYNC_MSG = True")
    source = source.replace("torch._assert_async(ok", "_jittor_checked_scalar(ok")
    if name == "cross_entropy_loss.py":
        assert source.count("torch._C._nn.linear") == 1
        source = source.replace("torch._C._nn.linear", "torch.nn.functional.linear")
    compile(source, str(path), "exec")
    path.write_text(source)

checkpoint = package.parent / "gradient_checkpointing.py"
source = checkpoint.read_text()
old = "_moe_checkpoint_route_op = _register_moe_checkpoint_route_op()"
assert source.count(old) == 1
source = source.replace(old, """def _moe_checkpoint_route_op(*args):
    raise NotImplementedError("Jittor Unsloth validation supports dense Qwen2 LoRA only")
""")
compile(source, str(checkpoint), "exec")
checkpoint.write_text(source)
