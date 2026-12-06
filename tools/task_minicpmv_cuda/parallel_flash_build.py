from pathlib import Path
import ast
import sys

path = Path(sys.argv[1]) / "jittor/compat/shim/cpp_extension/__init__.py"
source = path.read_text()
start_marker = "    # compile (skip if up-to-date unless force)\n"
end_marker = "    # link with nvcc"
if "MINICPM_FLASH_COMPILE_JOBS" in source:
    raise SystemExit(0)
start = source.index(start_marker)
end = source.index(end_marker, start)
block = source[start:end]
assert block.count("    for src, obj, cmd in cmds:") == 1
compile_source = block.split("    for src, obj, cmd in cmds:\n", 1)[1]
compile_source = compile_source.replace("            continue\n", "            return\n", 1)
replacement = """    def compile_source(entry):
        src, obj, cmd = entry
""" + compile_source + """    jobs = 1
    if name == "flash_attn_2_cuda_jittor":
        jobs = min(4, max(1, int(os.environ.get("MINICPM_FLASH_COMPILE_JOBS", "1"))))
    if jobs > 1 and len({obj for _, obj, _ in cmds}) == len(cmds):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=jobs) as executor:
            tuple(executor.map(compile_source, cmds))
    else:
        for entry in cmds:
            compile_source(entry)

"""
patched = source[:start] + replacement + source[end:]
ast.parse(patched)
temporary = path.with_name(".minicpm-cpp-extension.tmp")
temporary.write_text(patched)
temporary.replace(path)
