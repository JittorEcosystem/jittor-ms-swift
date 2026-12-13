import runpy,json
from pathlib import Path
p=Path(__file__).parent
assert json.loads((p/"offline-meta-contract.json").read_text())["passed"]
runpy.run_path(str(p/"check_helper_identity.py"),run_name="__main__")
runpy.run_path(str(p/"check_offline_imports.py"),run_name="__main__")
