"""Run source/tool contracts without importing Torch, Swift or Jittor."""
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
def main():
    env=os.environ.copy()
    for name in ('PYTEST_ADDOPTS','PYTEST_PLUGINS','JITTOR_TORCH_SHIM','JITTOR_TORCH_INDEPENDENT'):
        env.pop(name,None)
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',PYTHONUTF8='1')
    return subprocess.run([sys.executable,'-m','pytest','-q','-ra','tests'],cwd=ROOT,env=env,check=False).returncode
if __name__=='__main__':raise SystemExit(main())
