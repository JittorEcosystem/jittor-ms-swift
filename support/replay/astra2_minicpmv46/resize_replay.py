"""Single-session image preprocessing worker for the isolated MiniCPM-V 4.6 replay."""
import hashlib
import json
from pathlib import Path
import threading, subprocess, atexit, inspect
_worker = None
_lock = threading.Lock()
_checks = []
_child = "import os,runpy,sys,json\nassert os.environ['CUDA_VISIBLE_DEVICES']==''\nworker=sys.argv[1]\nmain=runpy.run_path(worker)['main']\nfor line in sys.stdin:\n sys.argv=[worker,*json.loads(line)]\n main()\n print('done',flush=True)\n"

def shutdown():
    global _worker
    if _worker is not None:
        (p, _worker) = (_worker, None)
        p.stdin.close()
        assert p.wait(timeout=30) == 0
atexit.register(shutdown)

def resize_request(argv, env, check, stdout):
    global _worker
    assert check and env['CUDA_VISIBLE_DEVICES'] == '' and (argv[-1] == 'bicubic')
    with _lock:
        if _worker is None:
            _worker = subprocess.Popen([argv[0], '-uB', '-c', _child, argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        _worker.stdin.write(json.dumps(argv[2:]) + chr(10))
        _worker.stdin.flush()
        assert _worker.stdout.readline().strip() == 'done'
        _checks.append((Path(argv[2]).read_bytes(), Path(argv[3]).read_bytes(), argv, env))

def audit_resize():
    import tempfile
    shutdown()
    assert len(_checks) >= 14
    verified = {}
    with tempfile.TemporaryDirectory() as tmp:
        for (x, y, argv, env) in _checks:
            key = (hashlib.sha256(x).hexdigest(), *argv[4:])
            if key not in verified:
                (src, dst) = (Path(tmp) / 'x.npy', Path(tmp) / 'y.npy')
                src.write_bytes(x)
                subprocess.run([*argv[:2], str(src), str(dst), *argv[4:]], env=env, check=True, stdout=subprocess.DEVNULL)
                verified[key] = dst.read_bytes()
            assert y == verified[key]
    (out / 'resize-check.json').write_text(json.dumps(dict(calls=len(_checks), unique=len(verified), matched=True)))

def install(directory):
    global out
    import minicpmv46_exact_resize_bridge
    out = Path(directory)
    assert out.is_dir() and (not (out / 'resize-check.json').exists())
    assert not _checks and _worker is None
    assert hashlib.sha256(Path(minicpmv46_exact_resize_bridge.__file__).read_bytes()).hexdigest() == 'afd6d44a81bc60c1189b0e5ff97201e53fe089e81d328ea856a96ff3514f0bf0'
    bridge = inspect.getsource(minicpmv46_exact_resize_bridge.install)
    assert bridge.count('subprocess.run(') == 1
    scope = dict(vars(minicpmv46_exact_resize_bridge), resize_request=resize_request)
    exec(compile(bridge.replace('subprocess.run(', 'resize_request('), '<persistent resize>', 'exec'), scope)
    scope['install']()
