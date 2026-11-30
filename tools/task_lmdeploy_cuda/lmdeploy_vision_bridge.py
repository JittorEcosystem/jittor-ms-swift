"""Private subprocess boundary between Jittor vision and native TurboMind."""
import atexit
import os
from multiprocessing.connection import Connection
from pathlib import Path
import socket
import subprocess
import sys


class VisionBridge:
    def __init__(self, model_path, backend, tp):
        parent, child = socket.socketpair()
        env = os.environ.copy()
        env.pop("LMDEPLOY_VISION_BRIDGE_PYTHON", None)
        env["PYTHONPATH"] = env.pop("LMDEPLOY_JITTOR_PYTHONPATH")
        env["LD_LIBRARY_PATH"] = env.pop("LMDEPLOY_JITTOR_LIBRARIES")
        self.connection = Connection(parent.detach())
        self.process = subprocess.Popen(
            [os.environ["LMDEPLOY_VISION_BRIDGE_PYTHON"], str(Path(__file__).resolve()),
             str(child.fileno()), model_path, backend, str(tp)],
            pass_fds=(child.fileno(),), env=env,
        )
        child.close()
        atexit.register(self.close)
        assert self.connection.recv() == ("ready", tp)

    def encode(self, messages, batch_size):
        self.connection.send((messages, batch_size))
        status, result = self.connection.recv()
        if status != "ok":
            raise RuntimeError(result)
        return result

    def close(self):
        if self.connection.closed:
            return
        self.connection.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)


def worker(fd, model_path, backend, tp):
    import traceback
    import jittor
    import torch
    from lmdeploy.messages import TurbomindEngineConfig
    from lmdeploy.vl.model.builder import load_vl_model

    assert torch.cuda.device_count() == tp
    assert "jittor" in torch.__file__, torch.__file__
    model = load_vl_model(model_path, backend, backend_config=TurbomindEngineConfig(tp=tp))
    print("JITTOR_VISION_PROCESS_READY", jittor.__version__, torch.cuda.device_count(), flush=True)
    with Connection(fd) as connection:
        connection.send(("ready", tp))
        requests = 0
        while True:
            try:
                messages, batch_size = connection.recv()
            except EOFError:
                break
            try:
                outputs = model.forward(model.preprocess(messages), batch_size)
                features = [value.cpu().numpy().copy() for value in outputs[-1]["content"]]
                assert all(value.ndim == 2 for value in features)
                connection.send(("ok", features))
                requests += 1
                if requests % 100 == 0:
                    print("JITTOR_VISION_REQUESTS", requests, flush=True)
            except Exception:
                connection.send(("error", traceback.format_exc()))
                raise


if __name__ == "__main__":
    worker(int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]))
