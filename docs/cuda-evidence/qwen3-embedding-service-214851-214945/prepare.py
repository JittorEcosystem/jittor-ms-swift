from pathlib import Path
import sys
root=Path(sys.argv[1])
p=root/'infer_engine/vllm_engine.py'; s=p.read_text()
a='self.enforce_eager = enforce_eager'
assert s.count(a)==1
s=s.replace(a,'self.enforce_eager = True if task_type == "embedding" else enforce_eager')
a='        return EmbeddingResponse(\n            model=self.model_name, data=[EmbeddingResponseData(embedding=embedding)], usage=usage_info, id=request_id)'
assert s.count(a)==1
s=s.replace(a,'''        if self.task_type == "embedding":
            import json, os
            from pathlib import Path
            import torch
            assert torch.owner.core.backend_fallback_count() == 0
            Path(os.environ["SWIFT_EMBEDDING_VECTOR"]).write_text(json.dumps(embedding))
'''+a)
p.write_text(s)
p=root/'pipelines/infer/deploy.py'; s=p.read_text()
a='        while not is_accessible(deploy_args.port):\n            time.sleep(1)'
assert s.count(a)==1
p.write_text(s.replace(a,'''        while not is_accessible(deploy_args.port):
            if not process.is_alive():
                raise RuntimeError(f"Swift deployment exited early: {process.exitcode}")
            time.sleep(1)'''))
