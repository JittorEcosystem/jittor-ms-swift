from pathlib import Path
import hashlib,difflib,ast
src=Path('original.py')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='ccb2f276638582d6a117a0a522dbaf69cba8a21ddf2950ca02221f4367c64338'
s=src.read_text()
anchor='        # patchify\n        x = x.to(device=self.device, dtype=self.dtype)'
assert s.count(anchor)==1
change='''        # Preserve complete temporal patch groups, each a cu_seqlens interval.
        if encoder_metadata is None and grid_thw is not None and x.shape[0] > 32768:
            grids = grid_thw if isinstance(grid_thw, list) else grid_thw.tolist()
            if any(t > 1 for t, h, w in grids):
                print("Qwen2VL temporal batches", grids, x.shape[0], flush=True)
                pieces = []
                offset = 0
                for t, h, w in grids:
                    assert t > 0 and h > 0 and w > 0
                    assert h % self.spatial_merge_size == w % self.spatial_merge_size == 0
                    frames = max(1, 32768 // (h * w))
                    for start in range(0, t, frames):
                        n = min(t - start, frames)
                        end = offset + n * h * w
                        pieces.append(self.forward(x[offset:end], [[n, h, w]]))
                        offset = end
                assert offset == x.shape[0]
                return torch.cat(pieces, dim=0)

'''
from inside import chunk
new=chunk(s.replace(anchor,change+anchor))
ast.parse(new)
Path('qwen2_vl.py').write_text(new)
name='vllm/model_executor/models/qwen2_vl.py'
Path('temporal.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),new.splitlines(True),'a/'+name,'b/'+name)))
