from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
old = '''                H[diag, diag] += damp

                with lock:
                    # print(f"H SHAPE: {H.shape}")
                    H = torch.linalg.cholesky(H)

                    try:
                        H = self.block_cholesky_inverse(H, block_size=self.columns)
                    except torch.OutOfMemoryError:
                        # half the block size will use ~18% less memory but at higher accuracy loss: 1^-2 vs 1^-8
                        # worth the tradeoff since it's either oom or slightly higher accuracy loss
                        H = self.block_cholesky_inverse(H, block_size=self.columns//2)
                        log.warn("Quantization: OOM bypassed via low memory math at a cost of lower accuracy: `cholesky_inverse`")

                    H = torch.linalg.cholesky(H, upper=True)
                    Hinv = H
'''
new = '''                trial = H.clone()
                trial[diag, diag] += damp

                # Jittor reports CUDA solver errors when the factor is
                # evaluated. Keep both evaluations inside the damping retry.
                with lock, torch.cuda.device(self.device):
                    factor = torch.linalg.cholesky(trial)
                    factor.sync()
                    try:
                        inverse = self.block_cholesky_inverse(factor, block_size=self.columns)
                    except torch.OutOfMemoryError:
                        inverse = self.block_cholesky_inverse(factor, block_size=self.columns // 2)
                        log.warn("Quantization: OOM bypassed via low memory math at a cost of lower accuracy: `cholesky_inverse`")
                    Hinv = torch.linalg.cholesky(inverse, upper=True)
                    Hinv.sync()
'''
assert source.count(old) == 1
path.write_text(source.replace(old, new))
