from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
old = '''                    factor.sync()
                    try:
                        inverse = self.block_cholesky_inverse(factor, block_size=self.columns)
                    except torch.OutOfMemoryError:
                        inverse = self.block_cholesky_inverse(factor, block_size=self.columns // 2)
                        log.warn("Quantization: OOM bypassed via low memory math at a cost of lower accuracy: `cholesky_inverse`")
                    Hinv = torch.linalg.cholesky(inverse, upper=True)
                    Hinv.sync()
'''
new = '''                    factor.sync()
                    del trial
                    if self.columns >= 16000:
                        from omni_gptq_qr import inverse_cholesky
                        Hinv = inverse_cholesky(factor)
                    else:
                        try:
                            inverse = self.block_cholesky_inverse(factor, block_size=self.columns)
                            inverse.sync()
                        except torch.OutOfMemoryError:
                            inverse = self.block_cholesky_inverse(factor, block_size=self.columns // 2)
                            inverse.sync()
                            log.warn("Quantization: OOM bypassed via low memory math at a cost of lower accuracy: `cholesky_inverse`")
                        Hinv = torch.linalg.cholesky(inverse, upper=True)
                        Hinv.sync()
                        del inverse
                    del factor
'''
assert s.count(old) == 1
p.write_text(s.replace(old, new))
