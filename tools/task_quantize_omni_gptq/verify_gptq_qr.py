import torch
from omni_gptq_qr import inverse_cholesky

for index in range(2):
    with torch.cuda.device(index):
        matrix = torch.tensor([[4., 1., 2.], [1., 3., -1.], [2., -1., 5.]],
                              device=f"cuda:{index}", dtype=torch.float32)
        factor = torch.linalg.cholesky(matrix)
        upper = inverse_cholesky(factor)
        assert torch.all(upper.diag() > 0).item()
        torch.testing.assert_close(upper, torch.triu(upper), atol=1e-6, rtol=1e-6)
        expected = torch.eye(3, device=matrix.device, dtype=matrix.dtype)
        torch.testing.assert_close(matrix @ (upper.T @ upper), expected, atol=2e-6, rtol=2e-6)
        print("GPTQ triangular inverse QR passed on", matrix.device, flush=True)
