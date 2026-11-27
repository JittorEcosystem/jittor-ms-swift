import torch
import jittor as jt


def inverse_cholesky(lower):
    """For A=L Lᵀ, QR of L⁻¹ gives A⁻¹=Rᵀ R without forming L⁻ᵀ L⁻¹."""
    assert lower.is_cuda and isinstance(lower, jt.Var)
    size = lower.shape[-1]
    identity = torch.eye(size, dtype=lower.dtype, device=lower.device)
    inv_lower = torch.linalg.solve_triangular(lower, identity, upper=False)
    inv_lower.sync()
    del identity
    _, upper = jt.linalg.qr(inv_lower.contiguous())
    upper.sync()
    del inv_lower, _
    diagonal = upper.diag()
    signs = torch.where(diagonal < 0, -torch.ones_like(diagonal), torch.ones_like(diagonal))
    result = (upper * signs[:, None]).contiguous()
    result.sync()
    assert result.device == lower.device
    return result
