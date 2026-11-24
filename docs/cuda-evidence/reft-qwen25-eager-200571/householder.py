def effective_rotation(torch, raw, base):
    """Native tall-real Householder parametrization, including dynamic trivialization."""
    n, k = raw.shape
    assert n > k > 0 and tuple(base.shape) == (n, n)
    identity = torch.eye(n, k, device=raw.device, dtype=raw.dtype)
    q = identity
    lower = raw.tril(diagonal=-1)
    for i in range(k - 1, -1, -1):
        v = lower[:, i:i+1] + identity[:, i:i+1]
        tau = 2.0 / (v.square().sum())
        q = q - tau * v * (v * q).sum(dim=0, keepdim=True)
    signs = raw.diagonal(dim1=-2, dim2=-1).detach().int().to(raw.dtype)
    return base @ (q * signs.unsqueeze(0))
