"""Task-local compatibility helpers for the public LoRA-GA example."""


def svd_lowrank_torch_contract(matrix, q=6, niter=2, M=None, *, torch_module=None):
    """Return ``(U, S, V)`` with the ``torch.svd_lowrank`` shape contract.

    Jittor's native SVD, and therefore the torch-compatible ``linalg.svd``
    entry point, returns ``Vh``. ``torch.svd_lowrank`` instead returns the
    right singular vectors as columns of ``V``. Keep that distinction explicit
    for LoRA-GA's non-square gradient matrices.
    """
    if torch_module is None:
        import torch as torch_module
    if M is not None:
        matrix = matrix - M
    if len(matrix.shape) != 2:
        raise AssertionError(f"LoRA-GA expects a 2D gradient matrix, got {tuple(matrix.shape)}")
    u, singular_values, vh = torch_module.linalg.svd(matrix, full_matrices=False)
    q = min(q, singular_values.shape[0])
    return u[:, :q], singular_values[:q], vh[:q, :].transpose(0, 1)
