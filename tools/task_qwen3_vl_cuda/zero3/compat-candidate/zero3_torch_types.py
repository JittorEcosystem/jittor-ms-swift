"""Match the Torch dtype alias used at import time by Transformers 5."""
def install():
    import torch
    import torch.types
    if not hasattr(torch.types, "_dtype"):
        torch.types._dtype = torch.dtype
