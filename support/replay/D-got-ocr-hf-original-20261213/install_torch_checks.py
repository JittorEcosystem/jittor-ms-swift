"""Concrete eager Torch checks used by the unchanged HF placeholder assertion."""
import torch
def _check_with(error_type, cond, message=None):
    if not isinstance(cond, bool):
        raise TypeError(f"cond must be a bool, but got {type(cond)}")
    if cond:
        return
    if not issubclass(error_type, Exception) or issubclass(error_type, Warning):
        raise AssertionError(f"error_type must be a subclass of Exception but not Warning, got {error_type}")
    if message is None:
        text="Expected cond to be True, but got False. (Could this error message be improved? If so, please report an enhancement request to PyTorch.)"
    else:
        if not callable(message):
            raise TypeError("message must be a callable")
        text=str(message())
    raise error_type(text)
def _check_tensor_all_with(error_type, cond, message=None):
    if not torch.is_tensor(cond):
        raise TypeError(f"cond must be a tensor, but got {type(cond)}")
    if cond.dtype != torch.bool:
        raise TypeError(f"cond tensor must have dtype torch.bool, but got {cond.dtype}")
    return _check_with(error_type, bool(cond.all().item()), message)
def install():
    assert hasattr(torch, "_torch_compat_install_context")
    installed=[]
    for name,func in (("_check_with",_check_with),("_check_tensor_all_with",_check_tensor_all_with)):
        if not hasattr(torch,name):
            setattr(torch,name,func);installed.append(name)
    return installed
