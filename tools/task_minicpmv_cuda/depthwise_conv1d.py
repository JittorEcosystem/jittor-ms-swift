"""CUDA implementation of MiniCPM-V's length-four depthwise convolution."""
import torch
import jittor as jt

functional = torch.nn.functional
base_conv = functional.conv1d
printed = False

def is_stencil(x, weight, stride, padding, dilation, groups):
    return (x.is_cuda and x.ndim == 3 and x.is_floating_point()
            and weight.is_floating_point() and tuple(weight.shape) == (6144, 1, 4)
            and groups == x.shape[1] == 6144 and stride in (1, (1,))
            and dilation in (1, (1,)) and padding in (3, (3,)))

def stencil(x, weight, bias):
    global printed
    compute_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else x.dtype
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        padded = functional.pad(x.float(), (3, 3))
        size = x.shape[-1] + 3
        kernel = weight.float().transpose(0, 1)
        y = padded[..., :size] * kernel[..., :1]
        for offset in range(1, 4):
            y = y + padded[..., offset:offset + size] * kernel[..., offset:offset + 1]
        if bias is not None:
            y = y + bias.float().reshape(1, -1, 1)
        y = y.to(dtype=compute_dtype)
    if not printed:
        print("MINICPM_DEPTHWISE_STENCIL_ACTIVE", tuple(x.shape), tuple(weight.shape), flush=True)
        printed = True
    return y

def conv1d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if is_stencil(x, weight, stride, padding, dilation, groups):
        return stencil(x, weight, bias)
    return base_conv(x, weight, bias, stride, padding, dilation, groups)

functional.conv1d = conv1d
module = torch.nn.Conv1d
base_execute = module.execute
base_forward = module.forward

def first_axis(value):
    return value[0] if isinstance(value, (tuple, list)) else value

def module_stencil(original):
    def run(self, x):
        if (self.groups == 6144 and self.padding_mode == "zeros"
                and is_stencil(x, self.weight, first_axis(self.stride), first_axis(self.padding),
                               first_axis(self.dilation), self.groups)):
            return stencil(x, self.weight, self.bias)
        return original(self, x)
    return run

module.execute = module_stencil(base_execute)
module.forward = module_stencil(base_forward)
