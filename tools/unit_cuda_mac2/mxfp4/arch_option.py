"""Mirror Triton's null arch handling without discarding explicit options."""
import functools
import inspect

def options(kernel, kwargs):
    fn = getattr(kernel, 'fn', kernel)
    if kwargs.get('arch', False) is not None or 'arch' in inspect.signature(fn).parameters:
        return kwargs
    return {k: v for k, v in kwargs.items() if k != 'arch'}

def install():
    from jittor.compat.triton import backend
    original = backend._run
    @functools.wraps(original)
    def launch(jitfn, args, kwargs, grid):
        return original(jitfn, args, options(jitfn, kwargs), grid)
    backend._run = launch
