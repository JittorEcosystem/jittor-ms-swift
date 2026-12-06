"""Preserve the device and values of Ovis2 vision-window indices."""
import torch

unique_consecutive = torch.unique_consecutive

def unique_window_lengths(values, *args, **kwargs):
    if (not args and not kwargs and values.is_cuda and values.ndim == 1
            and values.dtype in (torch.int32, torch.int64)):
        return unique_consecutive(values.cpu()).to(values.device)
    return unique_consecutive(values, *args, **kwargs)

torch.unique_consecutive = unique_window_lengths

from swift.model.models.qwen import Ovis2_5Loader

load_ovis_model = Ovis2_5Loader.get_model

def load_with_bounded_vision(self, *args, **kwargs):
    model = load_ovis_model(self, *args, **kwargs)
    visual = model.visual_tokenizer
    original = visual.forward
    reported = False

    def forward(pixel_values, grid_thws):
        nonlocal reported
        if (grid_thws is None or len(grid_thws) <= 1
                or any(p.requires_grad for p in visual.parameters())):
            return original(pixel_values, grid_thws)
        sizes = [int(t) * int(h) * int(w) for t, h, w in grid_thws.cpu().tolist()]
        assert sum(sizes) == pixel_values.shape[0]
        results = []
        start = 0
        with torch.no_grad():
            for i, size in enumerate(sizes):
                result = original(pixel_values[start:start + size], grid_thws[i:i + 1])
                result.sync()
                results.append(result)
                start += size
            result = torch.cat(results, dim=0)
            result.sync()
        if not reported:
            print("OVIS_FROZEN_VISION_CHUNKS", len(sizes), sum(sizes), flush=True)
            reported = True
        return result

    visual.forward = forward
    return model

Ovis2_5Loader.get_model = load_with_bounded_vision

if not hasattr(torch.Tensor, "layout"):
    torch.Tensor.layout = property(lambda value: torch.strided)

zeros = torch.zeros

def zeros_with_size(*shape, size=None, **kwargs):
    if size is not None:
        if shape:
            raise TypeError("zeros received size both positionally and by keyword")
        shape = (size,)
    return zeros(*shape, **kwargs)

torch.zeros = zeros_with_size
