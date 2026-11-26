import torch

x = torch.arange(50, device="cuda:0", dtype=torch.float32).view(50, 1).expand(50, 1280)
actual = torch.nn.AvgPool1d(2, stride=2)(x.transpose(0, 1)).transpose(0, 1)
expected = (torch.arange(25, device="cuda:0", dtype=torch.float32) * 2 + .5).view(25, 1).expand(25, 1280)
assert actual.is_cuda and tuple(actual.shape) == (25, 1280)
torch.testing.assert_close(actual, expected, atol=0, rtol=0)
print("Omni unbatched audio pool axis passed on CUDA", flush=True)
