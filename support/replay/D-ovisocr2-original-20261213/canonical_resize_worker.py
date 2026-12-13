"""Run the real TorchVision CPU tensor resize for the private GOT-OCR shim."""

import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.functional import InterpolationMode
from torchvision.transforms.v2.functional import resize


def main() -> None:
    source, target, height, width, mode = sys.argv[1:]
    assert not hasattr(torch, "_torch_compat_install_context")
    assert torch.__version__ == "2.13.0+cu130", torch.__version__
    assert torch.version.git_version == "cf30153c4c131c8164ee7798e5022d810682e2cb"
    assert torch.cuda.device_count() == 0, "Canonical preprocessing is CPU only"

    image = np.load(source, allow_pickle=False)
    assert image.ndim == 4 and image.dtype == np.uint8
    interpolation = {
        'bicubic': InterpolationMode.BICUBIC,
        'bilinear': InterpolationMode.BILINEAR,
    }[mode]
    with torch.no_grad():
        result = resize(
            torch.from_numpy(image),
            [int(height), int(width)],
            interpolation=interpolation,
            antialias=True,
        )
    assert result.dtype == torch.uint8
    output = result.contiguous().numpy()
    np.save(target, output, allow_pickle=False)
    evidence = os.environ.get("D_GOT_CANONICAL_RESIZE_EVIDENCE")
    if evidence:
        dest=Path(evidence);dest.mkdir(parents=True,exist_ok=True)
        sha=hashlib.sha256(image.tobytes()).hexdigest()
        (dest/(sha+".json")).write_text(json.dumps(dict(
            GPU_used=0,torch_version=torch.__version__,torch_git=torch.version.git_version,
            mode=mode,antialias=True,input_shape=list(image.shape),output_shape=list(output.shape),
            input_values_sha256=sha,output_values_sha256=hashlib.sha256(output.tobytes()).hexdigest(),
            official_acceptance_credit=False),indent=2)+"\n")



if __name__ == '__main__':
    main()
