# InternVL3.5-HF PIL factory placement repair

The fixed ff512877 official node `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf` remains unaccepted. Step258957.5 retains the original image,dtype,configuration,128-token limit and final SDK/HF text-equality assertion: one failure,zero errors/skips,zero fallbacks. No level or complete-node count increases.

The no-model diagnostic258929.1 found SDK FP32 processor output already on CUDA,max error0.1394335; the BF16 chain had max error0.140625,while direct HF inputs matched bitwise. “CPU” in old case names denotes intended stages; actual residency is cuda:0. Candidate PIL conversion bypassed Torch factory defaults through direct Jittor allocation. The fixed Native implementation uses torch.as_tensor. Only allocation is changed; deep copy,dtype,channel order and resize arithmetic remain intact.

| Stage | Actual Step | Result and boundary |
|---|---|---|
| Before PIL contract | 258957.1 | Six of twelve pass; six default-CPU placement cases fail. |
| Independent Native / repaired | 258957.2 / 258957.3 | Twelve pass each,covering RGB/L/RGBA/F/I/1 images,Torch default CPU/CUDA,dtype,pixels and tested independent storage. Torch factory defaults hold with the Jittor CUDA backend enabled. |
| Original SDK/HF five-patch inputs | 258957.4 | All five routes match saved actual Native inputs bitwise,max error0; correct CPU FP32/BF16 and final CUDA BF16 placement,zero fallbacks,no model loaded. |
| Official original | 258957.5 | Final text equality still fails; complete acceptance is not granted. |

Earlier candidate258898.2 did not reproduce its saved sampler entry bitwise,so that observation receives no causal vision-boundary credit. The failure remains retained. This batch proves the PIL/input repair,not a remaining model-operator root cause. Metadata for753 parameters is rechecked; actual-value bridge258387.4 is reused without another value check.

Tree57bd6913/C617 remains a private integration snapshot,not a certified default installation. All61 archive files/13976630bytes were individually SHA256-verified; raw evidence remains outside the repository. See [structured evidence](b-hf-pil-factory-stages-20261212.json) and [earlier AA stages](b-hf-antialias-stages-20261212.en.md).
