# Muon / MuonClip CUDA representative configurations

Qwen2-0.5B FP32公开muon全参SFT三步、fallback0、290张量更新；独立原生CPU/候选CUDA固定梯度最大差0.00019410253（容差0.002）。

Qwen2-0.5B FP32公开muonclip全参SFT三步、fallback0、290张量更新；独立原生CPU/候选CUDA固定梯度最大差3.176555e-05（容差0.002）。专属QK裁剪分支命中144次。

原生CPU固定梯度与候选CUDA独立比较；实际训练源码8c4f5a2，交付脚本884556f。原154397/154415收尾检查FAILED保留，154414/154432按dtype转换复核相同checkpoint通过，无重训。

Native CPU fixed-gradient references and candidate CUDA updates are compared independently. Training source:8c4f5a2; delivered scripts:884556f. Original154397/154415 post-check failures are retained;154414/154432 audit the same checkpoints after dtype conversion, without retraining. Full training parity, convergence and quality are not claimed. See CUDA-30-optimizer-receipt.json for exact pins and evidence hashes.
