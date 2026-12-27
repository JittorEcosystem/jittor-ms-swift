"""Patch only the pinned LMDeploy 0.7.1 Qwen-VL conversion in an isolated copy."""
import hashlib
from pathlib import Path
import sys

path=Path(sys.argv[1])/'lmdeploy/turbomind/deploy/source_model/qwen.py'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='2ba264cfbbf10ef0bed174d459162b4ede6a928443e6fc8a14bc6bf8e882212d'
line="            inter_size = config['intermediate_size']"
source=path.read_text()
assert source.count(line)==1
replacement=line+"""
            # Qwen-VL stores the sum of the two gated projections, not their individual width.
            if config.get('visual') and config.get('architectures') == ['QWenLMHeadModel']:
                if (num_layer, hidden_units, inter_size) != (32, 4096, 22016):
                    raise ValueError('Unexpected Qwen-VL dimensions')
                inter_size //= 2"""
result=source.replace(line,replacement)
compile(result,str(path),'exec')
path.write_text(result)
