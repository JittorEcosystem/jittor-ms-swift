"""Use Qwen-VL's canonical numbered pictures for bare leading image placeholders."""
from pathlib import Path
import hashlib
import sys
p=Path(sys.argv[1])/'lmdeploy/vl/model/qwen.py'
s=p.read_text()
baseline=s.replace('from transformers.modeling_utils import no_init_weights\n        with init_empty_weights(), no_init_weights():','with init_empty_weights():')
assert hashlib.sha256(baseline.encode()).hexdigest()=='fc671685d4d2e3ad96cf04b307b12cf856c85e2fbf317c56dbc4ece01b709f97'
start=s.index('            if IMAGE_TOKEN in prompt:')
end=s.index('            prompt_messages.append',start)
text=r"""            bare = (IMAGE_TOKEN + '\n') * n_images
            if n_images and (IMAGE_TOKEN not in prompt or
                             (prompt.startswith(bare) and prompt.count(IMAGE_TOKEN) == n_images)):
                body = prompt[len(bare):] if prompt.startswith(bare) else prompt
                prefix = ''.join(f'Picture {i + 1}: {IMAGE_TOKEN}\n' for i in range(n_images))
                prompt = prefix + body
"""
updated=s[:start]+text+s[end:]
compile(updated,str(p),'exec')
p.write_text(updated)
