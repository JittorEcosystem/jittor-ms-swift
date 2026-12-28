import json,sys,hashlib,numpy as np
from pathlib import Path
from synthesis import generate
w=Path(sys.argv[1])
cfg=json.loads(w.read_text())
assert cfg['thinker_config']['text_config']['hidden_size']==3584
allvals=generate(cfg)
assert len(allvals)==273
np.savez_compressed('generated.npz',**allvals)
print(hashlib.sha256(Path('generated.npz').read_bytes()).hexdigest())
