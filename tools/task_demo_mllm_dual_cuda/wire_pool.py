"""Use an equivalent out-of-place transpose for a fresh pooling result."""
import hashlib
import sys
from pathlib import Path

path = Path(sys.argv[1])
source = path.read_bytes()
assert hashlib.sha256(source).hexdigest() == "ef5ee6a9299dd2704725715073a4cbeb7946b4a14de6e3be0f42a59c51f013e3"
original = b"self.avg_pooler(each_audio_states.transpose(0, 1)).transpose_(0, 1)"
fixed = b"self.avg_pooler(each_audio_states.transpose(0, 1)).transpose(0, 1)"
assert source.count(original) == 1
path.write_bytes(source.replace(original, fixed))
