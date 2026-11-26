from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
old = "self.avg_pooler(each_audio_states.transpose(0, 1)).transpose_(0, 1)"
new = "self.avg_pooler(each_audio_states.transpose(0, 1)).transpose(0, 1)"
assert source.count(old) == 1
path.write_text(source.replace(old, new))
