pip() {
  command pip "$@" || return
  if [[ "$#" == 2 && "$1" == install && "$2" == 'transformers==4.48.*' ]]; then
    python - "$PIP_TARGET/transformers/trainer.py" <<'AUDIO_TRAINER'
from pathlib import Path
import hashlib
import sys

path = Path(sys.argv[1])
original = path.read_bytes()
assert hashlib.sha256(original).hexdigest() == 'c0cb1a6b002b0976197c0fbb7d8dcc460993b9dd5eb9ceb816dd1ec3702d8ede'
source = original.decode()
changes = {
    '            remainder = num_examples % args.gradient_accumulation_steps':
        '            remaining_steps_in_epoch = steps_in_epoch - steps_skipped\n'
        '            remainder = remaining_steps_in_epoch % args.gradient_accumulation_steps',
    '            total_updates = steps_in_epoch // args.gradient_accumulation_steps + 1':
        '            total_updates = (remaining_steps_in_epoch + args.gradient_accumulation_steps - 1) // args.gradient_accumulation_steps',
    'or (step + 1) == steps_in_epoch':
        'or (step + 1) == remaining_steps_in_epoch',
}
for before, after in changes.items():
    assert source.count(before) == 1
    source = source.replace(before, after, 1)
compile(source, str(path), 'exec')
path.write_text(source)
print('Audio Trainer 4.48.3 resume patch SHA-256:', hashlib.sha256(path.read_bytes()).hexdigest())
AUDIO_TRAINER
  fi
}
export -f pip
