# Representative CUDA LoRA fresh-process continuation check

CUDA-05 only. This does not establish the fixed FULL SFT protocol, whole LoRA
directory, or any other configuration as supported.

The probe reuses the established tiny Llama constructor, backend import,
framework VCS/RECORD validation and installed upstream source guards. It follows
the pinned official `tests/train/test_resume_from_checkpoint.py` via public
SwiftSft, SftArguments.resume_from_checkpoint and the registered Seq2SeqTrainer.
Callbacks observe states and request a stop; they do not replace training,
optimizer, checkpoint saving or restoring.

Configuration: hidden=32, intermediate=64, one layer, four attention heads, two
KV heads, vocab=64; FP32; q_proj/v_proj rank-4 alpha-8 dropout-0 LoRA (four A/B
parameters); AdamW lr=.001, weight_decay=0; linear schedule, no warmup/clipping;
batch=1, three updates, seed/data_seed=0; six fixed records, no shuffle, save
every step. Both backends load one explicit initial adapter fixture with B=0;
zero first-step A gradients are valid. Initial checkpoint construction runs only
inside the CUDA compute allocation and is not CPU backend acceptance.

For each backend, separate processes run three continuous steps, stop after two
steps with max_steps still three, and resume step three from checkpoint-2.
Keeping max_steps=3 preserves the scheduler trajectory. Measurements include all
parameters, every parameter gradient including None/zero masks, logits/loss,
complete optimizer/scheduler state, Python/NumPy/CPU/CUDA RNG, and actual inputs
to verify the data cursor. The resumed process deliberately perturbs all four
RNG streams in the public on_train_begin callback before Trainer restores the
checkpoint RNG ahead of the first forward, preventing a false pass from equal
seeds and dropout-free training. Within-backend continuation requires exact equality.
Independent native Torch vs Jittor comparisons use predeclared atol=3e-4 and
rtol=3e-3, exact integer inputs and zero-gradient masks; RNG encodings are not
compared across implementations. Frozen parameters must remain unchanged and
all four adapter parameters must change by the end. Six checkpoint files are
required, including optimizer, scheduler, RNG and Trainer state.

Run `resume_probe.py prepare --backend torch --state "$STATE"` once. Then invoke
`resume_probe.py ACTION --backend BACKEND --state "$STATE"` in fresh processes,
with ACTION continuous/split/resume, first under independent native Torch then
under the isolated Jittor environment. Finally run `compare_resume.py "$STATE"`.
All tensor/model execution requires a Slurm CUDA compute node. Use independent
caches and an external STATE directory. Full observations are retained in
measurement.json/.npz and the verdict in comparison.json. Failed execution must
be reported at its actual stage; having a probe does not establish support.
The cross-runtime comparator accepts only known serialization metadata differences:
Torch AdamW's fixed `decoupled_weight_decay=true` flag (the Jittor AdamW class
embodies that algorithm and omits the flag), and default-false Transformers
scheduler fields omitted by the other implementation. Parameter groups and
numeric scheduler state remain compared field by field.
