# Group A GPTQ: every actual trace passes fidelity

266800.0 used one RTX4090 on qh04,Step12m15s,COMPLETED0:0.All143raw files/19580295bytes independently passed size/SHA checks.The14216612byte archive hashes to779c802788b16522fbd32271e7eae553405fcefc2c8f8d7c6d95fb55a64c6648.GPU UUID and loaded core/jit_utils ELF identities are in the receipt.

Defaultauto_graph_replay1 is preserved:two external model calls produce three Python traces.All38 first arrays and76 subsequent actual-trace arrays independently match bytewise;both whole vectors strictly reproduce the old9c9 SHA.Only the task observer changed,not production mathematics,inputs,float16,SDPA or tolerances.Old266615.0 remains FAILED.

Reuse Native264168.0's38-stage double reference without new Native GPU calls.Embedding/block0 match.The first mismatch is block1,the second decoder block:733of61440FP16 elements,max absolute difference0.001953125.This locates a layer,not an incorrect operator;it grants no whole-modelL2/L4 and preserves original numerical failures.

OriginalL1 is not rerun;no model downloads/checkpoints.Source is frozenC9 plus the three validated arange files,equivalent to published06e77be.cuda integration remains uncertified,as documented inPR13.Official counts remain GPU43complete/65remaining,CPU14of22complete;the goal is unfinished.

The33 original block1 checkpoint fields and common block0 output are frozen.Further operator localization requires each real-engine leaf to reproduce its own full-stage output before cross comparison.No speculative RMSNorm/Matmul repair is inferred from a layer difference.[Independent raw and layer audit](a-gptq-all-trace-terminal-266800-20261215.json).

Retain the resource estimation error:reported peak allocated10442053632bytes(9.73GiB)contradicts the previous3GiB estimate based on a single whole forward plus leaf replay.That measurement did not cover this repeated whole-model capture entry;retention contributions were not separately measured and a complete NVML peak was not obtained.Initial NVML free memory was24080MiB;no OOM.Future equivalent full-trace entries use this observation and require at least14GiB free,without reusing the old3GiB bound.Scheduling evidence only,no L4,no rerun of passed stages solely for bookkeeping.
