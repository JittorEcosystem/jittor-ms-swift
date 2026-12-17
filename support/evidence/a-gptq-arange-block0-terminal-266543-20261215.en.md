# Group A GPTQ: real block0 replay after the arange fix

Step266543.0 completed0:0 on qh04, one RTX4090,11m34s. All108 raw files/13873163bytes were independently verified by size/SHA. The frozen C9 baseline plus the three published arange files matches source06e77be; original inputs,float16 and default SDPA remain unchanged.

The original full last-vector SHA remains strictly9c9da5bea318ce71ea2b350dbb04d2a78432b22978bc306c35b5a24f53c4a17b. One original full forward is used only as an observer-fidelity gate. Every real-engine block0 boundary replays byte-exactly. Reusing Native264143.0,all40 cross-backend boundaries are byte-identical; Native GPU execution was not repeated. position_ids/cache_position now satisfy the original int64 contract with values0–29; no assertion was relaxed.

The actual33 block0 fields,seven QuantLinear flags,registered identity before/after,and loaded core/jit_utils ELF hashes are now recorded. This establishes cold-cache identity,not portable cache reuse. Peak allocated2151717376bytes/reserved2311061504bytes including loading are scheduling data only,not L4. No model download/checkpoint;zero fallback.

Old264055.0 remains FAILED. Original full-model L2 failures remain open;official counts stay GPU43 complete/65 remaining,CPU14 of22 complete. Next is only the missing Candidate side of the existing38-stage plan,reusing Native264168.0,and requiring same-side byte-exact repeats before comparing the first differing layer.[Independent audit](a-gptq-arange-block0-terminal-266543-20261215.json).
