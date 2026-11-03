# Local HW dashboard frontend

This directory tracks the existing private board's HTML, CSS and JavaScript. It retains the CUDA board layout and adds direct-reuse scope, filtering and CSV fields. The authoritative reuse plan is `support/ascend-direct-reuse.json`.

Update an existing board:

```bash
python tools/hw-dashboard/prepare.py /absolute/path/to/existing/hw-adaptation-board
```

The command copies only the three frontend files and reuse plan, preserving the existing private audit data, evidence archive and server. Reload the original local page. The frontend requires the existing `/data/audit.json`, `/data/delivery.json`, `/api/evidence` and `/api/status` routes. Unavailable routes produce errors or unknown state, not device acceptance. Server inventories, raw history, network configuration and the live SSH backend are not packaged here or published to an external website.

Direct reuse is separate from historical completion status. Nineteen tasks have explicit bindings to eight bounded groups; Ollama has a separate export-flow entry. These remove duplicate implementation work for the same configuration without changing the formal support matrix. Provisional history counts and the 646 unavailable original entries remain visible.
