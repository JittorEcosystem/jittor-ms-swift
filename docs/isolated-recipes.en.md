# Isolated installation and version checks

The root project keeps the public defaults. Development projects combine the [version declarations](../jittor_ms_swift/_recipes.py) and [source selection](../tools/materialize_recipe.py). Use Python 3.11 for the generator. Create each project outside the checkout and use a fresh prefix. This example uses verified local VL inputs.

```sh
python tools/materialize_recipe.py --profile cpu-vllm029 --backend jittor \
    --core "$CORE_REPO" --swift "$SWIFT_ARCHIVE" --vllm-wheel "$CPU_WHEEL" --output "$STATE/project"
python -m pip install --dry-run --report "$STATE/plan.json" "$STATE/project"
python -m pip install --report "$STATE/installed.json" "$STATE/project"
python -m pip check
python -I -c 'import jittor_ms_swift as sdk; print(sdk.__version__, sdk.check_versions())'
```

Use the same CPU wheel sources and constraints for both resolver runs. If the index lacks the selected CPU builds, supply the verified wheel directory to both commands. Compare both reports, installed `direct_url.json` records, versions and payloads. Generated directories contain local URLs and must stay private. For the default profile, `--core` and `--swift` accept copies of the pinned public archives, with digest checks. Otherwise the generator uses the public URLs.

| Profile | Source and scope |
|---|---|
| `default` | Same companions as the root project, with separate public Core and Swift archive digests |
| `cpu-quick-teacher-math`, `cpu-quick-teacher-math-extended`, `cpu-structbert-base3`, `cpu-audio-awq` | Supply a Git repository with the pinned private commit using `--swift`. Audio also requires `--autoawq`. The math profiles have distinct CPU builds and companions |
| `cpu-liger`, `npu-gkd`, `npu-ocr451`, `npu-moe54` | Each uses a separate historical Core revision and the public Swift archive |
| `npu-ocr446`, `npu-caption451` | Only the original Native dependency projects are available |
| `cpu-vllm017-processor`, `cpu-vllm019-processor`, `cpu-vllm029` | Pass the pinned `--vllm-wheel`. The first two empty builds are processor-only. The last profile uses the original CPU wheel |
| `cpu-bert-gptq7`, `cpu-reward-internlm2-gptq7` | Existing runtime checks only. Core provenance must be provided separately |

For a private candidate, point `--core` at a Git repository containing its pinned commit. Use `--backend native` without Core for a dependency-only project. The independent modern processor profile retains the [unit manifest](../support/unit-profiles.json) and its separate provenance checks.

`check_versions()` selects the profile from the installed project version and checks physical Torch distributions separately from any required compatibility namespace. An explicit conflicting profile fails. This verifies versions only. Source, real device, numerical and matched-pair validation remain separate. Use a new profile with explicit provenance to change Core or upgrade companions.

## Distribution contents

The wheel contains the SDK and its distribution metadata. The SDK source archive can rebuild the wheel independently. It includes recipe generation, package checks, the explicit AWQ guide and standalone contract tests. From its extracted root, run `python -m pytest tests` and, after building, `python tools/check_package.py --artifacts dist`.

Use the full checkout at the matching commit for acceptance tools, frozen upstream sources, training protocols, independent processor recipes, examples and historical receipt indexes. Access external evidence through an authorized directory. Keep raw logs and local installation paths out of release archives.
