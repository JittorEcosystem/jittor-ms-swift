"""Run selected unchanged official tests with explicit backend/device evidence."""
import argparse
import hashlib
import json
from pathlib import Path

# Keep the same module objects exposed to callers that configure the launcher.
import subprocess as subprocess
import sys as sys
import tempfile as tempfile

from upstream_inventory import ROOT, SNAPSHOT, check
from worker_process import run_worker
from test_materializer import verify_materialized_assets, check_sources
import asset_access
import generated_outputs
from upstream_launch import Launch
from upstream_receipts import interactive_input as interactive_input, publish, summarize
from upstream_worker import WorkerOptions, has_real_pass as has_real_pass, run
from upstream_worker import run_interactive_pytest as run_interactive_pytest


def selection(suite, node, all_official=False):
    suites = json.loads((ROOT / 'support/upstream-suites.json').read_text())['suites']
    if all_official:
        from upstream_inventory import catalog
        nodes = catalog()['official_test_files']
    else:
        nodes = suites[suite]['nodes'] if suite else node
    if not nodes:
        raise ValueError('Choose --suite or at least one --node')
    prefix = check()['test_directory'] + '/'
    for value in nodes:
        file = value.split('::')[0]
        if not file.startswith(prefix) or '..' in Path(file).parts or not (SNAPSHOT / file).is_file():
            raise ValueError('Only contained official test nodes are accepted: ' + value)
    return nodes


def seed_value(value):
    value = int(value)
    if not 0 <= value < 2**32:
        raise argparse.ArgumentTypeError('seed must fit PYTHONHASHSEED and NumPy: 0 through 2**32-1')
    return value

def measurement_sources(binding):
    """Measure the actual workflow; Native null integration has no payload."""
    result = {}
    if isinstance(binding, dict):
        from unit_integration import source_inventory, SOURCE as integration_tool
        integration = binding['declaration']['integration']
        if integration is not None:
            result.update(source_inventory(integration))
        elif binding.get('integration_source_sha256') != {}:
            raise ValueError('Native selection has a nonempty integration inventory')
        result[integration_tool] = hashlib.sha256((ROOT/integration_tool).read_bytes()).hexdigest()
    paths = (
        'tools/upstream_launch.py', 'tools/upstream_receipts.py', 'tools/upstream_worker.py',
        'tools/runtime_context.py', 'tools/runtime_projection.py', 'tools/device_runtime.py',
        'tools/unit_evidence.py', 'tools/unit_recipe.py', 'tools/worker_process.py',
        'tools/posix_worker.py', 'tools/test_materializer.py', *asset_access.ASSET_SOURCES,
        'tools/generated_outputs.py', 'tools/processor_inputs.py', 'support/processor-input-profiles.json',
        'tools/unit_profiles.py', 'support/unit-profiles.json',
        'tools/argument_inputs.py', 'support/argument-input-profiles.json',
    )
    for source in (Path(__file__), *(ROOT / path for path in paths)):
        result[source.relative_to(ROOT).as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
    return result


def execute(backend, device, evidence, nodes, collect_only=False, default_device=False, seed=0,
            allow_network_assets=False, asset_manifest=None, profile=None, argument_state=None,
            working_directory_inputs=None, sealed_input_manifest=None, test_frames_only=False, lifecycle_only=False,
            stdin_input=None):
    if Path(evidence).is_symlink():
        raise ValueError('Evidence must be a new external file')
    options = WorkerOptions(
        backend, device, nodes, collect_only, default_device, seed, allow_network_assets, asset_manifest,
        profile, str(Path(argument_state).resolve()) if argument_state is not None else None,
        working_directory_inputs, sealed_input_manifest, test_frames_only, lifecycle_only, stdin_input)
    return run(options, Path(evidence).resolve(), check=check, verify_assets=verify_materialized_assets,
               measure=measurement_sources, check_sources=check_sources)


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['jittor', 'torch'], required=True)
    p.add_argument('--device', choices=['cpu', 'cuda', 'ascend'], default='cpu')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--suite', choices=list(json.loads((ROOT / 'support/upstream-suites.json').read_text())['suites']))
    group.add_argument('--node', action='append', help='Official relative file or pytest node id; repeatable')
    group.add_argument('--all-official-tests', action='store_true', help='All pinned official test files; never a selected-suite substitute')
    p.add_argument('--profile', help='Reviewed companion profile; complete allowed files only')
    p.add_argument('--collect-only', action='store_true', help='Record collection without claiming test execution')
    p.add_argument('--default-device', action='store_true', help='Explicitly configure Torch default factories on the target device; explicit CPU inputs remain CPU')
    p.add_argument('--seed', type=seed_value, default=0)
    p.add_argument('--timeout', type=int, default=1800, help='Worker wall-clock limit in seconds; timeout remains failure evidence')
    trace = p.add_mutually_exclusive_group()
    trace.add_argument('--test-frame-trace', action='store_true',
                       help='Trace tensor observations in the original test frames only, with no device qualification')
    trace.add_argument('--lifecycle-trace', action='store_true',
                       help='Record pytest and process lifecycle evidence with no tensor profiling or device qualification')
    p.add_argument('--allow-network-assets', action='store_true', help='Explicitly permit live SDK Hub metadata and input downloads; requires an external manifest')
    p.add_argument('--asset-manifest', type=Path, help='External schema1 cache/input identity manifest required in network mode')
    p.add_argument('--sealed-input-manifest', type=Path,
                   help='External schema1 model snapshots or verified local aliases for offline literal-ID inputs')
    p.add_argument('--working-directory', type=Path,
                   help='Use an existing external directory bound either as a live manifest cache root or as the exact original-ID copies in an offline sealed model manifest')
    p.add_argument('--argument-state', type=Path, help='Reviewed genuine SDK argument-only state for the complete Native Megatron smoke file; contains no weights')
    p.add_argument('--stdin-file', type=Path,
                   help='External UTF-8 interactive input for one explicitly selected file or node collecting one test')
    p.add_argument('--output', type=Path, required=True, help='New external evidence JSON; never overwritten')
    args = p.parse_args()
    if args.timeout <= 0:
        p.error('--timeout must be positive')
    if bool(args.allow_network_assets) != bool(args.asset_manifest):
        p.error('--allow-network-assets and --asset-manifest must be used together')
    if args.sealed_input_manifest is not None and (args.allow_network_assets or args.asset_manifest):
        p.error('--sealed-input-manifest is offline-only and cannot be combined with live asset access')
    if args.sealed_input_manifest is not None and args.working_directory is None:
        p.error('--sealed-input-manifest requires --working-directory with original model-ID directories')
    if args.argument_state is not None and args.collect_only:
        p.error('--argument-state requires original constructor execution, not collection')
    nodes = selection(args.suite, args.node, args.all_official_tests)
    if args.stdin_file is not None and (args.collect_only or not args.node or len(nodes) != 1):
        p.error('--stdin-file requires one explicit file or test node and execution')
    if args.output.is_symlink() or args.output.exists() or ROOT == args.output.resolve() or ROOT in args.output.resolve().parents:
        p.error('Output must be a new file outside the repository')
    worker_output = args.output.resolve().with_suffix('.worker.json')
    if worker_output.is_symlink() or worker_output.exists():
        p.error('Worker receipt already exists; choose a new output prefix')
    retained_outputs = args.output.resolve().with_suffix('.outputs')
    if generated_outputs.expected_outputs(nodes) and (retained_outputs.is_symlink() or retained_outputs.exists() or retained_outputs == args.output.resolve()):
        p.error('Generated diagnostic directory already exists; choose a new output prefix')
    if args.suite:
        suite = json.loads((ROOT / 'support/upstream-suites.json').read_text())['suites'][args.suite]
        if args.device != suite['device']:
            p.error('Selected suite requires its declared device; use explicit --node for another reviewed placement')
    return args, nodes, worker_output, retained_outputs


def main():
    launch = Launch(*_parse_args())
    launch.perform(run_worker, verify_materialized_assets)
    record = summarize(launch)
    publish(launch.args.output, record)
    return record['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
