"""Compare timings only when backend identities and complete inputs match."""
import argparse
import json
import math
import statistics
from pathlib import Path

def compare(oracle,candidate):
    if oracle.get('backend')!='torch' or candidate.get('backend')!='jittor':raise ValueError('Need independent Torch and Jittor reports')
    fields=('kind','task','seed','batch','max_length','warmup','iterations','device','platform_family','hardware','recipe_versions','upstream_commit','upstream_source_sha256','model_files_sha256','dataset_sha256','initial_parameter_hashes')
    if any(oracle.get(key)!=candidate.get(key) or oracle.get(key) is None for key in fields):raise ValueError('Unmatched source, shape, hardware, parameters or inputs')
    if candidate.get('fallback_before') is None or candidate.get('fallback_after')!=candidate['fallback_before']:raise ValueError('Candidate fallback evidence invalid')
    if not oracle.get('updated_parameters') or not candidate.get('updated_parameters'):raise ValueError('No actual optimizer update')
    for record in (oracle, candidate):
        iterations, warmup = record.get('iterations'), record.get('warmup')
        if type(iterations) is not int or iterations <= 0 or type(warmup) is not int or warmup <= 0:
            raise ValueError('Invalid step counts')
        timings = record.get('seconds', [])
        if len(timings) != iterations or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in timings):
            raise ValueError('Invalid measured timings')
        median = record.get('median_seconds')
        if type(median) not in (int, float) or not math.isfinite(median) or median != statistics.median(timings):
            raise ValueError('Invalid timing median')
        if record.get('optimizer_steps') != list(range(1, warmup + iterations + 1)):
            raise ValueError('Incomplete optimizer steps')
        if record.get('upstream_source_after_sha256') != record['upstream_source_sha256']:
            raise ValueError('Upstream changed during benchmark')
    return {'jittor_over_torch':candidate['median_seconds']/oracle['median_seconds'],'interpretation':'Matched timing comparison, not numerical correctness or a production performance claim.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--oracle',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);a=p.parse_args()
    print(json.dumps(compare(json.loads(a.oracle.read_text()),json.loads(a.candidate.read_text())),indent=2))
if __name__=='__main__':main()
