"""Verify pinned official inputs and regenerate registry/function discovery."""
import argparse
import hashlib
import json
from pathlib import Path
from _registry import extract
ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=ROOT/'upstream/snapshot'
LIBRARY='ms-swift'

def inventory(root, ignore_bytecode=False):
    if root.is_symlink():raise ValueError('Symlink source root')
    result={}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():raise ValueError('Symlink source: '+str(path))
        if not path.is_file():continue
        if ignore_bytecode and path.parent.name=='__pycache__' and path.suffix=='.pyc' and (path.parent.parent/(path.name.split('.')[0]+'.py')).is_file():continue
        result[path.relative_to(root).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    return result

def check(root=SNAPSHOT, lock=None):
    lock=lock or json.loads((ROOT/'upstream/lock.json').read_text())
    if not lock.get('files_sha256') or inventory(root)!=lock['files_sha256']:
        raise ValueError('Upstream snapshot differs: changed, missing or unexpected files')
    return lock

def catalog(root=SNAPSHOT):
    lock=check(root);paths=json.loads((root/'source-tree.json').read_text())
    return {'schema_version':1,'commit':lock['commit'],'interpretation':'Registry axes describe declarations, not numerical support. Axes must never be summed into a support percentage.',
            'axes':extract(root/'source',paths),
            'official_test_files':[p for p in paths if p.startswith('tests/') and Path(p).name.startswith('test') and p.endswith('.py')],
            'api_modules':[p for p in paths if p.startswith('swift/') and p.endswith('.py')],
            'guides_examples':[p for p in paths if p.startswith(('docs/','examples/')) and p.endswith(('.md','.rst','.py','.sh','.yaml'))]}

def expected_payload():
    lock=check();prefix='source/swift/'
    return {path[len(prefix):]:digest for path,digest in lock['files_sha256'].items() if path.startswith(prefix)}

def verify_installed(origin):
    expected=expected_payload();actual=inventory(Path(origin),ignore_bytecode=True)
    if not expected or actual!=expected:raise ValueError('Installed Swift payload differs from pinned source (changed/added/deleted file)')
    return actual

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write-catalog',action='store_true');a=p.parse_args()
    result=catalog();path=ROOT/'support/upstream-catalog.json'
    if a.write_catalog:path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    elif not path.is_file() or json.loads(path.read_text())!=result:raise ValueError('Stale registry catalog: run --write-catalog')
    print('Verified official snapshot and registry catalog')
if __name__=='__main__':main()
