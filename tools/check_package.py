"""Validate the inert integration package and wheel/sdist boundaries."""
import argparse
import json
from pathlib import Path
import tarfile
import tomllib
import zipfile
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path);a=p.parse_args()
    config=tomllib.loads((ROOT/'pyproject.toml').read_text());compat=json.loads((ROOT/'compatibility.json').read_text())
    assert config['project']['name']==compat['package']=='jittor-ms-swift'
    assert config['project']['version']==compat['version']
    assert not config['project'].get('entry-points'),'No placeholder patch entry point is permitted'
    assert compat['private_adapter_required'] is False
    if a.artifacts:
        wheels=list(a.artifacts.glob('*.whl'));sdists=list(a.artifacts.glob('*.tar.gz'));assert len(wheels)==len(sdists)==1
        expected={p.relative_to(ROOT).as_posix() for p in (ROOT/'jittor_ms_swift').rglob('*.py')}
        with zipfile.ZipFile(wheels[0]) as archive:assert {name for name in archive.namelist() if name.endswith('.py')}==expected
        with tarfile.open(sdists[0]) as archive:
            names={name.split('/',1)[1] for name in archive.getnames() if '/' in name}
            for folder in ('tests','tools','docs','support','examples','upstream'):
                for path in (ROOT/folder).rglob('*'):
                    if path.is_file() and '__pycache__' not in path.parts:assert path.relative_to(ROOT).as_posix() in names,path
    print('Inert package, no-patch ownership and artifact contents verified')
if __name__=='__main__':main()
