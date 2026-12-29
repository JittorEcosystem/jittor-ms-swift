"""Compare both captured responses with the unchanged Swift assertion offline."""
import ast
import hashlib
import json
import sys
from pathlib import Path

source, native, candidate = map(Path, sys.argv[1:])
assert hashlib.sha256(source.read_bytes()).hexdigest() == 'd4ec570b932924562b780308b126e366fad5340c9887d9cdfb49f0b85f72913f'
node, = [f for f in ast.parse(source.read_bytes()).body if isinstance(f, ast.FunctionDef)
         and f.name == 'test_minicpmv_2_5']
check, = [f.test for f in node.body if isinstance(f, ast.Assert)]
assert isinstance(check, ast.Compare) and isinstance(check.ops[0], ast.Eq)
assert len(check.ops) == 1 and isinstance(check.left, ast.Name) and check.left.id == 'response'
expected = ast.literal_eval(check.comparators[0])
assert isinstance(expected, str) and expected
for path in (native, candidate):
    actual = json.loads((path / 'l2-response.json').read_bytes())
    print(path.name, 'response_matches', actual == expected, 'length', len(actual))
    assert actual == expected
