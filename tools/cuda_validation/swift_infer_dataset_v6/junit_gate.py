"""Fail closed on a missing, skipped, or different pytest node."""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


EXPECTED = 'test_public_swift_infer_stream_two_local_dataset_rows_cuda'


def check(path):
    root = ET.parse(path).getroot()
    cases = list(root.iter('testcase'))
    assert len(cases) == 1 and cases[0].attrib['name'] == EXPECTED
    assert not any(cases[0].find(tag) is not None for tag in ('failure', 'error', 'skipped'))
    suite = root.find('testsuite') if root.tag == 'testsuites' else root
    assert int(suite.attrib['tests']) == 1
    assert int(suite.attrib['failures']) == 0
    assert int(suite.attrib['errors']) == 0
    assert int(suite.attrib['skipped']) == 0
    return {'status': 'PASS', 'nodeid': EXPECTED, 'passed': 1,
            'failed': 0, 'errors': 0, 'skipped': 0}


if __name__ == '__main__':
    print(json.dumps(check(Path(sys.argv[1])), sort_keys=True))
