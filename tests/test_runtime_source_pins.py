import json

from runtime_context import _source_matches


def test_source_match_accepts_vcs_receipt_commit():
    pin = '507742d6c03fcad9a8609d078811dc5c4f7eea00'
    receipt = json.dumps({
        'url': 'file:///home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21/core-fix',
        'vcs_info': {'vcs': 'git', 'commit_id': pin},
    })
    assert _source_matches(receipt, pin)


def test_source_match_accepts_archive_url_pin_and_rejects_other_commits():
    pin = '0a23c2410cf3571e15200466b4caf4019f90d8cf'
    assert _source_matches(json.dumps({'url': 'https://codeload.github.com/Jittor/jittor/tar.gz/' + pin}), pin)
    assert not _source_matches(json.dumps({'url': 'https://github.com/King-Wood-Shen/jittor.git',
                                           'vcs_info': {'vcs': 'git', 'commit_id': 'f' * 40}}), pin)
    assert not _source_matches(None, pin)
