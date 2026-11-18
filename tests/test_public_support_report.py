"""Public matrix preserves scope boundaries without copying execution receipts."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import public_support_report as report


def test_public_pages_are_generated_and_anchored():
    registry, titles, lock = report.inputs()
    assert report.render(False) == 1 + len(titles)
    for english in (False, True):
        support = report.support(registry, titles, lock, english)
        validation = report.validation(registry, titles, lock, english)
        assert support == (ROOT / 'docs' / ('support.en.md' if english else 'support.md')).read_text()
        assert validation == (ROOT / 'docs' / ('validation.en.md' if english else 'validation.md')).read_text()
        for task in titles:
            assert validation.count('<a id="' + report.anchor(task) + '"></a>') == 1


def test_official_unit_counts_do_not_include_example_configurations():
    registry, titles, lock = report.inputs()
    assert report.unit_totals(registry['unit_tests']) == {
        'cpu_host': 25, 'L1': 51, 'L2': 45, 'L3': 0, 'L4': 15}
    assert registry['tasks']['examples/train/tuners/lora']['devices']['cuda']['config_count'] == 2
    assert registry['tasks']['examples/train/rlhf/gkd']['devices'].get('rocm') is None
    for english in (False, True):
        page = report.validation(registry, titles, lock, english)
        first, examples = page.split('<a id="examples-train-tuners-lora"></a>', 1)
        assert '| 25 | 51 | 45 | 0 | 15 |' in first
        assert 'Qwen2-0.5B' in examples
