"""Public matrix preserves scope boundaries without copying execution receipts."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import public_support_report as report
from public_task_details import load_details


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



def test_agent_cuda_coverage_matches_published_entrypoints():
    registry, titles, lock = report.inputs()
    task = report.AGENT_TRAIN_TASK
    cases = report.PUBLISHED_OFFICIAL_CASES[task]
    count = len({case[0] for case in cases})
    for english in (False, True):
        matrix = report.support(registry, titles, lock, english)
        row = next(line for line in matrix.splitlines()
                   if report.task_url(task, lock) in line)
        suffix = '.en' if english else ''
        label = f'Partially verified · {count}/5 cases' if english else f'部分验证 · {count}/5 例'
        assert f'[{label}](validation{suffix}.md#examples-train-agent)' in row
        page = report.validation(registry, titles, lock, english)
        section = page.split('<a id="examples-train-agent"></a>', 1)[1].split('<a id="examples-', 1)[0]
        for source, evidence, *heading in cases:
            fragment = '#' + report.anchor(heading[0]) if heading else ''
            assert f'`{source}`' in section
            assert f'(cuda-evidence/{evidence}{fragment})' in section


def test_official_unit_counts_do_not_include_example_configurations():
    registry, titles, lock = report.inputs()
    supplemental = registry['unit_tests']['additional_cuda_l1']
    new_nodes = {r['nodeid'] for r in supplemental if r['evidence'].startswith('support/evidence/cuda-unit-')}
    for test in ('deepseek_ocr', 'paddleocr_vl'):
        assert 'tests/test_align/test_vllm_vlm.py::test_' + test in new_nodes
    for case in ('deepseek_vl_v2', 'deepseek_ocr'):
        assert 'tests/test_align/test_vllm_vlm.py::test_' + case in new_nodes
    qwen2 = 'tests/general/test_model.py::test_qwen2'
    assert qwen2 not in {r['nodeid'] for r in supplemental}
    assert sum(r['nodeid'] == qwen2 for r in registry['unit_tests']['additional_cuda_l2']) == 1
    r1_tool = 'tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill'
    for level in ('additional_cuda_l1', 'additional_cuda_l2'):
        assert sum(r['nodeid'] == r1_tool for r in registry['unit_tests'][level]) == 1
    assert 'a-r1-tool-profile-313336' not in report.repaired_l2_steps(lock)
    distill = 'tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill'
    for level in ('additional_cuda_l1', 'additional_cuda_l2'):
        assert sum(r['nodeid'] == distill for r in registry['unit_tests'][level]) == 1
    for case in ('test_internlm', 'test_internlm3', 'test_minicpm', 'test_telechat2', 'test_mimo', 'test_gemma3', 'test_gpt_oss'):
        node = 'tests/test_align/test_template/test_llm.py::' + case
        assert sum(r['nodeid'] == node for r in supplemental) == 1
        assert all(r['nodeid'] != node for r in registry['unit_tests']['additional_cuda_l2'])
    # CodeGeeX4 already has a CUDA execution batch. Only full acceptance changes.
    code = 'tests/test_align/test_template/test_llm.py::test_codegeex4'
    assert all(r['nodeid'] != code for r in supplemental + registry['unit_tests']['additional_cuda_l2'])
    got = 'tests/test_align/test_template/test_vision.py::test_got_ocr_hf'
    assert sum(r['nodeid'] == got for r in registry['unit_tests']['additional_cuda_l2']) == 1
    assert 'f-astra3-got-ocr-l2-profile-20261220' not in report.repaired_l2_steps(lock)
    assert sum(r['nodeid'] == 'tests/test_align/test_template/test_vision.py::test_hunyuan_ocr' for r in registry['unit_tests']['additional_cuda_l1']) == 1
    assert sum(r['nodeid'] == 'tests/test_align/test_template/test_vision.py::test_ui_tars' for r in registry['unit_tests']['additional_cuda_l1']) == 1
    assert sum(r['nodeid'] == 'tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video' for r in registry['unit_tests']['additional_cuda_l1']) == 1
    assert sum(r['nodeid'] == 'tests/test_align/test_template/test_vision.py::test_deepseek_ocr' for r in registry['unit_tests']['additional_cuda_l1']) == 1
    assert sum(r['nodeid'] == 'tests/test_align/test_template/test_vision.py::test_ovis2' for r in registry['unit_tests']['additional_cuda_l1']) == 1
    assert sum(r['nodeid'] == 'tests/test_align/test_template/test_vision.py::test_dots_ocr' for r in registry['unit_tests']['additional_cuda_l1']) == 1
    assert sum(r['nodeid'] == 'tests/test_align/test_template/test_vision.py::test_unlimited_ocr' for r in registry['unit_tests']['additional_cuda_l1']) == 1
    assert sum(r['nodeid'] == 'tests/test_align/test_template/test_vision.py::test_deepseek_janus' for r in registry['unit_tests']['additional_cuda_l1']) == 1
    assert sum(r['nodeid'] == 'tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl' for r in registry['unit_tests']['additional_cuda_l1']) == 1
    assert sum(r['nodeid'] == 'tests/test_align/test_template/test_llm.py::test_llama' for r in registry['unit_tests']['additional_cuda_l1']) == 1
    ovis = 'tests/test_align/test_template/test_vision.py::test_ovis_ocr2'
    assert sum(r['nodeid'] == ovis for r in registry['unit_tests']['additional_cuda_l2']) == 1
    assert 'f-astra3-ovisocr2-l2-profile-20261220' not in report.repaired_l2_steps(lock)
    phi3 = 'tests/test_align/test_template/test_vision.py::test_internvl2_phi3'
    assert sum(r['nodeid'] == phi3 for r in registry['unit_tests']['additional_cuda_l2']) == 1
    assert 'f-astra3-mini-internvl4b-phi3-profile-20261220' not in report.repaired_l2_steps(lock)
    omni = 'tests/test_align/test_template/test_vision.py::test_megrez_omni'
    assert sum(r['nodeid'] == omni for r in supplemental) == 1
    assert all(r['nodeid'] != omni for r in registry['unit_tests']['additional_cuda_l2'])
    vision = 'tests/test_align/test_template/test_vision.py::test_llama_vision'
    assert vision in new_nodes
    step3 = 'tests/test_align/test_template/test_vision.py::test_step3_vl'
    assert step3 in new_nodes
    owl = 'tests/test_align/test_template/test_vision.py::test_mplug_owl2'
    assert owl in new_nodes
    assert all(r['nodeid'] != owl for r in registry['unit_tests']['additional_cuda_l2'])
    video = 'tests/test_align/test_template/test_video.py::test_interns1'
    assert sum(r['nodeid'] == video for r in supplemental) == 1
    assert all(r['nodeid'] != video for r in registry['unit_tests']['additional_cuda_l2'])
    assert all(r['nodeid'] != step3 for r in registry['unit_tests']['additional_cuda_l2'])
    assert all(r['nodeid'] != vision for r in registry['unit_tests']['additional_cuda_l2'])
    l1 = 264 + len(new_nodes)
    assert report.unit_totals(registry['unit_tests']) == {
        'cpu_host': 32, 'L1': l1, 'L2': 146, 'L3': 11, 'L4': 33}
    assert registry['tasks']['examples/train/tuners/lora']['devices']['cuda']['config_count'] == 2
    assert registry['tasks']['examples/train/rlhf/gkd']['devices'].get('rocm') is None
    for english in (False, True):
        page = report.validation(registry, titles, lock, english)
        state_file = 'a-full-sft-state-20261217.en.md' if english else 'a-full-sft-state-20261217.md'
        assert '../support/evidence/' + state_file in page
        first, examples = page.split('<a id="examples-train-tuners-lora"></a>', 1)
        device = '| Device | Selected scope | Result | Evidence | Not covered |' if english else '| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |'
        scenario = '| Test scope | Selected nodes | Device record |' if english else '| 测试场景 | 选定节点数 | 设备记录 |'
        configuration = '| Configuration / device | Selection and reproducibility | State / limitation |' if english else '| 配置 / 设备 | 选择依据与复现命令 | 状态 / 限制 |'
        assert first.index(device) < first.index(scenario) < first.index(configuration) < first.index('<a id="unit-execution-summaries"></a>')
        assert first.count('<a id="unit-execution-') == 19
        assert f'| NVIDIA / CUDA | {l1}' in first
        assert f'L1 {l1}, L2 146, L3 11, L4 33' in first
        summary = first.split('<a id="fully-accepted-unit-tests"></a>', 1)[1].split(device, 1)[0]
        rm_file = 'cuda-unit-319199.en.md' if english else 'cuda-unit-319199.md'
        assert first.count(f'(../support/evidence/{rm_file})') == 2
        assert f'| 634 | 399 | 289 | 110 | {l1} | 146 | 11 | 33 |' in summary
        assert ('CUDA L2 passed' if english else 'CUDA L2 通过') in summary
        sync_file = 'seven-group-unit-sync-20261209.en.md' if english else 'seven-group-unit-sync-20261209.md'
        assert f'(../support/evidence/{sync_file})' in first
        agent_file = 'g-agent-l1-20261217.en.md' if english else 'g-agent-l1-20261217.md'
        assert first.count(f'(../support/evidence/{agent_file})') == 7
        ledger_file = 'unit-acceptance-ledger-20261209.en.md' if english else 'unit-acceptance-ledger-20261209.md'
        matrix = report.support(registry, titles, lock, english)
        unit_row = next(line for line in matrix.splitlines() if '](testing' in line and line.startswith('| ['))
        _, task_cell, cuda_cell, *_ = unit_row.split('|')
        assert 'CPU /' not in task_cell
        assert ('CPU / host fully accepted: 110' if english else 'CPU / 主机完整验收 110 项') in cuda_cell
        assert '#host-test_deepseek_v4_flash_thinking' in cuda_cell
        assert ('17 additional cases' if english else '17 项（另列）') in cuda_cell
        assert ('Host functional case accepted' if english else '计入主机功能验收') in first
        assert ('Both backends loaded the processor' if english else '两端均成功加载处理器') in first
        assert 'host-template-batch-1225' in first
        assert 'test_deepseek_v4_flash_thinking' in first
        assert 'test_preserve_thinking' in first
        assert '303483.0' in first and 'host-unit-303483' in first
        if english:
            for label, expected in [('DeepSeek-OCR', '420 characters'), ('Ovis2', '200-character prefix'),
                                    ('Unlimited-OCR', 'sixth box'), ('UI-TARS', 'click at (246, 113)')]:
                row, = [line for line in first.splitlines() if line.startswith(f'[{label}](../support/evidence/f-astra3-')]
                assert expected in row
                assert ('click at' in row) == (label == 'UI-TARS')
        assert len(report.versioned_vision_pairs()) == 4
        for node, pair in report.versioned_vision_pairs().items():
            assert sum(r['nodeid'] == node for r in supplemental) == 1
            assert pair['file'].removesuffix('.json') + ('.en.md' if english else '.md') in first
        assert ('282934.0 failed without hooks' if english else '无钩子 282934.0 失败') in first
        assert len(report.loader_vision_pairs()) == 6
        for node, pair in report.loader_vision_pairs().items():
            assert sum(r['nodeid'] == node for r in supplemental) == 1
            assert pair['en' if english else 'zh'] in first
        for case in ('internvl3_8b', 'qwen3_vl'):
            node = 'tests/test_align/test_template/test_vision.py::test_' + case
            assert sum(r['nodeid'] == node for r in supplemental) == 1
        assert len(report.vision_pairs()) == 15
        for node, pair in report.vision_pairs().items():
            assert sum(r['nodeid'] == node for r in supplemental) == 1
            assert pair['en' if english else 'zh'] in first
            assert pair['file'].removesuffix('.json') + ('.en.md' if english else '.md') in first
        assert not report.repaired_l2_steps(lock)
        assert 'mpo-video-l2-319947' in first
        assert ('including 0 L2 passes' if english else '其中 L2 通过 0 项') in cuda_cell
        assert 'cuda-unit-313154' in first
        assert 'cuda-unit-317143' in first
        assert all(model != 'Qwen3-4B' for model, *_ in report.repaired_templates(lock))
        assert '#prefix-scores-312319' in cuda_cell and 'prefix-scores-312319.json' in first
        for counts in ('1,434,798 / 8,896,000', '5,317,579 / 23,793,664', '986,395 / 2,275,185'):
            assert counts in first
        assert '#gpt-oss-check-313733' in cuda_cell and 'gpt-oss-check-313733.json' in first
        assert '9,916,611' in first and '9,913,633' in first and '2,978' in first
        assert '#qvl-lmdeploy-311553' in cuda_cell and 'qvl-lmdeploy-311553.json' in first
        assert '1,210,165 / 1,975,168' in first and '118,577' in first
        assert 'valley-image-318087.json' in first and '522,078' in first
        assert 'telechat2-l2-318178.json' in first and '678,243' in first
        assert '#telechat2-318125' in cuda_cell and 'telechat2-318125.json' in first
        assert 'chatglm4-317820.json' in first and '7,278,364' in first
        assert 'r1-tool-l2-317722' in first
        for left, right in [('313335.0', '317722.0'), ('257281.0', '317143.0'), ('257281.0', '278082.0'), ('274612.0', '279267.0'), ('269091.0', '279445.0'),
                            ('279410.0', '280049.0'), ('280243.0', '280810.0')]:
            assert first.count(f'`{left}` → `{right}`') == 1
        assert '289/634' in cuda_cell
        assert f'L1 {l1} · L2 146 · L3 11 · L4 33' in cuda_cell
        assert '399/634' in cuda_cell
        assert cuda_cell.count('#fully-accepted-unit-tests') == 4
        snapshot_suffix = '.en' if english else ''
        assert f'(validation-status-20261213{snapshot_suffix}.md)' in cuda_cell
        assert '#abc-unit-acceptance-20261209' not in unit_row
        assert '#efg-unit-acceptance-20261209' not in unit_row
        assert '#c-bf16-injection-l2-cuda-20261209' not in unit_row
        assert '<a id="c-topk4-cuda-20261208"></a>' in first

        assert f'(../support/{ledger_file}#abc-unit-acceptance)' in first
        for test in ('test_eval_llm', 'test_internvl2', 'test_qwen2_5'):
            assert any(row['nodeid'].endswith('::' + test) for row in registry['unit_tests']['additional_cuda_l1'])
        assert '<a id="efg-unit-acceptance-20261209"></a>' in first
        assert f'(../support/{ledger_file})' in first
        assert 'tests/infer/test_transformers_engine.py`<br>' in first
        assert 'tests/infer/test_infer_engine_limits.py`<br>' in first
        assert 'Qwen2-0.5B' in examples


def test_original_execution_batches_are_linked_and_not_added_to_coverage():
    data = report.load_records()
    assert len(data['batches']) == 134
    assert len(data['performance']) == 4
    assert any(row['failed'] and row['exit_code'] == 1 for row in data['batches'])
    assert any(row['collection_errors'] and row['exit_code'] == 2 for row in data['batches'])
    assert any(row['command'] is None for row in data['batches'])
    for english in (False, True):
        page = report.validation(*report.inputs(), english)
        assert page.count('<a id="execution-results"></a>') == 1
        for row in data['batches']:
            assert page.count('<a id="' + report.anchor('execution-' + row['id']) + '"></a>') == 1
        assert 'tests/train/test_sdar_loss.py::test_grad_only_through_student' in page
        assert 'tools/run_upstream_tests.py --backend jittor --device cuda' in page
        assert 'performance' in page.lower() if english else '性能测量' in page


def test_adapted_batches_stay_inside_their_formal_task():
    registry, titles, lock = report.inputs()
    details = load_details(set(titles))
    assert len(details) == 54
    assert any(row['id'] == 'deepseek-vl2-official-cuda' and row['device'] == 'cuda'
               and row['task'] == 'examples/models/deepseek_vl2' for row in details)
    assert {row['id'] for row in details
            if row['task'] == report.LMDEPLOY_TASK and row['device'] == 'cuda'} == {
                'lmdeploy-official-batch-ddp', 'lmdeploy-official-mllm-tp'}
    assert {row['id'] for row in details
            if row['task'] == report.EMBEDDING_INFER_TASK and row['device'] == 'cuda'} == {
                'embedding-infer-qwen2-text', 'qwen3-demo-embedding-vl', 'qwen3-demo-embedding-text'}
    assert any(row['id'] == 'transformers-bert-official-cuda' and row['task'] == 'examples/infer/transformers' and row['device'] == 'cuda' for row in details)
    assert any(row['id'] == 'merge-lora-simpo-cpu' and row['task'] == 'examples/export/merge_lora.sh' and row['device'] == 'cpu' for row in details)
    for english in (False, True):
        page = report.validation(registry, titles, lock, english)
        first = page.split('<a id="examples-train-tuners-lora"></a>', 1)[0]
        assert 'adaptation-execution-' not in first
        for row in details:
            task_start = page.index('<a id="' + report.anchor(row['task']) + '"></a>')
            following = page.find('<a id="examples-', task_start + 1)
            section = page[task_start:following if following != -1 else None]
            assert section.count('<a id="adaptation-execution-' + row['id'] + '"></a>') == 1
            if row['id'] == 'activation-offload-qwen3-8b':
                assert row['task'] == report.ACTIVATION_OFFLOAD_TASK and row['device'] == 'cuda'
                assert '| CPU |' not in section
                evidence = 'activation-cpu-offload-qwen3-8b' + ('.en.md' if english else '.md')
                assert '(cuda-evidence/' + evidence + ')' in section
                assert 'Verified · 1 configuration' in section if english else '已验证 · 1 配置' in section
            elif row['id'] in {'ovis2-official-cuda', 'minicpmv-official-cuda', 'deepseek-vl2-official-cuda', 'hunyuan-ocr-216655', 'paddleocr-vl16-215899', 'loss-scale-cuda', 'phi4-tuner-cuda', 'seq-cls-http-qwen2', 'seq-cls-official-qwen2', 'sampler-sample-qwen2', 'sampler-sample-official-231143', 'unsloth-official-231655', 'app-qwen2-loopback', 'sampler-distill-qwen2-local', 'bert-deploy-local', 'agent-deploy-214691', 'quantize-bnb-qwen2-nf4', 'quantize-bnb-qwen25-nf4', 'quantize-gptqv2-qwen25', 'quantize-gptq-qwen25', 'quantize-gptq-reward', 'quantize-bert-bnb-nf4', 'quantize-bnb-reward-nf4', 'reranker-qwen3-text', 'reranker-qwen3-vl-visual', 'custom-qwen2-bounded', 'agent-demo-qwen25-direct', 'embedding-infer-qwen2-text', 'eval-url-gsm8k-qwen25-l2', 'grounding-animal-qwen25-vl', 'eval-llm-gsm8k100-two-backends', 'transformers-bert-official-cuda', 'merge-lora-simpo-cpu', 'sglang-demo-201406', 'sglang-tp-201477', 'qwen3-reasoning-parser-201895'}:
                assert '[batch summary](#adaptation-execution-' + row['id'] + ')' in section if english else '[批次摘要](#adaptation-execution-' + row['id'] + ')' in section
                if row['id'] in {'loss-scale-cuda', 'phi4-tuner-cuda'}:
                    assert row['task'].startswith('examples/train/plugins/')
                    assert '(' + row['source'] + ')' in section
                    assert '| CPU |' not in section
                if row['id'] == 'minicpmv-official-cuda':
                    assert row['task'] == report.MINICPMV_TASK and row['device'] == 'cuda'
                    assert 'examples/models/minicpmv/train.sh' in section
                    assert '(cuda-evidence/minicpmv-official-cuda.json)' in section
                if row['id'] == 'ovis2-official-cuda':
                    assert row['task'] == report.OVIS2_TASK and row['device'] == 'cuda'
                    assert 'examples/models/ovis2/train.sh' in section
                    assert '(cuda-evidence/ovis2-official-cuda.json)' in section
                if row['id'] == 'deepseek-vl2-official-cuda':
                    assert 'examples/models/deepseek_vl2/train.sh' in section
                    assert '(cuda-evidence/deepseek-vl2-official-cuda.json)' in section
                if row['id'] == 'hunyuan-ocr-216655':
                    assert row['task'] == 'examples/models/hunyuan_ocr'
                    assert 'examples/models/hunyuan_ocr/train.sh' in section
                    assert '(cuda-evidence/hunyuan-ocr-216655.json)' in section
                    assert '| CPU |' not in section
                if row['id'] == 'paddleocr-vl16-215899':
                    assert row['task'] == 'examples/models/paddle_ocr'
                    assert 'examples/models/paddle_ocr/train.sh' in section
                    assert '(cuda-evidence/paddleocr-vl16-215899.json)' in section
                    assert '| CPU |' not in section
                if row['id'] == 'qwen3-reasoning-parser-201895':
                    assert row['task'] == 'examples/infer/demo_vllm_reasoning_parser.py'
                    assert '(cuda-evidence/qwen3-reasoning-parser-201895.json)' in section
                    assert '(../tools/task_qwen3_reasoning_parser/run.sh)' in section
            else:
                assert '[Separate adapted batch: ' + row['id'] + ']' in section if english else '[另行适配批次: ' + row['id'] + ']' in section
        # Existing public evidence filenames can contain scheduler IDs.
        # Keep IDs out of the rendered summary text.
        visible_page = re.sub(r'(?<=\])\(cuda-evidence/[^)]+\)', '', page)
        assert not re.search(r'\b1[89]\d{4,6}(?:\.\d+)?\b', visible_page)


def test_historical_cuda_labels_preserve_reviewed_tested_rows():
    registry, titles, lock = report.inputs()
    statuses = {key: row['devices']['cuda']['status']
                for key, row in registry['tasks'].items() if 'cuda' in row['devices']}
    assert sum(value == 'historical' for value in statuses.values()) == 43
    assert statuses['examples/infer/transformers'] == 'historical'
    assert {key for key, value in statuses.items() if value == 'tested'} == report.REVIEWED_TESTED_CONFIGS
    reward = registry['tasks']['examples/deploy/reward_model']['devices']['cuda']
    assert (reward['status'], reward['config_count']) == ('historical', 1)
    for english, label in ((False, '历史通过 · 1 配置'), (True, 'Historical pass · 1 config')):
        matrix = report.support(registry, titles, lock, english)
        section = matrix.split('examples/deploy/reward_model)', 1)[1].split('\n', 1)[0]
        assert label in section
        validation = report.validation(registry, titles, lock, english)
        assert ('full L1–L4 suite' if english else '整套 L1–L4') in validation

def test_tested_display_label_keeps_reviewed_status_counts_and_links():
    registry, titles, lock = report.inputs()
    for english in (False, True):
        page = report.support(registry, titles, lock, english)
        for task in report.REVIEWED_TESTED_CONFIGS:
            record = registry['tasks'][task]['devices']['cuda']
            assert record['status'] == 'tested'
            expected = 'Verified' if english else '已验证'
            if record['config_count']:
                count = record['config_count']
                expected += (' · ' + str(count) +
                             (' configuration' if count == 1 else ' configurations')
                             if english else ' · ' + str(count) + ' 配置')
            line = next(line for line in page.splitlines()
                        if report.task_url(task, lock) in line)
            suffix = '.en' if english else ''
            target = report.anchor(task)
            if task == report.THINK_MODEL_TASK:
                assert record['config_count'] == 3
                expected = 'Verified · 3/3 scripts' if english else '已验证 · 3/3 脚本'
            if task == 'examples/infer/demo_vllm_reasoning_parser.py':
                assert record['config_count'] == 1
                expected = 'Verified · 1 single-GPU configuration' if english else '已验证 · 1 单卡配置'
                target = 'adaptation-execution-qwen3-reasoning-parser-201895'
                validation = report.validation(registry, titles, lock, english)
                assert f'<a id="{target}"></a>' in validation
            assert f'[{expected}](validation{suffix}.md#{target})' in line.split('|')[2]
        assert ('Tested config' if english else '已测配置') not in page


def test_bert_fixed_configuration_matches_pinned_script():
    registry, titles, lock = report.inputs()
    record = registry['tasks']['examples/infer/demo_bert.py']['devices']['cuda']
    assert (record['status'], record['config_count']) == ('tested', 1)
    for english, label in ((False, '已验证 · 1 配置'), (True, 'Verified · 1 config')):
        matrix = report.support(registry, titles, lock, english)
        ledger = report.validation(registry, titles, lock, english)
        section = ledger.split('<a id="examples-infer-demo-bert-py"></a>', 1)[1].split('<a id="examples-infer-demo-embedding-py"></a>', 1)[0]
        pinned_url = lock['repository'] + '/blob/' + lock['commit'] + '/' + report.BERT_TASK
        row = next(line for line in matrix.splitlines() if pinned_url in line)
        assert label in row and label in section and pinned_url in section
        assert 'bert-infer-r14.md' in section
        assert report.BERT_EVIDENCE in section
        assert '88d727951203256baa564c643c651b6f8d90fd7e' in section
        assert 'ff512' in section
        assert 'L1/L2' in section and 'L3' in section and 'L4' in section


def test_ollama_modelfile_record_stays_cpu_only():
    registry, titles, lock = report.inputs()
    for english in (False, True):
        page = report.validation(registry, titles, lock, english)
        section = page.split('<a id="examples-export-ollama-sh"></a>', 1)[1].split('<a id="examples-export-push-to-hub-sh"></a>', 1)[0]
        cpu = next(line for line in section.splitlines() if line.startswith('| CPU |'))
        cuda = next(line for line in section.splitlines() if line.startswith('| NVIDIA / CUDA |'))
        assert 'cuda-evidence/ollama-cpu-modelfile-local.md' in cpu
        assert ('Linked export case passed on CPU' if english else '链接内导出 case 在 CPU 通过') in cpu
        assert ('Unverified' if english else '未验证') in cuda
        assert 'cuda-evidence/ollama-cpu-modelfile-local.md' not in cuda
        assert ('program GPUs: 0' if english else '程序实际用卡 0') in cpu
        assert 'GGUF' in section
        assert 'Qwen/Qwen2.5-1.5B-Instruct' in cpu
        assert '489' in section and '516' in section


def test_self_cognition_support_links_to_all_four_default_installation_results():
    registry, titles, lock = report.inputs()
    task = 'examples/notebook/qwen2_5-self-cognition'
    task_anchor = report.anchor(task)
    evidence = '../support/evidence/self-cognition-qwen25-default-cuda.md'
    assert (ROOT / 'docs' / evidence).is_file()
    assert set(registry['tasks'][task]['devices']) == {'cuda'}
    for english in (False, True):
        label = 'Verified' if english else '已验证'
        suffix = '.en' if english else ''
        matrix = report.support(registry, titles, lock, english)
        task_row = next(line for line in matrix.splitlines() if report.task_url(task, lock) in line)
        assert f'[{label}](validation{suffix}.md#{task_anchor})' in task_row.split('|')[2]
        ledger = report.validation(registry, titles, lock, english)
        section = ledger.split(f'<a id="{task_anchor}"></a>', 1)[1].split('<a id="examples-', 1)[0]
        assert '4b92e2e' in section and '94' in section
        assert 'default installation' in section if english else '默认安装版本' in section
        assert section.count(f']({evidence})') == 5
        for name in ('sft.sh', 'infer.sh', 'self-cognition-sft.ipynb', 'infer.ipynb'):
            assert f'/blob/{lock["commit"]}/{task}/{name})' in section


def test_qwen3_vl_cuda_coverage_links_only_two_verified_scripts():
    registry, titles, lock = report.inputs()
    for english, label in ((False, '部分验证 · 2/5 脚本'), (True, 'Partially verified · 2/5 scripts')):
        page = report.support(registry, titles, lock, english)
        suffix = '.en' if english else ''
        anchor = report.anchor(report.QWEN3_VL_TASK)
        assert f'[{label}](validation{suffix}.md#{anchor})' in page
        cases = report.PUBLISHED_OFFICIAL_CASES[report.QWEN3_VL_TASK]
        assert {path.rsplit('/', 1)[1] for path, *_ in cases} == {'mixed.sh', 'zero3.sh'}
        validation = report.validation(registry, titles, lock, english)
        evidence = 'qwen3-vl-training-4090.md' if english else 'qwen3-vl-training-4090.zh.md'
        assert f'cuda-evidence/{evidence}#mixed' in validation
        assert f'cuda-evidence/{evidence}#zero3' in validation


def test_historical_device_pairs_are_linked_without_changing_release_counts():
    registry, titles, lock = report.inputs()
    history = report.load_history(registry, titles, lock)
    ref = registry['representative_history']
    assert ref['unit_nodes'] == {'cpu': 295, 'ascend': 117, 'overlap': 89}
    assert ref['ascend_not_passed'] == 4
    assert ref['workflow_pairs'] == {'cpu': 9, 'ascend': 28}
    assert len(history) == 25
    for english in (False, True):
        suffix = '.en' if english else ''
        matrix = report.support(registry, titles, lock, english)
        page = report.validation(registry, titles, lock, english)
        assert f'(validation{suffix}.md#representative-history)' in matrix
        link = ('Historical coverage · CPU 295 · Ascend 117 · 37 workflow pairs'
                if english else '历史覆盖 · CPU 295 项 · 昇腾 117 项 · 配对场景 37 项')
        assert f'[{link}](validation{suffix}.md#representative-history)' in matrix.split('|---', 1)[0]
        assert page.count('<a id="representative-history"></a>') == 1
        assert ('323 distinct node IDs' if english else '去重后 323 项') in page
        assert ('texts differed' if english else '文本不同') in page
        assert ('No uninterrupted run passed' if english else '未连续跑通') in page
        for task, rows in history.items():
            target = 'history-' + report.anchor(task)
            assert page.count(f'<a id="{target}"></a>') == 1
            section = page.split(f'<a id="{target}"></a>')[1].split('### ', 2)[1]
            row = next(line for line in matrix.splitlines()
                       if line.startswith('| [') and f']({report.task_url(task, lock)})' in line)
            assert f'(validation{suffix}.md#{target})' in row.split(' | ')[-1]
            for item in rows:
                assert item['script'] in section and item['en' if english else 'zh'] in section


def test_historical_device_pairs_reject_duplicates_drift_and_unowned_scripts(monkeypatch):
    import hashlib
    import json
    from copy import deepcopy

    import pytest

    registry, titles, lock = report.inputs()
    ref = registry['representative_history']
    source = ROOT / 'support' / ref['index']
    payload = json.loads(source.read_bytes())
    original = Path.read_bytes
    for change in ('duplicate', 'device', 'unowned', 'overlap', 'digest', 'upstream'):
        changed = deepcopy(payload)
        current = deepcopy(registry)
        if change == 'duplicate':
            changed['workflows'][1] = changed['workflows'][0]
        elif change == 'device':
            changed['workflows'][0]['device'] = 'cuda'
        elif change == 'unowned':
            changed['workflows'][0]['script'] = 'examples/unreviewed.sh'
        elif change == 'overlap':
            current['representative_history']['unit_nodes']['overlap'] += 1
        elif change == 'upstream':
            changed['upstream'] = '0' * 40
        raw = json.dumps(changed).encode()
        if change != 'digest':
            current['representative_history']['sha256'] = hashlib.sha256(raw).hexdigest()
        monkeypatch.setattr(Path, 'read_bytes', lambda path: raw if path == source else original(path))
        with pytest.raises(ValueError):
            report.load_history(current, titles, lock)


def test_minicpmv25_native_comparison_keeps_l2_open():
    import json

    evidence = ROOT / 'support' / 'evidence'
    record = json.loads((evidence / 'minicpmv25-scores-317251.json').read_text())
    audit = record['native_cross_check']
    old = json.loads((evidence / audit['prior_evidence']).read_text())
    assert not record['l2_passed'] and not record['baseline_accepted']
    assert audit['reference_steps'] == [old['native']['step'], record['native']['step']]
    assert audit['candidate_step'] == old['candidate']['step'] == record['candidate']['step']
    rows = audit['per_step']
    assert [row[0] for row in rows] == list(range(64))
    for i, _, same, both, failed in rows:
        assert 0 <= failed <= min(same, both)
        assert both <= min(old['comparison']['rows'][i]['outside_001'], record['rows'][i]['outside_001'])
    totals = [sum(col) for col in list(zip(*rows))[1:]]
    assert totals == [3291, 1157251, 548, 7]
    assert totals == [audit[key] for key in audit['per_step_columns'][1:]]


def test_gemma3_template_replay_is_separate_from_cross_backend_results():
    import json

    record = json.loads((ROOT / 'support/evidence/gemma3-turns-306559.json').read_text())
    assert record['node'] == 'tests/test_align/test_template/test_llm.py::test_gemma3'
    assert not record['accepted'] and record['exit_code'] == '1:0'
    pair = record['native_pair']
    rows = pair['first_turn_rows']
    assert [r[0] for r in rows] == list(range(16))
    assert sum(r[2] for r in rows) == pair['first_turn_outside'] == 1832069
    assert all(r[4] == 0 for r in rows) and pair['second_turn_different'] == 0
    cross = record['cross_framework']
    assert [r['same_prefix_steps'] for r in cross] == [16, 38, 16, 38]
    assert [r['reply_equal'] for r in cross] == [True, False] * 2
    assert sum(r['scores'] for r in cross) == 28311552
    assert sum(r['outside'] for r in cross) == 14491849
    for suffix in ('', '.en'):
        assert '#gemma3-306559' in (ROOT / 'docs' / f'support{suffix}.md').read_text()
        assert 'gemma3-turns-306559.json' in (ROOT / 'docs' / f'validation{suffix}.md').read_text()


def test_full_aligner_loss_reconstruction_keeps_the_original_gap():
    import hashlib
    import json
    import struct

    evidence = ROOT / 'support/evidence'
    data = json.loads((evidence / 'align-loss-grid-317239.json').read_text())
    source = (evidence / 'align-label-counts-315641.json').read_bytes()
    assert hashlib.sha256(source).hexdigest() == data['label_evidence_sha256']
    assert data['node'] == json.loads(source)['node'] == 'tests/train/test_freeze.py::test_full_aligner'
    assert data['diagnostic_only'] and not data['numerical_credit'] and not data['kernel_execution_verified']

    def fp(x):
        return struct.unpack('>f', struct.pack('>f', x))[0]

    def scaled(total, count, group):
        return fp(fp(total / count) * fp(count / group))

    values = [struct.unpack('>f', struct.pack('>I', i << 16))[0] for i in range(0x7f80)]
    rows = data['runs']
    assert [r['step'] for r in rows] == ['315641.0', '315713.0', '316395.0', '316578.0', '317239.0']
    for row in rows:
        matches = [s for s in values if scaled(s, row['valid'], row['group']) == row['loss']]
        assert matches == row['compatible_sums']
    native, = data['native_compatible_fp32_sums']
    assert 83.25 < native < 83.75 and native == fp(native)
    assert scaled(native - 2**-17, 30, 146) < rows[0]['loss'] < scaled(native + 2**-17, 30, 146)
    assert scaled(native, 30, 146) == rows[0]['loss']
    assert scaled(83.5, 30, 146) < rows[-1]['loss'] == scaled(84, 30, 146)
    for suffix in ('', '.en'):
        assert 'align-loss-grid-317239.json' in (ROOT / 'docs' / f'validation{suffix}.md').read_text()


def test_qwen2_vl_v2_score_review_keeps_streaming_failure():
    import json
    import math

    name = 'qwen2-vl-v2-318315.json'
    record = json.loads((ROOT / 'support/evidence' / name).read_text())
    assert record['accepted'] is False and not record['official_test_repeated']
    assert record['candidate_step'] == '318315.0' and record['fallback_count'] == 0
    assert record['nonstream']['same_tokens'] and record['nonstream']['lengths'] == [26, 26]
    stream = record['stream']
    assert not stream['same_tokens'] and stream['compared'] == 7 and stream['lengths'] == [29, 24]
    replay = record['shared_noise_replay']
    a, b = (-math.log1p(-u) for u in replay['uniforms'])
    boundary = replay['temperature'] * math.log(a / b)
    assert math.isclose(boundary, replay['threshold'])
    assert replay['gaps'][0] < boundary < replay['gaps'][1]
    for suffix in ('', '.en'):
        assert name in (ROOT / 'docs' / f'validation{suffix}.md').read_text()


def test_sft_supervision_windows_are_conditional():
    import hashlib
    import json
    from fractions import Fraction

    name = 'sft-label-windows-20261230.json'
    root = ROOT / 'support/evidence'
    record = json.loads((root / name).read_bytes())
    metrics = (root / record['training_report']).read_bytes()
    assert hashlib.sha256(metrics).hexdigest() == record['training_report_sha256']
    reference = json.loads(metrics)
    replay = record['replay']
    assert replay['source'] == reference['source_sha256']
    assert record['numerical_credit'] is False and replay['offline']
    assert replay['windows'] == [1078, 4623, 5755, 5465, 3913, 5257]
    assert replay['val_labels'] == 205 and sum(record['rows_per_window']) == 198

    def verify(correct, count, logged):
        assert 0 <= correct <= count < 100000000
        assert abs(Fraction(correct, count) - Fraction(str(logged))) < Fraction(1, 200000000)

    indexed = {p['node']: p for p in reference['pairs'] if p['training_steps'] == 25}
    assert len(record['pairs']) == len(indexed) == 5
    total = ties = 0
    for pair in record['pairs']:
        ref = indexed.pop(pair['node'])
        for role in ('native', 'candidate'):
            r = pair[role]
            assert r['step'] == ref[role]['step']
            for hits, n, m in zip(r['training_correct'], replay['windows'], ref[role]['metrics'], strict=True):
                verify(hits, n, m['token_acc'])
                total += 1
            assert [int(x['step']) for x in r['validation']] == [5, 10, 15, 20, 25]
            for row in r['validation']:
                verify(row['correct'], 205, row['accuracy'])
        for a, b in zip(pair['native']['validation'], pair['candidate']['validation'], strict=True):
            ties += a['correct'] == b['correct']
            assert a['loss'] != b['loss']
    assert ties == 12 and total == 60
    assert set(record['additional']) == {'epoch', 'eval_strategy'}
    for key, case in record['additional'].items():
        assert [r['planned'] for r in case['runs']] == ([36, 39] if key == 'epoch' else [25, 25])
        for run in case['runs']:
            prev = 0
            for end, acc, hits in run['training']:
                assert prev < end <= run['planned']
                verify(hits, sum(case['groups'][prev:end]), acc)
                prev = end
                total += 1
    assert total == 88
    for suffix in ('', '.en'):
        assert name in (ROOT / 'docs' / f'validation{suffix}.md').read_text()


def test_embedding_review_covers_native_samples_only():
    import json
    root = ROOT / 'support' / 'evidence'
    name = 'vision-template-lookups-20261230.json'
    data = json.loads((root / name).read_text())
    assert data['offline_load'] and not data['cuda_load_verified'] and not data['new_acceptance']
    expected = {'281890.0': (1092, 510, 220), '281891.0': (1093, 608, 228), '281911.0': (1028, 727, 61)}
    assert len(data['tests']) == 3
    for row in data['tests']:
        profile = json.loads((root / row['profile']).read_text())
        trace = row['native_trace']
        assert row['node_id'] == profile['node_id']
        assert trace['step'] == profile['native']['step'] and trace['other'] == profile['jittor']['step']
        assert trace['trace'] == profile['native']['hashes']['layers.jsonl']
        prompt, count, steps = expected.pop(trace['step'])
        assert row['params']['dtypes'] == {'torch.bfloat16': count}
        indices = [0, 1, 6, 7, 8, 9, 10, 55, 56, 57]
        assert [i for i, h in trace['lookups'] if re.fullmatch('[a-f0-9]{64}', h)] == indices
        assert trace['sampled_only'] and row['score_review']['steps'] == steps
        if prompt == 1093:
            assert trace['cache_setting'] is False and trace['visual_identical_at_all_samples']
            assert trace['rows'] == [prompt + i for i in indices] and trace['visual_records'] == [30] * 10
        else:
            assert trace['rows'] == [prompt] + [1] * 9 and not any(trace['visual_records'][1:])
        if prompt == 1028:
            assert trace['softcap'] == 30 and not any(trace['head_matches'])
            a, b = (row['offline_rotary'][side] for side in ('native', 'jittor'))
            assert a['freq'] != b['freq'] and a['cos'] == b['cos'] and a['sin'] == b['sin']
        else:
            assert row['buffers']['native'] == row['buffers']['jittor'] and all(trace['head_matches'])
    assert not expected
    for suffix in ('', '.en'):
        assert name in (ROOT / 'docs' / f'validation{suffix}.md').read_text()


def test_qwen_vl_second_turn_is_scoped_to_the_image_request():
    import json
    evidence = ROOT / 'support/evidence'
    row = json.loads((evidence / 'qwen-vl-turn2-324833.json').read_text())
    assert row['receipt'] == 'd58bff9891cab289c3ce5812b1354bda16f117bed0f62587b496290434e2e15a'
    assert row['turn'] == 2 and row['parameters'] == 853
    assert row['output_length'] == 35 and row['first_id'] == 43288
    assert row['native_text_match'] and row['native_ids_match']
    assert not row['image_features_unchanged'] and not row['baseline_accepted']


def test_qwen_vl_insertion_control_stays_offline():
    import json
    evidence = ROOT / 'support/evidence'
    pair = json.loads((evidence / 'qwen-vl-turns-295410.json').read_text())
    ctrl = json.loads((evidence / 'qwen-vl-insertion-313979.json').read_text())
    assert ctrl['node'] == pair['node']
    assert ctrl['input_sha'] == pair['native']['inputs'][1]['digest'] == pair['candidate']['inputs'][1]['digest']
    assert ctrl['offline'] and ctrl['device'] == 'CPU' and not ctrl['credit']
    assert ctrl['pixels']['data'][0]['sha'] == ctrl['pixels']['data'][1]['sha']
    a, b = ctrl['clone']['data']
    assert a['left'] == b['left'] == b['tests'][0]['digest']
    assert [x['form'] for x in b['tests']] == ['model', 'int_batch', 'joint']
    for row in (a, b):
        assert row['interval'] == [38, 294] and row['fixture_only']
        for test in row['tests']:
            full = row is a or test['form'] != 'model'
            assert test['outside'] == 0 and test['inserted'] == (256 * 4096 if full else 0)
            assert (test['digest'] == a['tests'][0]['expected']) == full


def test_reward_history_keeps_native_failures_and_diagnostics_separate():
    import ast
    import hashlib
    import json

    record = json.loads((ROOT / 'support/evidence/reward-contract-305037.json').read_text())
    source = (ROOT / 'upstream/snapshot/tests/test_align/test_template/test_llm.py').read_bytes()
    assert hashlib.sha256(source).hexdigest() == record['test_sha256']
    functions = {f.name: f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)}
    for name, expressions in record['transition']['assertions'].items():
        checks = [stmt.test for stmt in functions[name].body if isinstance(stmt, ast.Assert)]
        assert [ast.dump(expr) for expr in checks] == [ast.dump(ast.parse(expr, mode='eval').body) for expr in expressions]
    assert record['credit'] is False
    assert record['transition']['source_sha256']['old-test_llm.py.txt'] == record['transition']['source_sha256']['new-test_llm.py.txt']
    assert len(record['transition']['assertions']) == 4
    assert len(record['steps']) == 8
    for step in record['steps'].values():
        assert step['gpu_count'] == 1
        assert step['state'] == ('COMPLETED' if step['mode'] == 'diagnostic' else 'FAILED')
        assert not step['node'].endswith('::test_qwen2_reward')
    bound = record['internlm2_head_bound']
    assert bound['archive_sha256'] == record['steps']['248399.0']['files']['reward-hidden-gpu.pt']
    assert bound['lowest_possible_before_cast'] > bound['target_upper_midpoint']
    for suffix in ('', '.en'):
        assert '#reward-contract-305037' in (ROOT / 'docs' / f'support{suffix}.md').read_text()
        page = (ROOT / 'docs' / f'validation{suffix}.md').read_text()
        assert 'reward-contract-305037.json' in page and record['transition']['commit'] in page


def test_streaming_resume_keeps_failed_candidate_and_has_no_test_credit():
    import json

    r = json.loads((ROOT / 'support/evidence/streaming-split-319156.json').read_text())
    assert r['credit'] is False and r['full_candidate_pytest'] is False
    assert [(s['step'], s['exit_code'], s['gpu_count']) for s in r['stages']] == [
        ('313664.0', 0, 1), ('319065.0', 1, 1), ('319156.0', 0, 1)]
    assert r['train']['microbatches'] == r['train']['candidate_releases'] == 64
    assert r['train']['steps'] == 16 and r['train']['entries'] == 20185088
    assert r['response_equal'] is False and r['inference']['replies'] == 1
    cache = r['inference']['cache']
    spans = cache['intervals']
    assert len(spans) == cache['windows'] == 39
    assert all(a['to_main_s'] <= b['from_main_s'] for a, b in zip(spans, spans[1:]))
    assert abs(sum(s['elapsed_s'] for s in spans) - cache['seconds']) < 0.001
    assert cache['seconds'] < cache['main_s']
    for suffix in ('', '.en'):
        assert '#streaming-split-319156' in (ROOT / 'docs' / f'support{suffix}.md').read_text()
        assert 'streaming-split-319156.json' in (ROOT / 'docs' / f'validation{suffix}.md').read_text()


def test_streaming_loss_precedes_first_update_and_adapter_norms_reconcile():
    import json
    import math

    record = json.loads((ROOT / 'support/evidence/streaming-split-319156.json').read_text())
    audit = record['train']['adapter_update_comparison']
    assert audit['steps'] == [stage['step'] for stage in record['stages'][:2]]
    for stage in record['stages'][:2]:
        assert audit['sha256'][stage['step']]['train.jsonl'] == stage['sha256']['train.jsonl']
    for key in ('adapter_config.json', 'adapter_model.safetensors'):
        assert audit['sha256']['319065.0'][key] == record['train']['candidate_checkpoint_sha256'][key]
    first = audit['first_accumulation']
    assert [(v['microbatch'], v['completed_updates']) for v in first] == [(i, 0) for i in range(1, 5)]
    assert first[0]['native'] > first[0]['candidate']
    groups = audit['by_projection']
    assert set(groups) == {p + '_proj' for p in ('q', 'k', 'v', 'o', 'gate', 'up', 'down')}
    total = audit['total']
    assert all(v['pairs'] == 28 for v in groups.values())
    for group in groups.values():
        assert math.isclose(group['a_term'] + group['b_term'] + group['interaction'],
                            group['difference'], rel_tol=1e-12)
    for key, value in total.items():
        assert math.isclose(sum(v[key] for v in groups.values()), value, rel_tol=1e-12)
    assert math.isclose(audit['relative_frobenius'] ** 2, total['difference'] / total['reference'])
    for suffix in ('', '.en'):
        text = (ROOT / 'docs' / f'validation{suffix}.md').read_text()
        for value in (f"{first[0]['native']:.8f}", f"{first[0]['candidate']:.8f}",
                      f"{audit['relative_frobenius']:.2%}", f"{total['b_term']/total['difference']:.2%}"):
            assert value in text


def test_xcomposer_vision_loading_separates_cuda_failures_from_offline_probe():
    import hashlib
    import json

    name = 'xcomposer-vision-loading-311375.json'
    evidence = json.loads((ROOT / 'support/evidence' / name).read_text())
    assert evidence['node_id'] == 'tests/test_align/test_template/test_vision.py::test_xcomposer2_5'
    path = ROOT / 'upstream/snapshot/tests/test_align/test_template/test_vision.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == evidence['official_test_sha256']
    assert evidence['credit'] is False
    assert [(s['step'], s['gpu_count'], s['exit_code']) for s in evidence['steps']] == [
        ('311375.0', 1, 1), ('311376.0', 1, 1)]
    clip = evidence['clip']
    assert clip['keys'] - clip['overridden_by_main'] == len(clip['inf_counts']) == 2
    assert sum(clip['inf_counts'].values()) == 1269
    assert all('vit.vision_tower.' + key in evidence['missing_keys'] for key in clip['inf_counts'])
    assert evidence['offline']['repacked_metadata_entries'] == 1333
    for suffix in ('', '.en'):
        assert name in (ROOT / 'docs' / f'validation{suffix}.md').read_text()


def test_bnb_shape_evidence_matches_training_and_replay():
    import json

    root = ROOT / 'support/evidence'
    data = json.loads((root / 'bnb-padded-rows-20261230.json').read_bytes())
    training = json.loads((root / 'sft-training-metrics-20261230.json').read_bytes())
    replay = json.loads((root / 'sft-label-windows-20261230.json').read_bytes())['replay']
    pair, = [x for x in training['pairs'] if x['node'] == 'tests/train/test_sft.py::test_llm_bnb']
    assert data['node'] == pair['node'] and data['acceptance_changed'] is False
    assert data['step'] == pair['candidate']['step'] == '275501.0'
    assert data['raw_log_sha256'] == pair['candidate']['raw_log_sha256']
    assert data['source_sha256'] == training['source_sha256'] == replay['source']
    for key in ('train_sha', 'order_sha', 'validation_sha', 'tokenizer', 'datasets'):
        assert data[key] == replay[key]
    rows = data['train_padded_rows']
    assert len(rows) == 99 and len(set(rows)) == 88 and all(n > 0 and n % 2 == 0 for n in rows)
    assert data['eval_padded_rows'] == 440 and 440 not in rows
    assert data['output_widths'] == [512, 3584] and data['matched_per_width'] == 89
    windows = []
    for step in (1, 5, 10, 15, 20, 25):
        shapes = set(rows[:4 * step])
        windows.append([step, 'train', len(shapes) + int(step > 5)])
        if step >= 5:
            windows.append([step, 'eval', len(shapes) + 1])
    assert data['windows'] == windows


def test_qwen7_tokenizer_replay_matches_qwen2_on_recorded_examples():
    import json

    root = ROOT / 'support/evidence'
    data = json.loads((root / 'qwen7-tokenizer-replay-20261230.json').read_bytes())
    replay = json.loads((root / 'sft-label-windows-20261230.json').read_bytes())['replay']
    training = json.loads((root / 'sft-training-metrics-20261230.json').read_bytes())
    pair, = [x for x in training['pairs'] if x['node'] == 'tests/train/test_sft.py::test_llm_transformers_4_33']
    assert data['node'] == pair['node'] and data['revision'] == pair['revision']
    assert data['native_step'] == pair['native']['step'] and data['step'] == pair['candidate']['step']
    assert data['raw_log_sha256'] == pair['candidate']['raw_log_sha256']
    assert data['processor'] == 'QWenTokenizer' and data['transformers'] == '4.56.2'
    assert data['verified_files']['qwen.tiktoken'][1] == data['tokenizer'] != replay['tokenizer']
    assert data['source_sha256'] == replay['source'] == training['source_sha256']
    for key in ('datasets', 'first', 'train_sha', 'validation_sha', 'order_sha'):
        assert data[key] == replay[key]
    assert data['windows_supervised'] == replay['windows'] and data['validation_supervised'] == 205
    bnb = json.loads((root / 'bnb-padded-rows-20261230.json').read_bytes())
    for key in ('train_padded_rows', 'eval_padded_rows', 'windows', 'matched_per_width'):
        assert data[key] == bnb[key]
    assert data['input_width'] == 4096 and data['output_widths'] == [12288]
    assert data['acceptance_changed'] is False


def test_omni_sdpa_comparison_keeps_native_reference_and_offline_scope():
    import json

    name = 'omni-sdpa-319002.json'
    data = json.loads((ROOT / 'support/evidence' / name).read_bytes())
    assert data['node'] == 'tests/test_align/test_vllm_vlm.py::test_qwen2_5_omni'
    assert (data['native_step'], data['previous_candidate_step'], data['step']) == (
        '316067.0', '316017.0', '319002.0')
    assert data['gpu_count'] == 1 and data['backend_fallback_count'] == 0
    assert data['engine']['vision'] == 'TORCH_SDPA'
    assert data['status'] == 'L2 failed' and not data['accepted'] and not data['pytest_rerun']
    new, old = data['comparison'], data['previous_vs_native']
    assert new['elements'] == old['elements'] == 13 * 152064
    assert new['first_token_mismatch']['tokens'] == old['first_mismatch_tokens'] == [11, 323]
    assert new['bad'] == 1338765 and old['bad'] == 1124801
    assert data['previous_candidate_comparison']['steps'] == 34
    assert data['offline_control']['cuda'] is False
    checks = data['offline_control']['comparisons']
    assert all(checks[k]['changed'] == 0 for k in ('f32', 'bf16', 'bfcos', 'bfsin', 'idx', 'ends'))
    assert checks['patch'] == checks['ordered']
    assert checks['patch']['changed'] == 6689 and checks['patch']['bad'] == 0
    assert checks['norm_fixed']['changed'] == 62
    for page in ('validation.md', 'validation.en.md'):
        assert (ROOT / 'docs' / page).read_text().count('../support/evidence/' + name) == 1


def test_kimi_expanded_kv_functional_scope():
    import json

    doc = ROOT / 'support/evidence/cuda-unit-319377.json'
    data = json.loads(doc.read_bytes())
    assert data['node_id'] == 'tests/test_align/test_vllm_vlm.py::test_kimi_vl'
    assert not data['baseline_accepted'] and not data['l2_passed']
    native, candidate = data['native'], data['candidate']
    assert (native['step_id'], candidate['step_id']) == ('315247.0', '319377.0')
    assert candidate['engine'] == dict(native['engine'], mla_disabled=True, attention={'backend': 'TRITON_ATTN'})
    assert native['allocated_gpu_count'] == candidate['allocated_gpu_count'] == 1
    assert native['pytest_exit'] == candidate['pytest_exit'] == 0
    assert native['usage'] == candidate['usage'] == 'UsageInfo(prompt_tokens=808, completion_tokens=64, total_tokens=872)'
    assert native['response_sha256'] != candidate['response_sha256']
    assert candidate['parent_exit_fallback_count'] == 0 and candidate['worker_exit_fallback_count'] is None
    for suffix in ('', '.en'):
        assert '#offload-319377' in (ROOT / f'docs/support{suffix}.md').read_text()
        assert f'cuda-unit-319377{suffix}.md' in (ROOT / f'docs/validation{suffix}.md').read_text()
        assert 'VLLM_MLA_DISABLE=1' in doc.with_suffix(suffix + '.md').read_text()


def test_stream_rotary_initialization_is_a_separate_control():
    import hashlib
    import json

    root = ROOT / 'support/evidence'
    data = json.loads((root / 'stream-rotary-lifecycle-20261230.json').read_bytes())
    base = json.loads((root / 'stream-adapter-comparison-20261230.json').read_bytes())
    for key in ('node', 'source_sha256', 'adapter_sha256'):
        assert data[key] == base[key]
    assert data['target_selection']['selected'] == base['comparison']['nonzero_delta'] == 196
    assert data['target_selection']['regex_order_only'] and data['acceptance_changed'] is False
    native, candidate = data['native'], data['candidate']
    assert native['config_sha256'] == candidate['config_sha256']
    assert native['helper_sha256'] == candidate['helper_sha256']
    for side, device, phase in [(native, 'meta', 'load'), (candidate, 'cpu', 'construction')]:
        assert side['tensor_device'] == side['default_device'] == side['zeros_device'] == device
        assert side['explicit_cpu'] == 'cpu'
        assert side['module_initialized_before_replacement'] == (phase == 'construction')
        assert side['calls'] == [[phase, name] for name in ('VisionRotaryEmbedding', 'Qwen2VLRotaryEmbedding')]
        assert sorted(v['shape'] for v in side['historical_buffers'].values()) == [[20], [64], [64]]
        for name, item in side['historical_buffers'].items():
            assert side['replaced'][name] and item['dtype'] == 'torch.float32'
            blank = hashlib.sha256(bytes(4 * item['shape'][0])).hexdigest()
            assert (item['sha'] == blank) == (side is candidate)


def test_ovisocr2_offline_decode_matches_pinned_assertion():
    import ast
    import hashlib
    import json

    data = json.loads((ROOT / 'support/evidence/ovisocr2-template-inputs-20261230.json').read_bytes())
    source = (ROOT / 'upstream/snapshot/tests/test_align/test_template/test_vision.py').read_bytes()
    replay = data['output_replay']
    assert data['baseline_accepted'] is False and data['gpu_count'] == 0
    assert hashlib.sha256(source).hexdigest() == replay['test_sha256']
    fn, = [n for n in ast.parse(source).body if getattr(n, 'name', None) == 'test_ovis_ocr2']
    check, = [n.test for n in fn.body if isinstance(n, ast.Assert) and isinstance(n.test, ast.Compare)
              and getattr(n.test.left, 'id', None) == 'response']
    assert isinstance(check.ops[0], ast.Eq)
    text = ast.literal_eval(check.comparators[0])
    row = replay['sides']['native']
    assert row == replay['sides']['candidate'] and row['exact'] and row['eos']
    assert row['n'] == len(text) == 480 and row['answer'] == hashlib.sha256(text.encode()).hexdigest()
    assert row['unmasked'] == 226 and row['hit'] == [226]
    cases = data['keyword_control']['cases']
    assert [c['shape'] for c in cases] == [None, [1, 933], [3, 1, 933], [4, 1, 933]]
    assert all(c['preserved'] and not c['removed'] and c['added'] == ['stopping_criteria'] for c in cases)


def test_kimi_score_report_stops_at_first_different_token():
    import json

    path = ROOT / 'support/evidence/vlm-score-319395.json'
    data = json.loads(path.read_bytes())
    assert not data['pinned_acceptance'] and not data['l2_passed']
    assert data['native']['step'] == '319395.0' and data['candidate']['step'] == '319392.0'
    assert data['candidate']['fallback'] == 0
    for side in ('native', 'candidate'):
        assert data[side]['rows'] == 64 and data[side]['matches_functional_response']
    report = data['comparison']
    assert report['first_token_difference'] == 49
    assert len(report['rows']) == report['comparable_steps'] == 50
    assert all(row['token_equal'] for row in report['rows'][:-1])
    assert not report['rows'][-1]['token_equal']
    assert report['elements'] == 50 * 163840
    assert report['outside_001'] == sum(row['outside_001'] for row in report['rows']) == 3504467
    assert report['rows'][0]['outside_001'] == 140611
    assert data['first_divergence']['candidate'] == [15.75, 15.75]
    for suffix in ('', '.en'):
        assert path.name in (path.parent / f'cuda-unit-319377{suffix}.md').read_text()


def test_keye_visual_dispatch_checks_both_directions():
    import json

    path = ROOT / 'support/evidence/keye-vision-319017.json'
    data = json.loads(path.read_bytes())
    before, after = data['records']
    assert not data['l2_passed'] and not before['accepted'] and not after['accepted']
    assert before['flash_stats_at_first_token']['misses'] == {'dtype': 54}
    assert after['flash_stats_at_first_token']['hits'] == 54
    pair = data['comparison']
    assert pair['unchanged_sdpa_scores'] == 64 * 151936
    assert pair['common_prefix_elements'] == 30 * 151936
    counts = pair['summary']
    assert counts['both'] + counts['recovered'] == 2058892
    assert counts['both'] + counts['lost'] == after['comparison']['bad'] == 2122959
    assert pair['first_token_mismatch']['ties'] == [1, 1, 1]
    assert pair['first_token_mismatch']['tokens'] == [803, 279]
    for page in ('validation.md', 'validation.en.md'):
        assert path.name in (ROOT / 'docs' / page).read_text()


def test_kimi_expanded_reference_preserves_original_comparison():
    import json

    evidence = ROOT / 'support/evidence'
    data = json.loads((evidence / 'kimi-expanded-319416.json').read_bytes())
    earlier = json.loads((evidence / data['prior_evidence']).read_bytes())
    assert data['reference']['engine'] == earlier['candidate']['engine']
    assert data['reference']['response_sha256'] == earlier['candidate']['response_sha256']
    assert not data['l2_passed'] and not data['pinned_acceptance'] and not data['pytest_rerun']
    assert data['order'] == ['319395.0', '319416.0', '319392.0']
    pair = data['matched_native_vs_candidate']
    assert pair['text_equal'] and pair['first_token_difference'] is None
    assert pair['elements'] == 64 * 163840 and pair['outside_001'] == 4179600
    assert data['native_vs_native']['first_token_difference'] == 49
    assert data['shared_steps'] == 50
    totals = data['shared_totals']
    assert totals['both'] + totals['recovered'] == earlier['comparison']['outside_001']
    assert totals['both'] + totals['lost'] == pair['common_bad'] == 3579975
    for suffix in ('', '.en'):
        assert 'kimi-expanded-319416.json' in (evidence / f'cuda-unit-319377{suffix}.md').read_text()


def test_ui_tars_archived_reply_scope():
    import json

    evidence = ROOT / 'support/evidence'
    check = json.loads((evidence / 'ui-tars-input-rotary-20261230.json').read_text())
    profile = json.loads((evidence / 'f-astra3-ui-tars-profile-20261218.json').read_text())
    assert check['node'] == profile['node_id']
    assert check['raw_sha256'] == [profile[k]['raw_log_sha256'] for k in ('native', 'jittor')]
    reply = check['archived_reply']
    assert reply['records'] == 4 and reply['templates'] == ['swift', 'jinja']
    assert reply['matched'] and reply['tokens'] == 75 and reply['last'] == reply['eos'] == 151645
    assert reply['action'] == 'click' and reply['point'] == [246, 113]
    assert reply['decoded_sha'] == '2b09624ca52dd9259b69115ce7cb3d0b73faa12358fd9f019fc547b6c32418a5'
    assert not any(reply[k] for k in ('model_forward', 'gui_executed', 'verified_cuda_scores', 'acceptance_added'))
    for page, scope in [('validation.md', 'CUDA 分数仍待核对'), ('validation.en.md', 'CUDA score parity remains unverified')]:
        line, = [s for s in (ROOT / 'docs' / page).read_text().splitlines() if 'ui-tars-input-rotary-' in s]
        assert '(246, 113)' in line and scope in line


def test_offline_vision_checks_keep_original_scope():
    import hashlib
    import json

    evidence = ROOT / 'support/evidence'
    data = json.loads((evidence / 'vision-offline-checks-276321.json').read_text())
    p, k = data['paligemma'], data['keye15']
    profile = json.loads((evidence / 'f-astra3-paligemma-profile-20261218.json').read_text())
    assert p['node'] == profile['node_id'] and p['manifest_sha256'] == profile['native']['manifest_sha256']
    assert p['steps'] == [profile[s]['step'] for s in ('native', 'jittor')]
    assert p['fields']['pixel_values'][:2] == ['torch.float32', [1, 3, 224, 224]]
    assert p['generated_ids'] == [256000, 256000, 257022, 257022, 4401, p['eos']]
    assert p['reply_sha256'] == hashlib.sha256(b'<loc0000><loc0000><loc1022><loc1022> cat').hexdigest()
    assert not (p['credit_added'] or p['model_forward'] or p['official_rerun'])
    original = json.loads((evidence / 'keye15-template-inputs-20261230.json').read_text())
    assert k['manifest_sha256'] == original['manifest_sha256'] and k['node'] == original['node']
    assert k['count'] == 854 and k['elements'] == 8696835648 and k['finite']
    assert not (k['credit_added'] or k['loaded'] or k['head_equals_embed'])
    for page, limit in [('validation.md', '未测量 CUDA 实载状态'), ('validation.en.md', 'Neither check measured CUDA')]:
        row, = [s for s in (ROOT / 'docs' / page).read_text().splitlines() if 'vision-offline-checks-276321' in s]
        assert '150,528' in row and limit in row


def test_audio_v1_reference_change():
    import json

    evidence = ROOT / 'support/evidence'
    data = json.loads((evidence / 'audio-v1-319426.json').read_text())
    prior = json.loads((evidence / data['earlier_comparison']).read_text())
    assert not any(data[k] for k in ('pinned_acceptance', 'l2_passed', 'pytest_rerun'))
    assert data['native']['step'] == '319426.0'
    assert data['candidate_step'] == prior['candidate']['step'] == '316112.0'
    assert data['native']['engine'] == prior['candidate']['engine']
    pair = data['comparison']
    assert pair['text_equal'] and pair['tokens_equal_through_eos']
    assert pair['lengths'] == [17, 17] and pair['post_eos_rows'] == [[], []]
    changes = data['reference_change']
    assert len(changes['rows']) == changes['steps'] == 17
    for key, total in changes['totals'].items():
        assert total == sum(row[key] for row in changes['rows'])
    t = changes['totals']
    assert t['persistent'] + t['resolved'] == prior['comparison']['outside_001']
    assert t['persistent'] + t['introduced'] == pair['outside_001'] == 1283823
    assert t['stable_native_outside'] == 227050
    for suffix in ('', '.en'):
        assert 'audio-v1-319426.json' in (evidence / f'cuda-unit-315681{suffix}.md').read_text()


def test_llama32_dated_prompt_scope():
    import json

    base = ROOT / 'support/evidence'
    check = json.loads((base / 'llama32-prompt-311527.json').read_text())
    assert check['node'] == 'tests/test_align/test_template/test_llm.py::test_llama'
    assert check['native_step'] == '253777.0' and not check['independent_native_trace']
    assert not check['credit_added'] and not check['elapsed_date_controlled']
    runs = {r['step']: r for r in check['steps']}
    assert len(runs) == 7 and all(r['first_ids_equal'] for r in runs.values())
    assert [runs[s]['day_id'] for s in ('311348.0', '311527.0')] == [1544, 1591]
    assert [s for s in runs if runs[s]['first_reply_equal']] == ['311527.0']
    assert check['matching_unscored_and_jinja'] == 49 and check['changed_on_repeat'] == 48
    assert check['first_changed'] == ['layer00.0', 'layer00.1']
    for suffix in ('', '.en'):
        receipt = (base / f'cuda-unit-311527{suffix}.md').read_text()
        assert 'llama32-prompt-311527.json' in receipt and '1544' in receipt and '1591' in receipt
        assert f'cuda-unit-311527{suffix}.md' in (ROOT / f'docs/validation{suffix}.md').read_text()


def test_omni_v1_tie_and_prefix_boundary():
    import json

    evidence = ROOT / 'support/evidence'
    data = json.loads((evidence / 'omni-v1-319431.json').read_text())
    old = json.loads((evidence / data['earlier_comparison']).read_text())
    assert not any(data[k] for k in ('pinned_acceptance', 'l2_passed', 'pytest_rerun'))
    assert data['native']['engine'] == old['candidate']['engine']
    a, b = data['top_scores']
    assert a['rows'][1]['tied'] == [2922]
    assert b['rows'][1]['tied'] == [1602, 2922]
    pair = data['comparison']
    assert pair['first_token_difference'] == data['first_mismatch']['index'] == 26
    assert len(pair['rows']) == 27 and not pair['text_equal']
    assert sum(r['outside_001'] for r in pair['rows']) == pair['outside_001'] == 2050207
    changes = data['reference_change']
    assert changes['steps'] == len(changes['rows']) == 13
    t = changes['totals']
    assert t['persistent'] + t['resolved'] == old['comparison']['outside_001']
    assert t['persistent'] + t['introduced'] == sum(r['outside_001'] for r in pair['rows'][:13]) == 982885
    audio = json.loads((evidence / 'audio-v1-319426.json').read_text())
    assert all(row['engine_core_forced_exit'] for row in audio['cleanup'].values())
    for suffix in ('', '.en'):
        assert 'omni-v1-319431.json' in (evidence / f'cuda-unit-315450{suffix}.md').read_text()


def test_mpo_image_archive_distinguishes_test_file_from_full_tree():
    import hashlib
    import json

    evidence = ROOT / 'support' / 'evidence'
    audit = json.loads((evidence / 'mpo-image-audit-279267.json').read_text())
    source = audit['source_review']
    decode = audit['decode_review']
    assert decode['pytest_rerun'] is False and list(decode['raw_log_sha256']) == audit['steps']
    replies = decode['both_backends']
    assert [r['generated'] for r in replies] == [29, 38]
    assert sum(r['next_inputs'] for r in replies) == 65
    assert all(r['stop'] == 151645 and not r['non_argmax'] for r in replies)
    assert replies[1]['ties'] == [[28, [100137, 151645]], [33, [105787, 116076]]]
    first, second, stop = replies[1]['scores']
    assert first['maximum'] == first['eos'] == 23.125
    assert [first['selected'], second['selected'], stop['selected']] == [100137, 105787, 151645]
    assert stop['position'] == 38 and stop['gap_to_next_distinct'] == 3.875
    test = ROOT / 'upstream' / 'snapshot' / audit['nodeid'].split('::')[0]
    assert hashlib.sha256(test.read_bytes()).hexdigest() == source['archived_test_sha256']
    assert source['candidate_staged_diff_sha256'] == 'a274084df31727babfb8c7059eb88ac1129831f5953769ed56233a33d5fa1bb7'
    assert source['model_meta_sha256'] == 'e391622fe7f782a14bd8d6764f20da65ecd6c2c3b8788b5f200b5b0a38ad3bc8'
    assert source['native_step_script_archived_in_run'] is False
    assert source['full_pinned_tree_verified'] is audit['baseline_accepted'] is False
    for name, label in [('validation.en.md', 'passed 25 input checks'), ('validation.md', '25 项输入校验均通过')]:
        assert label in (ROOT / 'docs' / name).read_text()


def test_glm4v_v1_reference_with_fixed_blocks():
    import json

    evidence = ROOT / 'support/evidence'
    data = json.loads((evidence / 'glm4v-v1-319512.json').read_text())
    old = json.loads((evidence / data['earlier_comparison']).read_text())
    assert not any(data[k] for k in ('pinned_acceptance', 'l2_passed', 'pytest_rerun'))
    assert data['native']['engine'] == old['candidate']['engine']
    assert data['native']['engine']['num_gpu_blocks_override'] == 512
    assert data['elapsed_seconds'] == 192 and data['native']['gpu_count'] == 1
    assert data['candidate_step'] == '315929.0'
    native, candidate = data['top_scores']
    assert native['rows'][0]['tied'] == [24161]
    assert candidate['rows'][0]['tied'] == [6414, 24161]
    pair = data['comparison']
    assert pair['first_token_difference'] == old['comparison']['first_token_difference'] == 50
    assert len(pair['rows']) == 51 and not pair['text_equal']
    totals = data['reference_change']['totals']
    assert totals['persistent'] + totals['resolved'] == old['comparison']['outside_001']
    assert totals['persistent'] + totals['introduced'] == pair['outside_001'] == 1613695
    assert totals['stable_native_outside'] == 171595
    for suffix in ('', '.en'):
        assert 'glm4v-v1-319512.json' in (evidence / f'cuda-unit-315396{suffix}.md').read_text()


def test_gemma3_two_step_review_keeps_native_template_boundary():
    import json

    path = ROOT / 'support/evidence/gemma3-cuda13-318867.json'
    report_data = json.loads(path.read_text())
    assert report_data['job_state'] == 'TIMEOUT' and not report_data['accepted']
    review = report_data['first_turn_prefix_review']
    assert review['additional_cuda_runs'] == 0
    assert (review['reference'], review['other_reference']) == ('Native Swift', 'Native Jinja')
    assert review['rtol'] == review['atol'] == 0.01
    rows = review['rows']
    assert [r['first'] for r in rows] == [173279, 177709]
    assert [r['identical_native_outside'] for r in rows] == [19433, 24958]
    for row in rows:
        assert len(set(row['top_tokens'].values())) == 1
        assert row['both'] == row['below'] + row['above'] + row['between']
        assert row['both'] <= min(row['first'], row['other']) <= row['size'] == 262144
        assert row['identical_native_outside'] <= min(row['identical_native'], row['both'])
        witness = row['witness']
        assert len(set(witness['candidate'])) == 1
        lo, hi = witness['native']
        gap = hi - lo - 2 * review['atol'] - (abs(lo) + abs(hi)) * review['rtol']
        assert gap > 0 and abs(gap - witness['gap']) < 1e-6


def test_qwen2_vl_matched_v2_top_five_scope():
    import json
    import math

    name = 'qwen2-vl-v2-319644.json'
    root = ROOT / 'support/evidence'
    data = json.loads((root / name).read_bytes())
    old = json.loads((root / 'qwen2-vl-v2-318315.json').read_bytes())
    assert data['node'] == old['node'] == 'tests/deploy/test_logprobs.py::test_vllm_vlm'
    assert data['native_step'] == '319644.0' and data['gpus_per_step'] == 1
    assert data['candidate_step'] == old['candidate_step'] == '318315.0'
    assert data['candidate_log_sha256'] == old['candidate_sha256']['raw.log']
    assert not data['accepted'] and not data['official_test_repeated']
    assert data['runner'] == 'V2' and data['eager'] and not data['async_scheduling']
    assert data['language_attention'] == 'TRITON_ATTN'
    assert data['native_change_stream']['compared'] == 7
    assert not data['native_change_stream']['same_tokens']
    for key, count, shared in [('nonstream', 26, 128), ('stream', 24, 117)]:
        q = data[key]
        assert q['lengths'] == [count, count] and q['same_tokens']
        assert [s['step'] for s in q['steps']] == list(range(1, count + 1))
        assert all(s['same_choice'] and 0 <= s['exact'] <= s['shared'] <= 5 for s in q['steps'])
        assert sum(s['shared'] for s in q['steps']) == shared
        assert max(s['max_abs'] for s in q['steps']) == q['peak']
    steps = data['stream']['steps'] + data['nonstream']['steps']
    assert sum(s['shared'] < 5 for s in steps) == 5
    assert round(max(s['max_abs'] for s in steps), 6) == 0.331790
    assert data['stream_step_7']['selected_by_both'] == '图片'
    for side in ('native', 'candidate'):
        a, b = data['stream_step_7'][side]['logprobs']
        assert math.isclose(a - b, data['stream_step_7'][side]['gap'])
        assert round(a - b, 3) == 1.25
    for suffix in ('', '.en'):
        assert name in (ROOT / 'docs' / f'validation{suffix}.md').read_text()


def test_qwen2_vl_quickgelu_three_way_comparison():
    import json
    import math

    root = ROOT / 'support/evidence'
    name = 'qwen2-vl-quickgelu-319688.json'
    d = json.loads((root / name).read_text())
    ref = json.loads((root / 'qwen2-vl-v2-319644.json').read_text())
    assert d['node'] == ref['node'] and d['candidate_step'] == '319688.0'
    assert d['previous_candidate_step'] == ref['candidate_step'] == '318315.0'
    assert d['native_step'] == ref['native_step'] == '319644.0'
    assert d['native_log_sha256'] == ref['native_sha256']['raw.log']
    assert d['official_source_sha256'] == ref['source_sha256']
    assert d['candidate_source_sha256'] != d['previous_source_sha256']
    assert not d['adopted'] and not d['accepted'] and not d['official_test_repeated']
    assert d['gpus_per_step'] == 1 and d['fallback_count'] == 0
    assert d['input_counters'] == [[1, 752, 26], [1, 752, 24]]
    rows = []
    for key, count in [('nonstream', 26), ('stream', 24)]:
        run = d[key]
        assert run['same_tokens'] and run['lengths'] == [count, count]
        assert [r[0] for r in run['positions']] == list(range(1, count + 1))
        for row, old in zip(run['positions'], ref[key]['steps']):
            assert 0 < row[1] <= old['shared'] and min(row[3:]) >= 0
        rows.extend(run['positions'])
    n = sum(r[1] for r in rows)
    assert n == d['three_way_shared'] == 241 and sum(not r[2] for r in rows) == 9
    assert d['old_mae'] == math.fsum(r[3] for r in rows) / n
    assert d['new_mae'] == math.fsum(r[4] for r in rows) / n
    assert d['new_mae'] > d['old_mae']
    for suffix in ('', '.en'):
        text = (ROOT / 'docs' / f'validation{suffix}.md').read_text()
        assert name in text and all(f'{d[k]:.6f}' in text for k in ('old_mae', 'new_mae'))


def test_qwen2_deploy_request_mode_witnesses():
    import json
    import struct
    from fractions import Fraction

    def bounds(score):
        bits, = struct.unpack('<I', struct.pack('<f', score))
        if score == 0:
            half_ulp = Fraction(1, 2 ** 150)
            return -half_ulp, half_ulp
        assert score < 0
        adjacent = [Fraction(struct.unpack('<f', struct.pack('<I', bits + i))[0]) for i in (1, 0, -1)]
        assert adjacent[1] == score
        return (adjacent[0] + adjacent[1]) / 2, (adjacent[1] + adjacent[2]) / 2

    base = ROOT / 'support/evidence'
    record = json.loads((base / 'deploy-request-modes-306867.json').read_text())
    assert record['nodeid'] == 'tests/deploy/test_logprobs.py::test_vllm'
    assert not record['official_rerun'] and not record['numerical_credit']
    prior = json.loads((base / record['source']).read_text())
    assert set(record['runs']) == {'274132.0', '306867.0'}
    for step, column, count in [('274132.0', 'native', 20), ('306867.0', 'candidate', 18)]:
        run = record['runs'][step]
        assert run['log_sha256'] == prior['runs'][step]['sha256'][column + '.log']
        a, b = (prior['pairs'][key] for key in ('non_stream', 'stream'))
        assert run['positions'] == len(a) == len(b) == 21
        assert run['equal_chosen_scores'] == sum(x[column] == y[column] for x, y in zip(a, b))
        positions = [item[0] for item in run['witnesses']]
        assert len(positions) == len(set(positions)) == count
        assert min(positions) == 1 and max(positions) <= 21
        for _, regular_a, stream_a, regular_b, stream_b in run['witnesses']:
            # Even the smallest streaming gap exceeds the largest regular gap.
            assert bounds(stream_a)[0] - bounds(stream_b)[1] > bounds(regular_a)[1] - bounds(regular_b)[0]


def test_padding_side_native_pass_and_resumed_inference_stay_separate():
    import json

    evidence = json.loads((ROOT / 'support/evidence/padding-mllm-282726.json').read_text())
    node = 'tests/test_align/test_padding_side.py::test_mllm'
    assert evidence['nodeid'] == node and evidence['native_pytest_passed']
    assert not evidence['jittor_pytest_passed'] and not evidence['numerical_credit']
    batch, = [b for b in report.load_records()['batches'] if b['id'] == 'astra3-padding-mllm-native-282726']
    assert batch['nodes'] == [node] and batch['backend'] == 'torch' and batch['passed'] == 1
    assert batch['torch_version'] == evidence['native_torch']
    runs = evidence['runs']
    assert runs['282726.0']['status'] == 'COMPLETED' and runs['283017.0']['exit'] == '139:0'
    assert evidence['native_equal_responses'] == [17, 15, 17, 16, 16]
    assert evidence['jittor_resumed_equal_responses'] == [16, 18, 18, 16, 18]
    for step, training, size in [('283499.0', '283017.0', 1), ('283628.0', '283017.0', 16),
                                 ('283659.0', '283471.0', 1), ('283660.0', '283471.0', 16)]:
        run = runs[step]
        assert run['checkpoint_step'] == training and run['batch'] == size
        assert run['count'] == evidence['denominator'] == 20 and run['fallback_at_receipt'] == 0


def test_transformers_dataset_full_response_count():
    import json

    data = json.loads((ROOT / 'support/evidence/cuda-unit-325739.json').read_text())
    assert data['node'] == 'tests/deploy/test_dataset.py::test_pt'
    assert data['candidate']['limit_minutes'] == 150
    assert data['comparison']['candidate_usage'] == [154531, 29872]
    assert data['comparison']['counts'] == {
        'both_empty': 477, 'native_empty_only': 37, 'candidate_empty_only': 46,
        'same_nonempty': 9, 'different_nonempty': 431}
    assert data['candidate_finish'] == {'empty_one_token_stop': 523, 'nonempty_stop': 464, 'nonempty_length': 13}


def test_padding_mllm_complete_candidate_run():
    import json

    data = json.loads((ROOT / 'support/evidence/padding-mllm-325251.json').read_text())
    assert data['node'] == 'tests/test_align/test_padding_side.py::test_mllm'
    assert data['comparison']['counts'] == [14, 15, 20, 15, 14]
    assert data['comparison']['equals_label'] == [[1, 17]] * 4
    assert data['logged_steps'] == [1, *range(5, 121, 5)]
    for side in ('left', 'right'):
        assert data['candidate'][side]['epoch'] == data['native'][side]['epoch'] == [1.0]
        assert data['max_absolute_printed_diff'][side]['learning_rate'] == 0
        checkpoint = data['checkpoints'][side]
        assert checkpoint['sha256_100'] != checkpoint['sha256_124']


def test_gpt_oss_original_rms_forward_comparison():
    import json

    name = 'gpt-oss-rms-319859.json'
    evidence = json.loads((ROOT / 'support' / 'evidence' / name).read_text())
    assert evidence['candidate_step'] == '319859.0'
    assert evidence['native_step'] == '313435.0'
    rows = evidence['per_step']
    assert len(rows) == evidence['same_prefixes'] == evidence['matching_generated_tokens'] == 128
    assert evidence['calls'] == len(rows) * 49
    assert all(old - recovered + lost == new for old, new, recovered, lost, *_ in rows)
    assert [sum(row[i] for row in rows) for i in (0, 1, 5, 6)] == [9916611, 9268067, 9913633, 9265725]
    assert max((row[4], i) for i, row in enumerate(rows, 1)) == (5.13427734375, 80)
    for suffix in ('', '.en'):
        page = (ROOT / 'docs' / f'validation{suffix}.md').read_text()
        assert name in page and '9,268,067' in page and '9,265,725' in page


def test_qwen3_vl_offline_decoding_matches_recorded_token_boundary():
    import hashlib
    import json

    evidence = ROOT / 'support' / 'evidence'
    name = 'qwen3-vl-decode-20261230.json'
    data = json.loads((evidence / name).read_text())
    records = json.loads((evidence / 'vision-template-ids-20261229.json').read_text())['records']
    record, = [row for row in records if row['node'] == data['node']]
    assert data['node'] == 'tests/test_align/test_template/test_vision.py::test_qwen3_vl'
    assert data['steps'] == [record['native'], record['jittor']] == ['271505.0', '276128.0']
    assert data['source_logs'] == record['source_logs']
    h, offline = data['historical'], data['offline']
    assert h['generation_sha'] == record['generation_sha']
    assert record['first_difference_1based'] == [[4, *h['fourth_ids']]] * 2
    assert h['fourth_ids'] == [31619, 3265] and len(h['common_ids']) == 3
    assert not any(data[k] for k in ('official_rerun', 'numerical_credit', 'pinned_credit'))
    assert not h['historical_logits']
    assert offline['mode'] == 'greedy_search' and offline['settings']['do_sample'] is False
    assert [row['size'] for row in offline['decoded']] == record['native_lengths'] == record['jittor_lengths']
    assert all(row['roundtrip'] and not row['eos'] for row in offline['decoded'])
    assert offline['fields']['input_ids'][1] == [1, 590]
    assert offline['fields']['pixel_values'][1] == [2304, 1536]
    pinned = ROOT / 'upstream' / 'snapshot'
    assert hashlib.sha256((pinned / data['node'].split('::')[0]).read_bytes()).hexdigest() == data['source_sha256']
    utils = pinned / 'source/swift/infer_engine/utils.py'
    assert hashlib.sha256(utils.read_bytes()).hexdigest() == offline['swift_utils_sha256']
    for suffix in ('.md', '.en.md'):
        assert name in (ROOT / 'docs' / ('validation' + suffix)).read_text()
        assert name in (evidence / ('f-astra3-qwen3-vl-profile-20261218' + suffix)).read_text()


def test_aligner_metric_windows_match_recorded_precision():
    import json
    from decimal import Decimal

    evidence = ROOT / 'support' / 'evidence'
    data = json.loads((evidence / 'align-window-314575.json').read_text())
    prior = json.loads((evidence / 'align-first-sample.json').read_text())
    assert len(data['runs']) == len(prior) == 4 and not data['cuda_credit']
    counts = data['training_label_counts']
    assert len(counts) == 38 and sum(counts) == 3698
    for run, log in zip(data['runs'], prior):
        assert (run['node'], run['step'], run['log']) == (log['node'], log['step'], log['log_sha256'])
        assert data['source_sha256'] == log['source']
        windows = data['windows'][run['side']]
        pairs = [pair for w in windows for pair in w['indices']]
        assert len(pairs) == 19 and sorted(i for pair in pairs for i in pair) == list(range(38))
        for w in windows:
            assert w['labels'] == [sum(counts[i] for i in pair) for pair in w['indices']]
        assert run['step5_images'] == sum(windows[-1]['images']) == (0 if run['side'] == 'native' else 4)
        assert float(run['step5_grad_norm']) == log['metrics'][1]['grad_norm']
        first = sum(windows[0]['labels'])
        for key, n in [('step1', first), ('steps2_to_5', sum(counts) - first), ('eval', 26)]:
            entry = run[key]
            assert entry['denominator'] == n
            value = Decimal(entry['display'])
            half = Decimal(1).scaleb(value.as_tuple().exponent) / 2
            assert [m for m in range(n + 1) if abs(Decimal(m) / n - value) <= half] == [entry['compatible_correct']]
    assert sum(row[0] for row in data['held_out']) == 26
    assert [r['eval']['compatible_correct'] for r in data['runs']] == [15, 3, 15, 4]


def test_got_ocr_processor_and_projection_controls():
    import hashlib
    import json

    root = ROOT / 'support/evidence'
    data = json.loads((root / 'got-ocr-inputs-275719.json').read_text())
    assert data['baseline_accepted'] is data['gpu_run'] is False
    source = ROOT / 'upstream/snapshot' / data['nodeid'].split('::')[0]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == data['test_sha256']
    assert len({item['ids'] for item in data['runs'].values()}) == 1
    for case in ('native', 'candidate'):
        item = data['inputs'][case]
        assert item['processor']['count'] == 289
        assert item['bf16_vs_patch']['neq'] == 0
    assert data['reconstructed_fp32']['total'] == 3145728
    assert data['reconstructed_fp32']['neq'] == data['slow_vs_275774']['neq'] == 0
    pairs = data['controls']
    processor = pairs['275774.0 to 275834.0']
    assert processor['patch_input']['delta']['neq'] == 9388
    assert processor['spatial'] == {'pixel': 1808, 'layer': 1808, 'layer_only': 0}
    projection = pairs['275834.0 to 279410.0']
    assert projection['patch_input']['delta']['neq'] == 0
    assert projection['patch_output']['delta']['neq'] == 476
    assert projection['patch_output']['delta']['outside_001'] == 1
    assert pairs['279410.0 to 280049.0']['patch_output']['delta']['neq'] == 0


def test_padding_side_checkpoint_comparisons_use_the_archived_adapters():
    import json
    import math

    root = ROOT / 'support/evidence'
    runs = json.loads((root / 'padding-mllm-282726.json').read_text())
    stats = json.loads((root / 'padding-mllm-deltas-283471.json').read_text())
    assert stats['nodeid'] == runs['nodeid']
    assert stats['source_sha256'] == runs['source_sha256']
    assert not any(stats[k] for k in ('gpu_run', 'baseline_accepted', 'training_rerun'))
    assert len(stats['manifest']) == len(runs['checkpoints']) == 4
    for record in runs['checkpoints']:
        side = 'native' if record['step'] == '282726.0' else 'jittor'
        item = stats['manifest'][side + '_' + record['args']['padding_side']]
        assert item['step'] == record['step'] and item['hashes'] == record['files']
        assert item['seed'] == item['data_seed'] == 42
    assert stats['modules'] == 196 and stats['checkpoint'] == 124
    assert stats['printed_example']['length'] == 147 and not stats['printed_example']['batch_verified']
    assert stats['ideal_pair_limit'] < 0.03
    assert math.isclose(stats['ideal_pair_limit'], 2 * stats['constructors']['native']['single_bound'])
    left, right, native, candidate = stats['checks']
    for row, side, count in [(left, 'left', 352554), (right, 'right', 352522)]:
        assert row['left'] == 'native_' + side and row['right'] == 'jittor_' + side
        assert row['above_003'] == [count, 0] and row['a_modules_above_003'] == 168
        assert 0.015 < row['cosine'] < 0.016
    for row in (native, candidate):
        assert row['above_003'] == [0, 0] and 0.974 < row['cosine'] < 0.976
    assert stats['constructors']['identical_a_tensors'] == 196
    for side in ('native', 'jittor'):
        init = stats['constructors'][side]
        assert init['constructor_control_only'] and init['seed'] == 42
        for pad in ('left', 'right'):
            assert init['native_' + pad]['compatible'] == 196
            assert init['jittor_' + pad]['compatible'] == 0


def test_padding_meta_constructor_control_does_not_add_cuda_credit():
    import json

    root = ROOT / 'support/evidence'
    data = json.loads((root / 'padding-mllm-meta-283471.json').read_text())
    history = json.loads((root / data['archive']).read_text())
    assert data['nodeid'] == history['nodeid'] and data['source_sha256'] == history['source_sha256']
    assert not any(data[k] for k in ('gpu_run', 'baseline_accepted', 'training_rerun'))
    assert data['different_initial_A'] == history['modules'] == 196
    native = data['constructors']['native']
    assert native['a_sha256'] == history['constructors']['shared_fp32_a_hashes_sha256']
    for side, item in data['constructors'].items():
        reference = side == 'native'
        assert (item['before'] == item['after_structure']) == reference
        assert item['cpu_visual_parameters'] == (0 if reference else 131)
        controls = item['controls']
        for key in ('empty', 'norm'):
            assert controls[key]['after'] == item['before']
        for key in ('conv', 'patch'):
            assert controls[key]['after'] == item['after_structure']
            assert controls[key]['shape'] == [1280, 3, 2, 14, 14]
            assert controls[key]['device'] == ('meta' if reference else 'cpu')
        assert controls['conv']['first'] == controls['patch']['first']
        assert (controls['conv']['first'] == controls['empty']['first']) == reference
        for tag, comparison in item['checkpoint_comparison'].items():
            assert comparison['within_0015'] == (196 if tag.startswith(side) else 0)


def test_audio_candidate_runtime_comparison():
    import json

    evidence = ROOT / 'support/evidence'
    name = 'audio-runtime-320473.json'
    data = json.loads((evidence / name).read_text())
    prior = json.loads((evidence / data['earlier_comparison']).read_text())
    assert data['node_id'] == prior['node_id']
    assert data['native_step'] == prior['native']['step']
    assert data['earlier_candidate_step'] == prior['candidate_step']
    assert data['engine'] == prior['native']['engine']
    assert data['candidate_step'] == '320473.0'
    assert data['gpu_count'] == 1 and data['fallback'] == 0
    assert not any(data[k] for k in ('pytest_rerun', 'l2_passed', 'pinned_acceptance'))
    assert data['atol'] == data['rtol'] == 0.01
    rows = data['transition']['rows']
    assert data['same_response'] and len(rows) == data['matching_tokens_through_eos'] == 17
    assert [row['position'] for row in rows] == list(range(1, 18))
    assert data['score_count'] == len(rows) * 156032
    assert max(row['max_abs_error'] for row in rows) == 0.5
    for row in rows:
        assert row['both'] + row['resolved'] == row['before']
        assert row['both'] + row['added'] == row['after']
        assert row['before'] + row['added'] <= 156032
    totals = data['transition']['totals']
    for key, value in totals.items():
        assert sum(row[key] for row in rows) == value
    assert totals['before'] == prior['comparison']['outside_001']
    assert totals['after'] == 986040
    for suffix in ('', '.en'):
        assert name in (evidence / f'cuda-unit-315681{suffix}.md').read_text()
        assert name in (ROOT / f'docs/validation{suffix}.md').read_text()



def test_keye_video_prefix_preserves_score_failure():
    import json
    node = 'tests/test_align/test_template/test_video.py::test_keye_vl_1_5'
    groups = json.loads((ROOT / 'support/accepted-unit-nodes.json').read_text())['groups']
    assert sum(g['cuda'].count(node) for g in groups.values()) == 1
    for suffix, failure in [('', '独立分数 L2 未通过'), ('.en', 'L2 check failed')]:
        doc = (ROOT / 'docs' / f'validation{suffix}.md').read_text()
        row = doc.split('id="keye-video-scores"', 1)[1].split('\n\n')[1]
        assert all(t in row for t in (failure, '280731.0', '280791.0', '2,469,520', '9,116,160'))


def test_media_v2_distinguishes_pytest_from_helper_captures():
    import hashlib
    import json
    evidence = ROOT / 'support/evidence'
    record = json.loads((evidence / 'v2-media-319512.json').read_text())
    inventory = json.loads((ROOT / 'support/accepted-unit-nodes.json').read_text())
    source = 'tests/test_align/test_vllm_vlm.py'
    assert hashlib.sha256((ROOT / 'upstream/snapshot' / source).read_bytes()).hexdigest() == record['source']
    for name, group, first, size in [('test_glm4v', 'G', 51, 151552), ('test_qwen2_5_omni', 'B', 27, 152064)]:
        node = source + '::' + name
        assert inventory['groups'][group]['cuda'].count(node) == 1
        case = record['cases'][node]
        assert case['first_different_id_step'] == first
        steps = case['pytest'] + case['separate_helper']
        assert len({r['step'] for r in steps}) == 4 and all(r['gpus'] == 1 for r in steps)
        assert all(len(r['junit_sha256']) == 64 for r in case['pytest'])
        assert all(r['finite'] == 64 * size for r in case['separate_helper'])
        assert case['separate_helper'][1]['fallback'] == 0
        assert len(case['offline_preprocess_sha256']) == 64


def test_mpo_image_pinned_pair_is_counted_once():
    import json
    pair = json.loads((ROOT / 'support/evidence/mpo-image-326461.json').read_text())
    unit = report.inputs()[0]['unit_tests']
    for level in ('additional_cuda_l1', 'additional_cuda_l2'):
        assert sum(r['nodeid'] == pair['node'] for r in unit[level]) == 1
    for suffix in ('', '.en'):
        doc = (ROOT / 'docs' / f'validation{suffix}.md').read_text()
        assert all(x in doc for x in ('323929.0', '326461.0', 'mpo-image-audit-279267.json'))


def test_mpo_video_pinned_pair_and_old_profile_stay_separate():
    import json
    evidence = ROOT / 'support/evidence'
    old = json.loads((evidence / 'mpo-video-l2-319947.json').read_text())
    pair = json.loads((evidence / 'mpo-video-324100.json').read_text())
    assert old['baseline_accepted'] is False and old['node_id'] == pair['node']
    assert set(pair['hashes']) == {'324080.0', '324100.0'}
    for suffix in ('', '.en'):
        doc = (ROOT / 'docs' / f'validation{suffix}.md').read_text()
        assert all(t in doc for t in ('mpo-video-324100.json', '324080.0', '324100.0', 'mpo-video-l2-319947'))


def test_realworldqa_requires_server_shutdown_evidence(monkeypatch):
    import json
    import pytest
    _, _, lock = report.inputs()
    inventory = json.loads((ROOT / 'support/accepted-unit-nodes.json').read_text())
    report.verify_realworldqa(lock, inventory)
    path = ROOT / 'support/evidence/realworldqa-pytest-324847.json'
    record = json.loads(path.read_text())
    record['service_shutdown_fallback'] = 1
    original = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda p: json.dumps(record) if p == path else original(p))
    with pytest.raises(ValueError, match='RealWorldQA'):
        report.verify_realworldqa(lock, inventory)


def test_dataset_deployment_needs_all_responses(monkeypatch):
    import json
    import pytest
    inventory = json.loads((ROOT / 'support/accepted-unit-nodes.json').read_text())
    report.verify_dataset_deployment(inventory)
    path = ROOT / 'support/evidence/dataset-vllm-pairs-324807.json'
    record = json.loads(path.read_text())
    record['pairs'][1]['candidate']['nonempty_choices'] = 999
    original = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda p: json.dumps(record) if p == path else original(p))
    with pytest.raises(ValueError, match='batch responses'):
        report.verify_dataset_deployment(inventory)

def test_lora_aligner_matched_batches():
    import hashlib
    import json
    evidence = ROOT / 'support/evidence'
    result = json.loads((evidence / 'aligner-326553.json').read_text())
    source = ROOT / 'upstream/snapshot/tests/train/test_freeze.py'
    assert result['source_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result['node'] == 'tests/train/test_freeze.py::test_lora_aligner'
    native, candidate = result['runs']
    assert [native['step'], candidate['step']] == ['326472.0', '326553.0']
    assert native['global_step'] == candidate['global_step'] == 5
    assert native['gpu_count'] == candidate['gpu_count'] == 1
    assert result['initial_parameter_tensors'] == 734 and result['initial_buffers'] == 3
    assert result['frozen_visual_dtype_matches_after_cast'] == 131
    assert result['fallback'] == result['outside'] == result['zero_mask_mismatches'] == 0
    assert result['input_mismatches'] == result['nonfinite'] == 0
    assert result['eval_batches'] == 2 and result['samples'] == [38, 2]
    assert result['atol'] == result['rtol'] == 0.01
    replay = result['adamw_gpu_replay']
    assert replay['step'] == '327048.0' and replay['gpu_count'] == 1 and replay['fallback'] == 0
    assert replay['microbatch_indices'] == [3, 7, 11, 15, 18]
    assert replay['weight_max_abs_by_backend'] == {'native': [0] * 5, 'candidate': [0] * 5}
    for moment in ('exp_avg', 'exp_avg_sq'):
        assert len(replay[moment]) == 5
        for update in replay[moment]:
            assert update['zero_disagreements'] == 0
            assert 0 <= update['max_tolerance_fraction'] <= 1
            assert 0 <= update['max_abs'] < 0.001
    assert len(result['microbatches']) == 19
    for row in result['microbatches']:
        a, b = row['loss']
        assert abs(a - b) <= 0.01 + 0.01 * abs(a)
        assert 0 <= row['grad_max_abs'] <= 0.01
        assert 0 <= row['parameter_max_abs'] <= 0.01
    for run in result['runs']:
        assert run['initial_to_final_changed'] == result['trainable_elements'] == 151552
        assert run['history'][-2]['eval_token_acc'] == 15 / 26
        assert re.fullmatch('[0-9a-f]{64}', run['adapter_sha256'])
    for suffix in ('', '.en'):
        page = (ROOT / f'docs/validation{suffix}.md').read_text()
        assert f'cuda-unit-326553{suffix}.md' in page


def test_gemma3n_audio_accepts_template_only():
    import hashlib
    import json
    proof = json.loads((ROOT / 'support/evidence/gemma3n-audio-324916.json').read_text())
    node = 'tests/test_align/test_template/test_audio.py::test_gemma3n'
    assert proof['nodeid'] == node
    src = ROOT / 'upstream/snapshot' / node.split('::')[0]
    assert hashlib.sha256(src.read_bytes()).hexdigest() == proof['source_sha']
    groups = json.loads((ROOT / 'support/accepted-unit-nodes.json').read_text())['groups']
    assert sum(g['cuda'].count(node) for g in groups.values()) == 1
    assert proof['reply_count'] == 4 and proof['all_scores_finite']
    assert proof['runs'][1]['fallback'] == 0
    assert [r['outside'] for r in proof['score_diagnostics']] == [4185208, 4185208]
    for suffix, failure in [('', '独立分数 L2 未通过'), ('.en', 'L2 check failed')]:
        page = (ROOT / 'docs' / f'validation{suffix}.md').read_text()
        row = page.split('id="gemma3n-audio-scores"', 1)[1].split('\n\n')[1]
        assert all(t in row for t in (failure, '283176.0', '324916.0', '4,185,208', '11,545,600'))


def test_glm41_image_template_quality():
    import hashlib
    import json
    proof = json.loads((ROOT / 'support/evidence/glm41-image-329914.json').read_text())
    node = 'tests/test_align/test_template/test_vision.py::test_glm4_1v'
    assert proof['nodeid'] == node
    src = ROOT / 'upstream/snapshot' / node.split('::')[0]
    assert hashlib.sha256(src.read_bytes()).hexdigest() == proof['source_sha']
    groups = json.loads((ROOT / 'support/accepted-unit-nodes.json').read_text())['groups']
    assert sum(g['cuda'].count(node) for g in groups.values()) == 1
    assert proof['previous']['step'] == '329760.0'
    assert proof['before_zero'] == proof['restored'] == 96
    assert proof['runs'][1]['fallback'] == 0
    for row in proof['runs']:
        assert row['backends'] == ['swift', 'jinja']
        assert len(row['responses']) == 2 and len(set(row['responses'])) == 1
        assert row['pytest_exit'] == 0 and row['count'] == 1
    for suffix in ('', '.en'):
        page = (ROOT / f'docs/validation{suffix}.md').read_text()
        assert f'glm41-image-329914{suffix}.md' in page
