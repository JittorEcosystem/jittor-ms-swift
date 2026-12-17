"""Optional InternLM3 profile for the checkpoint with no default system prompt."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest


def check_config(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != '5700c8c5bc4dc5892b89b5c5bb7e7194c1683e1ee7124dc6d64d37116404c1a9':
        raise ValueError('Unexpected InternLM3 tokenizer configuration')
    if json.loads(data)['use_default_system_prompt'] is not False:
        raise ValueError('Default prompt is enabled by the tokenizer')


@pytest.fixture(autouse=True)
def internlm3_profile():
    from swift.model.constant import LLMModelType
    from swift.model.model_arch import ModelArch
    from swift.model.model_meta import MODEL_MAPPING
    from swift.model.register import register_model
    from swift.template.constant import LLMTemplateType
    from swift.template.register import TEMPLATE_MAPPING, register_template
    from swift.template.templates.utils import ChatmlTemplateMeta

    check_config(Path(os.environ['E_INTERNLM3_JITTOR_MODEL_DIR']) / 'tokenizer_config.json')
    name = LLMModelType.internlm3
    old = MODEL_MAPPING[name]
    template = LLMTemplateType.internlm3
    if old.template != LLMTemplateType.internlm2 or template in TEMPLATE_MAPPING:
        raise ValueError('Unexpected InternLM3 registration')
    # The model's own Jinja template renders only the supplied messages.
    # Retain ChatML's system_prefix for callers supplying an explicit message.
    register_template(ChatmlTemplateMeta(template, default_system=None))
    try:
        register_model(replace(old, template=template, model_arch=ModelArch.llama), exist_ok=True)
        if MODEL_MAPPING[name].model_arch is not old.model_arch:
            raise ValueError('InternLM3 model architecture changed')
        yield
    finally:
        MODEL_MAPPING[name] = old
        del TEMPLATE_MAPPING[template]
