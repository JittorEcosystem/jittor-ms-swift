"""Use the snapshot's own chat template for DeepSeek R1 tool conversations."""
from swift.agent_template import BaseAgentTemplate

def configure(template):
    assert template.template_meta.template_type=='deepseek_r1'
    assert template._agent_template is None and not template.is_training
    assert template.tokenizer.chat_template and 'tool▁outputs▁begin' in template.tokenizer.chat_template
    original=template._preprocess_tools
    def preprocess(inputs):
        if not inputs.tools:
            return original(inputs)
        assert isinstance(inputs.tools,list) and all(isinstance(x,dict) for x in inputs.tools)
        inputs.tools=[BaseAgentTemplate.wrap_tool(t) for t in inputs.tools]
    template._preprocess_tools=preprocess
    template.template_backend='jinja'
