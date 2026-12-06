"""Load the checkpoint's chat-template metadata using Transformers 4.51."""
from transformers.models.siglip.processing_siglip import SiglipProcessor

siglip_init = SiglipProcessor.__init__

def init_with_chat_template(self, *args, chat_template=None, **kwargs):
    siglip_init(self, *args, **kwargs)
    if chat_template is not None:
        self.chat_template = chat_template

SiglipProcessor.__init__ = init_with_chat_template
