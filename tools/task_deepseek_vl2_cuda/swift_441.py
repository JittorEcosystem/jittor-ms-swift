"""Preserve tokenizer assignment from Transformers 4.41 Trainer."""
from swift.trainers.mixin import SwiftMixin

SwiftMixin.tokenizer = SwiftMixin.tokenizer.setter(
    lambda self, tokenizer: setattr(self, "processing_class", tokenizer)
)
