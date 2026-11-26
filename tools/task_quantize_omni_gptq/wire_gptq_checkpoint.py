from pathlib import Path
import sys

p = Path(sys.argv[1])
source = p.read_text()
a = '''        quantizers = {}
        for i, block in enumerate(tqdm(blocks, desc=f"Quantizing {self.block_name_to_quantize} blocks ")):
            logger.info'''
b = '''        quantizers = {}
        from gptq_layer_checkpoint import restore, save
        assert self.cache_block_outputs
        start, layer_inputs, layer_input_kwargs = restore(
            blocks, self.block_name_to_quantize, layer_inputs, layer_input_kwargs, quantizers
        )
        for i, block in enumerate(tqdm(blocks, desc=f"Quantizing {self.block_name_to_quantize} blocks ")):
            if i < start:
                continue
            logger.info'''
c = '''            torch.cuda.empty_cache()
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()

        if self.bits == 4:'''
d = '''            save(i, blocks, self.block_name_to_quantize, layer_inputs, layer_input_kwargs, quantizers)
            torch.cuda.empty_cache()
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()

        if self.bits == 4:'''
assert source.count(a) == source.count(c) == 1
p.write_text(source.replace(a, b).replace(c, d))
