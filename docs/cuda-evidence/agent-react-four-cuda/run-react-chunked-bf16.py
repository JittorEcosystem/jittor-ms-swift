import torch
from accelerate.utils import operations
from chunked_react_loss import per_token_loss_func
from swift import sft_main
from swift.trainers import seq2seq_trainer

convert_to_fp32 = operations.convert_to_fp32
seen = False

def retain_model_logits(output):
    global seen
    logits = getattr(output, 'logits', None)
    if not isinstance(logits, torch.Tensor):
        return convert_to_fp32(output)
    if not seen:
        print('REACT_MODEL_LOGITS', logits.dtype, logits.device, flush=True)
        seen = True
    return type(output)(**{
        key: value if key == 'logits' else convert_to_fp32(value)
        for key, value in output.items()
    })

operations.convert_to_fp32 = retain_model_logits
seq2seq_trainer.per_token_loss_func = per_token_loss_func
sft_main()
