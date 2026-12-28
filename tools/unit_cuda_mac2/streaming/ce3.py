import torch,candidate_ce as token_ce
from transformers.loss.loss_utils import ForCausalLMLoss,LOSS_MAPPING
torch.manual_seed(112)
token_ce.install()
for dtype in (torch.float32,torch.bfloat16):
 for n,v in [(64,89),(65,89),(143,127),(66,152064)]:
  x=torch.randn(2,n,v,dtype=dtype,requires_grad=True)
  labels=torch.randint(0,v,(2,n))
  labels[:,:9]=-100
  labels[:,n//2]=-100
  for count in (None,torch.tensor(203)):
   vals=[]
   for fn in (ForCausalLMLoss,LOSS_MAPPING['ForCausalLM']):
    loss=fn(x,labels,v,num_items_in_batch=count)
    grad,=torch.autograd.grad(loss*0.125,x)
    vals.append((loss.detach(),grad))
   for a,b in zip(*vals):torch.testing.assert_close(a,b,rtol=0,atol=0)
   print('exact loss and gradient',dtype,n,v,count)
print('PASS 16 loss and gradient pairs')
