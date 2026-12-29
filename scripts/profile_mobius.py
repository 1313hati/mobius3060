import sys, time, torch
from transformers import AutoModel
from torch.profiler import profile, ProfilerActivity
sys.path.insert(0, "/home/hati/code/llmlab/research-log/mobius-1-flash/scripts")
from triton_int4_v2 import int4_mm2
MODEL="/mnt/ssd/llmlab/models/mobius-1-flash-int4"
TEXT=("Order 40-2217 was placed on 3 December by a customer in Hamburg for a grey desk lamp at 39 euros. It arrived on 9 December with a cracked shade. The customer needs it for a birthday on Saturday and asks for either an express replacement or a refund. The support agent has already confirmed the photo of the damage and the order number. The customer wrote: 'I want my money back today or a new lamp by Friday.' ")*12
Q={"team":{"type":"choice","instructions":"Which team should answer?","criteria":{"returns":"Damaged or wrong goods","billing":"Invoices and payments"}},"upset":{"type":"noul","instructions":"Is the customer upset?"}}
model=AutoModel.from_pretrained(MODEL, trust_remote_code=True, device_map="cuda", extensions=False)
qmod=sys.modules[[m for m in sys.modules if m.endswith('mobius_quant')][0]]
Int4=qmod.Int4
def product(self,x,_=None):
    return int4_mm2(x,self.weight_packed,self.weight_scale,self.out,self.group,block_m=min(128,max(16,x.reshape(-1,x.shape[-1]).shape[0])),block_n=128,block_k=64,num_warps=8)
Int4.product=product
model.decide(TEXT,Q); torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
    t0=time.time(); model.decide(TEXT,Q); torch.cuda.synchronize(); print('wall',round(time.time()-t0,3))
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25))
print('--- self cpu time top')
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20))
