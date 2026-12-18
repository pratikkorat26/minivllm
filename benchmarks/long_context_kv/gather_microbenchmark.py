import torch

def old(k,v,t,S,bs):
 p=torch.arange(S,device=t.device); ids=t[:,p//bs].clamp_min(0); offsets=p%bs
 return k[ids,:,offsets,:].transpose(1,2),v[ids,:,offsets,:].transpose(1,2)
def blocks(k,v,t,S,bs):
 ids=t[:,:((S+bs-1)//bs)].clamp_min(0)
 def gather(x):
  y=x[ids].permute(0,2,1,3,4)
  return y.reshape(t.shape[0],x.shape[1],-1,x.shape[-1])[:,:,:S,:]
 return gather(k),gather(v)
for B,S in [(1,8192),(128,1024),(256,128)]:
 bs=16; G=4; D=128; N=B*(S//bs); k=torch.randn(N,G,bs,D,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k);t=torch.randperm(N,device='cuda').reshape(B,-1)
 ref=old(k,v,t,S,bs); out=blocks(k,v,t,S,bs); print('shape',B,S,'exact',all(torch.equal(x,y) for x,y in zip(ref,out)), 'strides',ref[0].stride(),out[0].stride(),flush=True)
 for name,fn in [('old',old),('block',blocks)]:
  f=torch.compile(fn,mode='reduce-overhead');
  for i in range(5): f(k,v,t,S,bs)
  torch.cuda.synchronize(); a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
  for i in range(100): f(k,v,t,S,bs)
  b.record();b.synchronize(); print(name,round(a.elapsed_time(b)*10,2),'us',flush=True)
 del k,v,t,ref,out
