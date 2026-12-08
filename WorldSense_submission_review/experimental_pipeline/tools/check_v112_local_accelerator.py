"""Read local Torch accelerator availability and test one small allocation."""
import json,time,torch
result=dict(torch=torch.__version__,mps_built=torch.backends.mps.is_built(),mps_available=torch.backends.mps.is_available(),cuda_available=torch.cuda.is_available())
if result['mps_available']:
 start=time.monotonic();x=torch.randn(1024,1024,device='mps');value=float((x@x.T).mean().cpu());torch.mps.synchronize();result.update(mps_allocation_passed=True,seconds=time.monotonic()-start,finite=bool(torch.isfinite(torch.tensor(value))))
print(json.dumps(result,indent=2))
