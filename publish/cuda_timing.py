"""OPTIONAL: requires PyTorch and an NVIDIA CUDA device. Not run by default.
Measures a matrix multiplication with CUDA events after warmup.
No claim that this predicts full-model or service latency.
"""
import json
import platform
import statistics
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. Use the CPU experiments; this exercise is optional.')
x=torch.randn(128,4096,device='cuda',dtype=torch.float16)
w=torch.randn(4096,4096,device='cuda',dtype=torch.float16)
with torch.inference_mode():
    for _ in range(10):result=x@w
    torch.cuda.synchronize()
    durations=[]
    for _ in range(30):
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        start.record();result=x@w;end.record();end.synchronize()
        durations.append(start.elapsed_time(end))
print(json.dumps({'provenance':'measured','device':torch.cuda.get_device_name(),
 'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'platform':platform.platform(),
 'dtype':'float16','shape':[[128,4096],[4096,4096]],'clock':'CUDA events',
 'scope':'matmul device interval, including any device work within event boundaries; excludes input transfer',
 'warmup':10,'repetitions':30,'duration_ms':durations,'median_ms':statistics.median(durations)},indent=2))
