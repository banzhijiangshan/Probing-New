import json
import os
import statistics
from pathlib import Path
import time

import torch
import probing

package = str(Path(probing.__file__).resolve())
assert package.startswith(os.environ["EXPECTED_PROBING_ROOT"] + "/"), package

from probing.profiling.torch import install_hooks
from probing.profiling.torch_probe import TorchProbe, TorchProbeConfig

torch.manual_seed(145)
torch.set_num_threads(1)
net = torch.nn.Sequential(torch.nn.Linear(1024, 2048), torch.nn.ReLU(), torch.nn.Linear(2048, 1024)).to('npu', dtype=torch.float16)
x = torch.randn(512, 1024, dtype=torch.float16).npu()
opt = torch.optim.SGD(net.parameters(), lr=0.0001)
if os.environ['BENCH_MODE'] != 'off':
    probe = TorchProbe(TorchProbeConfig.parse('0.01,backward=on'))
    install_hooks(m=net, opt=opt, tracer=probe, backward=True)
def run(n):
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        opt.zero_grad()
        loss = net(x).float().square().mean()
        loss.backward()
        opt.step()
    torch.npu.synchronize()
    return (time.perf_counter()-start)*1000/n, loss.item()
run(40)
samples = [run(100) for _ in range(9)]
print('BENCH', json.dumps(dict(package=package, mode=os.environ['BENCH_MODE'], ms=[v for v,_ in samples], median_ms=statistics.median(v for v,_ in samples), loss=samples[-1][1])),flush=True)
