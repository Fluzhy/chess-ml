"""Device selection and GPU detection.

    python -m training.device          # report what this machine has + a speed benchmark
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time

import torch


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    torch.set_num_threads(os.cpu_count() or 1)
    return torch.device("cpu")


def nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        return subprocess.run([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


NO_GPU_HELP = """
No GPU is usable by PyTorch here. Options:
  1. Train on this CPU with a small model (e.g. 6 blocks x 64 filters) and a few million
     positions. Run `python -m training.device --bench` for a time estimate.
  2. If this machine HAS a GPU but PyTorch can't see it, install the matching build:
       NVIDIA: pip install torch --index-url https://download.pytorch.org/whl/cu126
       AMD Radeon (e.g. RX 9060 XT) on Windows: AMD's ROCm PyTorch wheels, see
         https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html
       (ROCm builds expose the GPU as torch.cuda, so no code changes are needed.)
  3. Use a free/cheap cloud GPU: Google Colab (free T4, sessions up to a few hours),
     Kaggle notebooks (free T4/P100, ~30 h/week), or a rented GPU (vast.ai, RunPod,
     Lambda: roughly $0.2-0.5/hour for an RTX 3090/4090). A T4 is typically 10-30x faster
     than a laptop CPU for this network.
"""


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        kind = f"AMD ROCm/HIP {torch.version.hip}" if getattr(torch.version, "hip", None) else "NVIDIA CUDA"
        return f"device: {kind} GPU {p.name} ({p.total_memory / 2**30:.1f} GB)"
    if device.type == "mps":
        return "device: Apple GPU (MPS)"
    smi = nvidia_smi()
    msg = f"device: CPU ({os.cpu_count()} threads)"
    if smi:
        msg += f"\nnote: nvidia-smi reports a GPU ({smi}) but this PyTorch build can't use it (CPU-only build?)"
    return msg + NO_GPU_HELP


def benchmark(device: torch.device, configs=((6, 64), (8, 96), (10, 128)), batch: int = 256, iters: int = 10):
    from engine.model import ChessNet, count_params
    import torch.nn.functional as F

    print(f"\nTraining-speed benchmark on {device} (batch {batch}):")
    results = []
    for blocks, filters in configs:
        model = ChessNet(blocks, filters).to(device)
        opt = torch.optim.AdamW(model.parameters(), 1e-3)
        x = torch.randn(batch, 20, 8, 8, device=device)
        tp = torch.randint(0, 4672, (batch,), device=device)
        tv = torch.randint(0, 3, (batch,), device=device)
        for i in range(iters + 3):
            if i == 3:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t = time.time()
            p, v = model(x)
            loss = F.cross_entropy(p, tp) + F.cross_entropy(v, tv)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        rate = batch * iters / (time.time() - t)
        results.append((blocks, filters, count_params(model), rate))
        hours_per_10m = 10e6 / rate / 3600
        print(f"  {blocks:>2} blocks x {filters:>3} filters ({count_params(model) / 1e6:.2f} M params): "
              f"{rate:8,.0f} positions/s  -> {hours_per_10m:6.1f} h per 10 M positions seen")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    d = pick_device(args.device)
    print(describe_device(d))
    smi = nvidia_smi()
    print(f"nvidia-smi: {smi or 'not found'}")
    print(f"torch {torch.__version__}, CUDA build: {torch.version.cuda or 'none'}, "
          f"ROCm/HIP build: {getattr(torch.version, 'hip', None) or 'none'}")
    if args.bench:
        benchmark(d)


if __name__ == "__main__":
    main()
