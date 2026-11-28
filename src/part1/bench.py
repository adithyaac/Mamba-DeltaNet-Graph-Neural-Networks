import argparse
import time

import torch
import torch.nn.functional as F

from src.common import get_device, load_config
from src.part1.models import CipherModel, set_scan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/part1/cipher.yaml")
    parser.add_argument("--models", nargs="*", default=["mamba", "hybrid"])
    parser.add_argument("--scans", nargs="*", default=["sequential", "triton"])
    parser.add_argument("--token_budgets", nargs="*", type=int, default=None)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = get_device(args.device)
    length = cfg["window"]
    for name in args.models:
        mcfg = {**cfg["model_defaults"], **cfg["models"][name]}
        model = CipherModel(mcfg["kind"], mcfg).to(device)
        model.grad_checkpoint = bool(mcfg.get("grad_checkpoint", False))
        model.train()
        for budget in args.token_budgets or [cfg["token_budget"]]:
            batch = budget // length
            x = torch.randint(2, 83, (batch, length), device=device)
            y = torch.randint(0, 28, (batch, length), device=device)
            for scan in args.scans:
                set_scan(model, scan)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                times = []
                try:
                    for i in range(args.steps + 1):
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        t = time.time()
                        loss = F.cross_entropy(model(x).reshape(-1, 28), y.reshape(-1))
                        loss.backward()
                        model.zero_grad(set_to_none=True)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        if i:
                            times.append(time.time() - t)
                except torch.OutOfMemoryError:
                    model.zero_grad(set_to_none=True)
                    print(f"{name:11s} {scan:10s} tokens={budget:6d} out of memory", flush=True)
                    continue
                step = sum(times) / len(times)
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else float("nan")
                print(f"{name:11s} {scan:10s} tokens={budget:6d} {step:.3f} s/step {budget / step:9.0f} tok/s "
                      f"peak_mem={mem:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
