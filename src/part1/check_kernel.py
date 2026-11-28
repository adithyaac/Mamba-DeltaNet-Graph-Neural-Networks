import torch
import torch.nn.functional as F

from src.common import load_config
from src.part1.models import CipherModel, selective_scan, set_scan
from src.part1.triton_scan import selective_scan_triton


def rel(a, b):
    return ((a - b).abs().max() / (b.abs().max() + 1e-6)).item()


def check_op(b, l, d, n, dt_scale, device):
    g = torch.Generator(device="cpu").manual_seed(b * 1000 + l + d)
    u = torch.randn(b, l, d, generator=g)
    delta = torch.rand(b, l, d, generator=g) * dt_scale
    A = -torch.exp(torch.randn(d, n, generator=g))
    B, C = torch.randn(b, l, n, generator=g), torch.randn(b, l, n, generator=g)
    D = torch.randn(d, generator=g)
    w = torch.randn(b, l, d, generator=g)
    ins = [u, delta, A, B, C, D]
    ref_in = [t.double().to(device).requires_grad_() for t in ins]
    ker_in = [t.float().to(device).requires_grad_() for t in ins]
    y_ref = selective_scan(*ref_in)
    g_ref = torch.autograd.grad((y_ref * w.double().to(device)).sum(), ref_in)
    y_ker = selective_scan_triton(*ker_in)
    g_ker = torch.autograd.grad((y_ker * w.to(device)).sum(), ker_in)
    errs = [rel(y_ker.double(), y_ref)] + [rel(a.double(), r) for a, r in zip(g_ker, g_ref)]
    with torch.no_grad():
        errs.append(rel(selective_scan_triton(*[t.detach() for t in ker_in]).double(), y_ref))
    return errs


def main():
    device = torch.device("cuda")
    names = ["y", "du", "ddelta", "dA", "dB", "dC", "dD", "y_nograd"]
    worst = 0.0
    for b, l, d, n, s in [(1, 1, 32, 16, 0.1), (2, 7, 40, 16, 0.1), (3, 64, 96, 16, 1.0), (2, 300, 70, 16, 5.0),
                          (4, 512, 512, 16, 0.1), (2, 129, 64, 8, 2.0)]:
        errs = check_op(b, l, d, n, s, device)
        worst = max(worst, max(errs))
        print(f"b={b} l={l:3d} d={d:3d} n={n:2d} dt_scale={s}: " + " ".join(f"{k}={e:.1e}" for k, e in zip(names, errs)), flush=True)
    cfg = load_config("config/part1/cipher.yaml")
    mcfg = {**cfg["model_defaults"], **cfg["models"]["mamba"], "scan": "sequential"}
    torch.manual_seed(0)
    model = CipherModel("mamba", mcfg).to(device)
    model.grad_checkpoint = True
    model.train()
    x = torch.randint(2, 83, (4, 200), device=device)
    y = torch.randint(0, 28, (4, 200), device=device)
    grads = {}
    for scan in ("sequential", "triton"):
        set_scan(model, scan)
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).reshape(-1, 28), y.reshape(-1))
        loss.backward()
        grads[scan] = (loss.item(), {k: p.grad.clone() for k, p in model.named_parameters()})
    loss_diff = abs(grads["sequential"][0] - grads["triton"][0])
    grad_err = max(rel(grads["triton"][1][k], grads["sequential"][1][k]) for k in grads["sequential"][1])
    worst = max(worst, loss_diff, grad_err)
    print(f"full mamba model (checkpointed): loss diff {loss_diff:.1e}, worst parameter-gradient rel err {grad_err:.1e}", flush=True)
    print("KERNEL CHECK PASSED" if worst < 1e-3 else f"KERNEL CHECK FAILED (worst {worst:.1e})", flush=True)


if __name__ == "__main__":
    main()
