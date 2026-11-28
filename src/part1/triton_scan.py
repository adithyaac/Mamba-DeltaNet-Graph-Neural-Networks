import torch
import triton
import triton.language as tl

BLOCK_D = 32


@triton.jit
def _scan_fwd(u_ptr, dt_ptr, a_ptr, b_ptr, c_ptr, d_ptr, y_ptr, h_ptr, L, DIM,
              N: tl.constexpr, BLOCK: tl.constexpr, SAVE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK + tl.arange(0, BLOCK)
    offs_n = tl.arange(0, N)
    mask_d = offs_d < DIM
    mask_dn = mask_d[:, None]
    a = tl.load(a_ptr + offs_d[:, None] * N + offs_n[None, :], mask=mask_dn, other=0.0)
    skip = tl.load(d_ptr + offs_d, mask=mask_d, other=0.0)
    h = tl.zeros((BLOCK, N), dtype=tl.float32)
    for t in range(0, L):
        row = (pid_b * L + t).to(tl.int64)
        u = tl.load(u_ptr + row * DIM + offs_d, mask=mask_d, other=0.0)
        dt = tl.load(dt_ptr + row * DIM + offs_d, mask=mask_d, other=0.0)
        bv = tl.load(b_ptr + row * N + offs_n)
        cv = tl.load(c_ptr + row * N + offs_n)
        h = tl.exp(dt[:, None] * a) * h + (dt * u)[:, None] * bv[None, :]
        y = tl.sum(h * cv[None, :], axis=1) + skip * u
        tl.store(y_ptr + row * DIM + offs_d, y, mask=mask_d)
        if SAVE:
            tl.store(h_ptr + (row * DIM + offs_d)[:, None] * N + offs_n[None, :], h, mask=mask_dn)


@triton.jit
def _scan_bwd(u_ptr, dt_ptr, a_ptr, b_ptr, c_ptr, d_ptr, h_ptr, dy_ptr,
              du_ptr, ddt_ptr, da_ptr, db_ptr, dc_ptr, dd_ptr, L, DIM,
              N: tl.constexpr, BLOCK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK + tl.arange(0, BLOCK)
    offs_n = tl.arange(0, N)
    mask_d = offs_d < DIM
    mask_dn = mask_d[:, None]
    a = tl.load(a_ptr + offs_d[:, None] * N + offs_n[None, :], mask=mask_dn, other=0.0)
    skip = tl.load(d_ptr + offs_d, mask=mask_d, other=0.0)
    dh = tl.zeros((BLOCK, N), dtype=tl.float32)
    da_acc = tl.zeros((BLOCK, N), dtype=tl.float32)
    dd_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, L):
        t = L - 1 - i
        row = (pid_b * L + t).to(tl.int64)
        u = tl.load(u_ptr + row * DIM + offs_d, mask=mask_d, other=0.0)
        dt = tl.load(dt_ptr + row * DIM + offs_d, mask=mask_d, other=0.0)
        dy = tl.load(dy_ptr + row * DIM + offs_d, mask=mask_d, other=0.0)
        bv = tl.load(b_ptr + row * N + offs_n)
        cv = tl.load(c_ptr + row * N + offs_n)
        h = tl.load(h_ptr + (row * DIM + offs_d)[:, None] * N + offs_n[None, :], mask=mask_dn, other=0.0)
        has_prev = (tl.zeros((BLOCK, N), dtype=tl.int32) + t) > 0
        h_prev = tl.load(h_ptr + ((row - 1) * DIM + offs_d)[:, None] * N + offs_n[None, :],
                         mask=mask_dn & has_prev, other=0.0)
        dh += dy[:, None] * cv[None, :]
        tl.atomic_add(dc_ptr + row * N + offs_n, tl.sum(dy[:, None] * h, axis=0))
        decay = tl.exp(dt[:, None] * a)
        g = dh * h_prev * decay
        ddt = tl.sum(g * a, axis=1) + tl.sum(dh * bv[None, :], axis=1) * u
        du = tl.sum(dh * bv[None, :], axis=1) * dt + dy * skip
        tl.atomic_add(db_ptr + row * N + offs_n, tl.sum(dh * (dt * u)[:, None], axis=0))
        tl.store(ddt_ptr + row * DIM + offs_d, ddt, mask=mask_d)
        tl.store(du_ptr + row * DIM + offs_d, du, mask=mask_d)
        da_acc += g * dt[:, None]
        dd_acc += dy * u
        dh = dh * decay
    tl.atomic_add(da_ptr + offs_d[:, None] * N + offs_n[None, :], da_acc, mask=mask_dn)
    tl.atomic_add(dd_ptr + offs_d, dd_acc, mask=mask_d)


def scan_forward(u, delta, A, B, C, D, save):
    u, delta, A, B, C, D = (t.float().contiguous() for t in (u, delta, A, B, C, D))
    b, l, dim = u.shape
    n = A.shape[1]
    y = torch.empty_like(u)
    hs = torch.empty(b, l, dim, n, device=u.device, dtype=torch.float32) if save else y
    grid = (b, triton.cdiv(dim, BLOCK_D))
    _scan_fwd[grid](u, delta, A, B, C, D, y, hs, l, dim, N=n, BLOCK=BLOCK_D, SAVE=save)
    return y, (u, delta, A, B, C, D, hs)


class SelectiveScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, delta, A, B, C, D):
        y, saved = scan_forward(u, delta, A, B, C, D, True)
        ctx.save_for_backward(*saved)
        return y

    @staticmethod
    def backward(ctx, dy):
        u, delta, A, B, C, D, hs = ctx.saved_tensors
        dy = dy.float().contiguous()
        b, l, dim = u.shape
        n = A.shape[1]
        du, ddelta = torch.empty_like(u), torch.empty_like(delta)
        dA, dD = torch.zeros_like(A), torch.zeros_like(D)
        dB, dC = torch.zeros_like(B), torch.zeros_like(C)
        grid = (b, triton.cdiv(dim, BLOCK_D))
        _scan_bwd[grid](u, delta, A, B, C, D, hs, dy, du, ddelta, dA, dB, dC, dD, l, dim, N=n, BLOCK=BLOCK_D)
        return du, ddelta, dA, dB, dC, dD


def selective_scan_triton(u, delta, A, B, C, D):
    if torch.is_grad_enabled() and any(t.requires_grad for t in (u, delta, A, B, C, D)):
        return SelectiveScan.apply(u, delta, A, B, C, D)
    return scan_forward(u, delta, A, B, C, D, False)[0]
