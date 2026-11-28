import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.part1.data import NUM_LABELS, PAD_ID, VOCAB_SIZE


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


def mlp_hidden(dim):
    return int(math.ceil(8 * dim / 3 / 16) * 16)


class CausalDepthwiseConv(nn.Module):
    def __init__(self, channels, kernel):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(channels, channels, kernel, groups=channels, padding=kernel - 1)

    def forward(self, x):
        return self.conv(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)


def rope_tables(length, dim, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    ang = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout

    def forward(self, x):
        b, l, d = x.shape
        q, k, v = self.qkv(x).view(b, l, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        cos, sin = rope_tables(l, self.head_dim, x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.ones(l, l, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.dropout(scores.softmax(-1), self.dropout, self.training)
        return self.out((attn @ v).transpose(1, 2).reshape(b, l, d))


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, heads, dropout)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, mlp_hidden(dim))
        self.dropout = dropout

    def forward(self, x):
        x = x + F.dropout(self.attn(self.norm1(x)), self.dropout, self.training)
        return x + F.dropout(self.mlp(self.norm2(x)), self.dropout, self.training)


def selective_scan(u, delta, A, B, C, D):
    b, l, d = u.shape
    h = u.new_zeros(b, d, A.shape[1])
    ys = []
    for t in range(l):
        dt = delta[:, t].unsqueeze(-1)
        h = torch.exp(dt * A) * h + (dt * u[:, t].unsqueeze(-1)) * B[:, t].unsqueeze(1)
        ys.append((h * C[:, t].unsqueeze(1)).sum(-1))
    return torch.stack(ys, dim=1) + u * D


def prefix_scan(a, b):
    length = a.shape[1]
    step = 1
    while step < length:
        b = torch.cat([b[:, :step], a[:, step:] * b[:, :-step] + b[:, step:]], dim=1)
        a = torch.cat([a[:, :step], a[:, step:] * a[:, :-step]], dim=1)
        step *= 2
    return a, b


def selective_scan_parallel(u, delta, A, B, C, D, chunk):
    b, l, d = u.shape
    h = u.new_zeros(b, d, A.shape[1])
    ys = []
    for s in range(0, l, chunk):
        dt = delta[:, s:s + chunk].unsqueeze(-1)
        decay, inject = prefix_scan(torch.exp(dt * A), dt * u[:, s:s + chunk].unsqueeze(-1) * B[:, s:s + chunk].unsqueeze(2))
        hs = inject + decay * h.unsqueeze(1)
        ys.append((hs * C[:, s:s + chunk].unsqueeze(2)).sum(-1))
        h = hs[:, -1]
    return torch.cat(ys, dim=1) + u * D


class MambaMixer(nn.Module):
    def __init__(self, dim, state, expand, conv, scan_chunk=64, scan="parallel", dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        inner = expand * dim
        self.inner = inner
        self.state = state
        self.scan_chunk = scan_chunk
        self.scan = scan
        self.dt_rank = math.ceil(dim / 16)
        self.in_proj = nn.Linear(dim, 2 * inner, bias=False)
        self.conv = CausalDepthwiseConv(inner, conv)
        self.x_proj = nn.Linear(inner, self.dt_rank + 2 * state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, inner, bias=True)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, state + 1, dtype=torch.float32)).repeat(inner, 1))
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, dim, bias=False)

    def forward(self, x):
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self.conv(u))
        dt, B, C = self.x_proj(u).split([self.dt_rank, self.state, self.state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log)
        if self.scan == "triton" and u.is_cuda:
            from src.part1.triton_scan import selective_scan_triton
            y = selective_scan_triton(u, delta, A, B, C, self.D)
        elif self.scan == "parallel":
            y = selective_scan_parallel(u, delta, A, B, C, self.D, self.scan_chunk)
        else:
            y = selective_scan(u, delta, A, B, C, self.D)
        return self.out_proj(y * F.silu(z))


class MambaBlock(nn.Module):
    def __init__(self, dim, state, expand, conv, dropout, scan_chunk=64, scan="parallel"):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.mixer = MambaMixer(dim, state, expand, conv, scan_chunk, scan)
        self.dropout = dropout

    def forward(self, x):
        return x + F.dropout(self.mixer(self.norm(x)), self.dropout, self.training)


def delta_rule_recurrent(q, k, v, beta):
    b, h, l, dk = q.shape
    S = q.new_zeros(b, h, dk, v.shape[-1])
    out = []
    for t in range(l):
        kt, vt, bt = k[:, :, t], v[:, :, t], beta[:, :, t, None]
        err = vt - torch.einsum("bhk,bhkv->bhv", kt, S)
        S = S + torch.einsum("bhk,bhv->bhkv", kt, bt * err)
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], S))
    return torch.stack(out, dim=2)


def delta_rule_chunkwise(q, k, v, beta, chunk):
    b, h, l, dk = q.shape
    dv = v.shape[-1]
    pad = (-l) % chunk
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        beta = F.pad(beta, (0, pad))
    n = q.shape[2] // chunk
    q, k, v = (t.view(b, h, n, chunk, -1) for t in (q, k, v))
    beta = beta.view(b, h, n, chunk)
    eye = torch.eye(chunk, device=q.device, dtype=q.dtype)
    a = (beta.unsqueeze(-1) * (k @ k.transpose(-2, -1))).tril(-1)
    T = torch.linalg.solve_triangular(eye + a, torch.diag_embed(beta), upper=False, unitriangular=True)
    w, u = T @ k, T @ v
    causal = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    S = q.new_zeros(b, h, dk, dv)
    out = []
    for i in range(n):
        qi, ki = q[:, :, i], k[:, :, i]
        ui = u[:, :, i] - w[:, :, i] @ S
        inner = (qi @ ki.transpose(-2, -1)).masked_fill(~causal, 0.0)
        out.append(qi @ S + inner @ ui)
        S = S + ki.transpose(-2, -1) @ ui
    return torch.stack(out, dim=2).view(b, h, n * chunk, dv)[:, :, :l]


class DeltaNetMixer(nn.Module):
    def __init__(self, dim, heads, conv, chunk):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.chunk = chunk
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.b_proj = nn.Linear(dim, heads, bias=False)
        self.q_conv = CausalDepthwiseConv(dim, conv)
        self.k_conv = CausalDepthwiseConv(dim, conv)
        self.v_conv = CausalDepthwiseConv(dim, conv)
        self.o_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def split(self, t):
        b, l, _ = t.shape
        return t.view(b, l, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x, recurrent=False):
        b, l, d = x.shape
        q = self.split(F.silu(self.q_conv(self.q_proj(x))))
        k = self.split(F.silu(self.k_conv(self.k_proj(x))))
        v = self.split(F.silu(self.v_conv(self.v_proj(x))))
        q, k = F.normalize(q, p=2, dim=-1), F.normalize(k, p=2, dim=-1)
        beta = torch.sigmoid(self.b_proj(x)).transpose(1, 2)
        if recurrent:
            o = delta_rule_recurrent(q, k, v, beta)
        else:
            o = delta_rule_chunkwise(q, k, v, beta, self.chunk)
        o = self.o_norm(o).transpose(1, 2).reshape(b, l, d)
        return self.o_proj(o)


class DeltaNetBlock(nn.Module):
    def __init__(self, dim, heads, conv, chunk, dropout):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.mixer = DeltaNetMixer(dim, heads, conv, chunk)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, mlp_hidden(dim))
        self.dropout = dropout

    def forward(self, x):
        x = x + F.dropout(self.mixer(self.norm1(x)), self.dropout, self.training)
        return x + F.dropout(self.mlp(self.norm2(x)), self.dropout, self.training)


def build_blocks(kind, cfg):
    d, drop = cfg["dim"], cfg["dropout"]
    mamba = lambda: MambaBlock(d, cfg["state"], cfg["expand"], cfg["conv"], drop, cfg.get("scan_chunk", 64), cfg.get("scan", "parallel"))
    delta = lambda: DeltaNetBlock(d, cfg["heads"], cfg["conv"], cfg["chunk"], drop)
    if kind == "transformer":
        return [TransformerBlock(d, cfg["heads"], drop) for _ in range(cfg["layers"])]
    if kind == "mamba":
        return [mamba() for _ in range(cfg["layers"])]
    if kind == "deltanet":
        return [delta() for _ in range(cfg["layers"])]
    if kind == "hybrid":
        blocks = []
        for _ in range(cfg["layers"]):
            blocks += [mamba(), delta()]
        return blocks
    raise ValueError(kind)


class CipherModel(nn.Module):
    def __init__(self, kind, cfg):
        super().__init__()
        self.kind = kind
        self.cfg = dict(cfg)
        self.embed = nn.Embedding(VOCAB_SIZE, cfg["dim"], padding_idx=PAD_ID)
        self.blocks = nn.ModuleList(build_blocks(kind, cfg))
        self.norm = RMSNorm(cfg["dim"])
        self.head = nn.Linear(cfg["dim"], NUM_LABELS)
        self.grad_checkpoint = False

    def forward(self, tokens):
        x = self.embed(tokens)
        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.head(self.norm(x))


def set_scan(model, scan):
    model.cfg["scan"] = scan
    for m in model.modules():
        if isinstance(m, MambaMixer):
            m.scan = scan


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
