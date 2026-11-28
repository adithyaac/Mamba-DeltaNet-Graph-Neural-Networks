import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    bv = np.frombuffer(b.encode("latin-1"), dtype=np.uint8)
    idx = np.arange(len(b) + 1)
    prev = idx.copy()
    for i, ch in enumerate(a.encode("latin-1"), start=1):
        sub = prev[:-1] + (bv != ch)
        cur = np.empty_like(prev)
        cur[0] = i
        cur[1:] = np.minimum(sub, prev[1:] + 1)
        cur = np.minimum.accumulate(cur - idx) + idx
        prev = cur
    return int(prev[-1])


def text_metrics(preds, golds):
    correct = pred_len = gold_len = max_len = 0
    word_correct = word_max = 0
    lev_total = 0
    exact = 0
    for p, g in zip(preds, golds):
        n = min(len(p), len(g))
        if n:
            correct += int((np.frombuffer(p[:n].encode("latin-1"), np.uint8) == np.frombuffer(g[:n].encode("latin-1"), np.uint8)).sum())
        pred_len += len(p)
        gold_len += len(g)
        max_len += max(len(p), len(g))
        pw, gw = p.split(" "), g.split(" ")
        word_correct += sum(a == b for a, b in zip(pw, gw))
        word_max += max(len(pw), len(gw))
        lev_total += levenshtein(p, g)
        exact += p == g
    precision = correct / pred_len if pred_len else 0.0
    recall = correct / gold_len if gold_len else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "char_accuracy": correct / max_len if max_len else 0.0,
        "word_accuracy": word_correct / word_max if word_max else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "levenshtein_mean": lev_total / len(golds),
        "levenshtein_per_char": lev_total / gold_len if gold_len else 0.0,
        "exact_match": exact / len(golds),
    }


def position_accuracy(preds, golds, edges):
    hits = np.zeros(len(edges) - 1)
    totals = np.zeros(len(edges) - 1)
    for p, g in zip(preds, golds):
        n = min(len(p), len(g))
        eq = np.zeros(len(g), dtype=bool)
        if n:
            eq[:n] = np.frombuffer(p[:n].encode("latin-1"), np.uint8) == np.frombuffer(g[:n].encode("latin-1"), np.uint8)
        pos = np.arange(len(g))
        b = np.searchsorted(edges, pos, side="right") - 1
        valid = (b >= 0) & (b < len(edges) - 1)
        np.add.at(hits, b[valid], eq[valid])
        np.add.at(totals, b[valid], 1)
    return [{"from": int(edges[i]), "to": int(edges[i + 1]), "chars": int(totals[i]),
             "accuracy": float(hits[i] / totals[i]) if totals[i] else None} for i in range(len(edges) - 1)]


def mamba_scan_flops(model, length):
    total = 0
    for m in model.modules():
        if m.__class__.__name__ == "MambaMixer":
            total += 9 * length * m.inner * m.state
    return total


@torch.no_grad()
def count_flops(model, length, device):
    model.eval()
    tokens = torch.randint(2, 50, (1, length), device=device)
    counter = FlopCounterMode(display=False)
    with counter:
        model(tokens)
    matmul = counter.get_total_flops()
    scan = mamba_scan_flops(model, length)
    return {"sequence_length": length, "flops_total": int(matmul + scan), "flops_per_token": (matmul + scan) / length,
            "flops_matmul": int(matmul), "flops_scan_elementwise": int(scan)}
