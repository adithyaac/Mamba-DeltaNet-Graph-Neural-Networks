import argparse
import bisect
import collections
import json
import os

import numpy as np

from src.common import load_config
from src.part1.data import read_split

LENGTH_EDGES = [0, 64, 256, 1024, 4096, 10 ** 9]
HEAD = 256
FIRST = 64


def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def train_overlap(cfg, splits):
    path = os.path.join(cfg["results_dir"], "prefix_overlap.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cached = json.load(f)
        if all(s in cached for s in splits):
            return cached
    golds = {s: read_split(cfg["data_root"], s) for s in splits}
    with open(os.path.join(cfg["data_root"], "train", "cleaned.jsonl"), encoding="utf-8") as f:
        heads = sorted(json.loads(line)["text"][:HEAD] + "\0" for line in f)
    long_heads = collections.defaultdict(list)
    out = {}
    for s, (ids, _, plain) in golds.items():
        best = []
        for k, v in enumerate(plain):
            j = bisect.bisect_left(heads, v[:HEAD])
            m = max(common_prefix(v, heads[i]) for i in (j - 1, j) if 0 <= i < len(heads))
            if m >= HEAD:
                long_heads[v[:HEAD]].append((s, k))
            best.append(min(m, HEAD))
        out[s] = best
    if long_heads:
        with open(os.path.join(cfg["data_root"], "train", "cleaned.jsonl"), encoding="utf-8") as f:
            for line in f:
                t = json.loads(line)["text"]
                for s, k in long_heads.get(t[:HEAD], ()):
                    out[s][k] = max(out[s][k], common_prefix(golds[s][2][k], t))
    out = {s: dict(zip(golds[s][0], out[s])) for s in splits}
    os.makedirs(cfg["results_dir"], exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out


def matches(p, g):
    eq = np.zeros(len(g), dtype=bool)
    n = min(len(p), len(g))
    if n:
        eq[:n] = np.frombuffer(p[:n].encode("latin-1"), np.uint8) == np.frombuffer(g[:n].encode("latin-1"), np.uint8)
    return eq


def analyse(preds, gold, overlap):
    seen_hit = seen_n = unseen_hit = unseen_n = 0
    space_seen = space_unseen = 0
    by_len = collections.defaultdict(lambda: [0, 0, 0])
    full = [0, 0]
    pos_hit, pos_n, pos_space = np.zeros(FIRST), np.zeros(FIRST), np.zeros(FIRST)
    for i, g in gold.items():
        eq = matches(preds.get(i, ""), g)
        lcp = overlap.get(i, 0)
        is_space = np.frombuffer(g.encode("latin-1"), np.uint8) == 32
        k = min(FIRST, len(g))
        pos_hit[:k] += eq[:k]
        pos_n[:k] += 1
        pos_space[:k] += is_space[:k]
        seen_hit += int(eq[:lcp].sum())
        seen_n += min(lcp, len(g))
        unseen_hit += int(eq[lcp:].sum())
        unseen_n += max(0, len(g) - lcp)
        space_seen += int(is_space[:lcp].sum())
        space_unseen += int(is_space[lcp:].sum())
        b = int(np.searchsorted(LENGTH_EDGES, len(g), side="right") - 1)
        by_len[b][0] += int(eq.sum())
        by_len[b][1] += len(g)
        by_len[b][2] += 1
        if lcp >= len(g):
            full[0] += int(eq.sum() == len(g))
            full[1] += 1
    return {
        "seen_prefix_chars": seen_n,
        "seen_prefix_accuracy": seen_hit / seen_n if seen_n else None,
        "seen_prefix_space_baseline": space_seen / seen_n if seen_n else None,
        "unseen_chars": unseen_n,
        "unseen_accuracy": unseen_hit / unseen_n if unseen_n else None,
        "unseen_space_baseline": space_unseen / unseen_n if unseen_n else None,
        "fully_seen_messages": full[1],
        "fully_seen_exact_match": full[0] / full[1] if full[1] else None,
        "accuracy_by_message_length": [
            {"from": LENGTH_EDGES[b], "to": LENGTH_EDGES[b + 1], "messages": v[2], "chars": v[1], "accuracy": v[0] / v[1]}
            for b, v in sorted(by_len.items())],
        "accuracy_at_position": [round(float(h / n), 4) for h, n in zip(pos_hit, pos_n) if n],
        "space_baseline_at_position": [round(float(s / n), 4) for s, n in zip(pos_space, pos_n) if n],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/part1/cipher.yaml")
    parser.add_argument("--splits", nargs="*", default=["validation", "test"])
    parser.add_argument("--models", nargs="*", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    overlap = train_overlap(cfg, args.splits)
    report = {}
    for split in args.splits:
        ids, _, plain = read_split(cfg["data_root"], split)
        gold = dict(zip(ids, plain))
        for name in args.models or list(cfg["models"].keys()):
            path = os.path.join(cfg["output_dir"], name, f"{split}_decrypt.jsonl")
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                preds = {r["id"]: r["text"] for r in map(json.loads, f)}
            res = analyse(preds, gold, overlap[split])
            report.setdefault(name, {})[split] = res
            lens = " ".join(f"[{e['from']},{e['to']}):{e['accuracy']:.3f}" for e in res["accuracy_by_message_length"])
            print(f"{name:11s} {split:10s} seen-prefix acc={res['seen_prefix_accuracy']:.3f} "
                  f"(space {res['seen_prefix_space_baseline']:.3f}, {res['seen_prefix_chars']} chars) "
                  f"unseen acc={res['unseen_accuracy']:.3f} (space {res['unseen_space_baseline']:.3f}) | by length {lens}", flush=True)
    with open(os.path.join(cfg["results_dir"], "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
