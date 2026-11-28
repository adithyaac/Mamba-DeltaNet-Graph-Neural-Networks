import json
import os

import numpy as np
import torch

NULL_SYMBOLS = "!'+,-./:;<=>?[]_{}"
CIPHER_SYMBOLS = " !'+,-./0123456789:;<=>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]_abcdefghijklmnopqrstuvwxyz{}"
PLAIN_SYMBOLS = " abcdefghijklmnopqrstuvwxyz"
PAD_ID, UNK_ID = 0, 1
VOCAB_SIZE = len(CIPHER_SYMBOLS) + 2
NULL_LABEL = len(PLAIN_SYMBOLS)
NUM_LABELS = len(PLAIN_SYMBOLS) + 1
IGNORE = -100

_CIPHER_IDS = {ch: i + 2 for i, ch in enumerate(CIPHER_SYMBOLS)}
_PLAIN_IDS = {ch: i for i, ch in enumerate(PLAIN_SYMBOLS)}
_NULLS = set(NULL_SYMBOLS)


def encode_cipher(text):
    return np.array([_CIPHER_IDS.get(ch, UNK_ID) for ch in text], dtype=np.int64)


def align_labels(cipher, plain):
    labels = np.empty(len(cipher), dtype=np.int64)
    j = 0
    for i, ch in enumerate(cipher):
        if ch in _NULLS:
            labels[i] = NULL_LABEL
        else:
            if j >= len(plain):
                return None
            labels[i] = _PLAIN_IDS[plain[j]]
            j += 1
    return labels if j == len(plain) else None


def decode_labels(labels):
    return "".join(PLAIN_SYMBOLS[l] for l in labels if l != NULL_LABEL)


def resolve_split(root, split):
    path = os.path.join(root, split)
    if os.path.isdir(path):
        cipher = os.path.join(path, "cipher.jsonl")
        if not os.path.exists(cipher):
            files = sorted(f for f in os.listdir(path) if f.endswith(".jsonl") and "clean" not in f)
            if not files:
                raise FileNotFoundError(f"no cipher jsonl in {path}")
            cipher = os.path.join(path, next((f for f in files if "cipher" in f), files[0]))
        return cipher, os.path.join(path, "cleaned.jsonl")
    for candidate in (path, path + ".jsonl"):
        if os.path.isfile(candidate):
            return candidate, None
    raise FileNotFoundError(path)


def read_split(root, split):
    cipher_path, plain_path = resolve_split(root, split)
    with open(cipher_path, encoding="utf-8") as f:
        cipher = [json.loads(line) for line in f if line.strip()]
    ids = [c["id"] for c in cipher]
    texts = [c["ciphertext"] for c in cipher]
    plain = None
    if plain_path and os.path.exists(plain_path):
        with open(plain_path, encoding="utf-8") as f:
            lookup = {}
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    lookup[rec["id"]] = rec["text"]
        plain = [lookup[i] for i in ids]
    return ids, texts, plain


def build_windows(root, split, window, cache_dir=None, limit=None):
    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, f"{split}_w{window}_n{limit or 'all'}.npz")
        if os.path.exists(cache):
            z = np.load(cache)
            return z["tokens"], z["labels"], z["lengths"]
    cipher_path, plain_path = resolve_split(root, split)
    tokens, labels, lengths = [], [], []
    skipped = 0
    with open(cipher_path, encoding="utf-8") as fc, open(plain_path, encoding="utf-8") as fp:
        for n, (lc, lp) in enumerate(zip(fc, fp)):
            if limit and n >= limit:
                break
            c, p = json.loads(lc), json.loads(lp)
            if c["id"] != p["id"]:
                raise ValueError(f"id mismatch {c['id']} {p['id']}")
            raw = c["ciphertext"][:window]
            letters = sum(ch not in _NULLS for ch in raw)
            if len(c["ciphertext"]) <= window and letters != len(p["text"]):
                skipped += 1
                continue
            lab = align_labels(raw, p["text"][:letters])
            if lab is None:
                skipped += 1
                continue
            tok = encode_cipher(raw)
            row_t = np.zeros(window, dtype=np.uint8)
            row_l = np.full(window, IGNORE, dtype=np.int8)
            row_t[:len(tok)] = tok
            row_l[:len(tok)] = lab[:window]
            tokens.append(row_t)
            labels.append(row_l)
            lengths.append(len(tok))
    if skipped:
        print(f"{split}: skipped {skipped} misaligned messages", flush=True)
    tokens, labels, lengths = np.stack(tokens), np.stack(labels), np.array(lengths, dtype=np.int32)
    if cache:
        np.savez(cache, tokens=tokens, labels=labels, lengths=lengths)
    return tokens, labels, lengths


class BucketSampler:
    def __init__(self, lengths, window, token_budget, boundaries, seed):
        self.rng = np.random.default_rng(seed)
        self.window = window
        self.token_budget = token_budget
        edges = sorted(set([b for b in boundaries if b < window] + [window]))
        self.buckets = []
        lo = 0
        for hi in edges:
            idx = np.where((lengths > lo) & (lengths <= hi))[0]
            if len(idx):
                self.buckets.append((hi, idx))
            lo = hi
        weights = np.array([np.minimum(lengths[idx], hi).sum() for hi, idx in self.buckets], dtype=np.float64)
        self.probs = weights / weights.sum()

    def sample(self):
        b = self.rng.choice(len(self.buckets), p=self.probs)
        hi, idx = self.buckets[b]
        size = max(1, self.token_budget // hi)
        return self.rng.choice(idx, size=min(size, len(idx)), replace=False), hi


def make_batch(tokens, labels, lengths, idx, device):
    width = int(lengths[idx].max())
    x = torch.from_numpy(tokens[idx, :width].astype(np.int64)).to(device)
    y = torch.from_numpy(labels[idx, :width].astype(np.int64)).to(device)
    return x, y
