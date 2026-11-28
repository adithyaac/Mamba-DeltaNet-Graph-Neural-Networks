import argparse
import json
import os
import time

import numpy as np
import torch

from src.common import get_device, load_config, load_env
from src.part1.data import decode_labels, encode_cipher, read_split, resolve_split
from src.part1.metrics import count_flops, position_accuracy, text_metrics
from src.part1.models import CipherModel, count_parameters


def load_model(name, cfg, device, local, ckpt_dir=None):
    if local:
        path = os.path.join(ckpt_dir or cfg["checkpoint_dir"], name, "best.pt")
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(cfg["hf_repos"][name], "model.pt")
    state = torch.load(path, map_location=device, weights_only=False)
    model = CipherModel(state["kind"], state["model_cfg"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model


@torch.no_grad()
def predict_window(model, tokens, window, device):
    length = len(tokens)
    if length <= window:
        return model(torch.from_numpy(tokens).unsqueeze(0).to(device))[0].argmax(-1).cpu().numpy()
    stride = window // 2
    starts = list(range(0, length - window, stride)) + [length - window]
    out = np.empty(length, dtype=np.int64)
    batch = torch.from_numpy(np.stack([tokens[s:s + window] for s in starts])).to(device)
    preds = torch.cat([model(batch[i:i + 16]).argmax(-1) for i in range(0, len(starts), 16)]).cpu().numpy()
    filled = 0
    for s, p in zip(starts, preds):
        keep_from = filled - s
        out[filled:s + window] = p[keep_from:]
        filled = s + window
    return out


@torch.no_grad()
def predict_full(model, seqs, token_budget, device):
    order = np.argsort([len(s) for s in seqs])
    out = [None] * len(seqs)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * len(seqs[order[j]]) <= token_budget:
            j += 1
        idx = order[i:j]
        width = max(len(seqs[k]) for k in idx)
        batch = np.zeros((len(idx), width), dtype=np.int64)
        for r, k in enumerate(idx):
            batch[r, :len(seqs[k])] = seqs[k]
        pred = model(torch.from_numpy(batch).to(device)).argmax(-1).cpu().numpy()
        for r, k in enumerate(idx):
            out[k] = pred[r, :len(seqs[k])]
        i = j
    return out


def decrypt(model, texts, cfg, device):
    seqs = [encode_cipher(t) for t in texts]
    if model.kind == "transformer":
        labels = [predict_window(model, s, cfg["window"], device) for s in seqs]
    else:
        labels = predict_full(model, seqs, cfg["infer_token_budget"], device)
    return [decode_labels(l) for l in labels]


def write_jsonl(path, ids, texts):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, t in zip(ids, texts):
            f.write(json.dumps({"id": i, "text": t}) + "\n")


def run_split(model, name, split, root, cfg, device, out_path):
    ids, texts, gold = read_split(root, split)
    t0 = time.time()
    preds = decrypt(model, texts, cfg, device)
    elapsed = time.time() - t0
    write_jsonl(out_path, ids, preds)
    result = {"messages": len(ids), "seconds": elapsed}
    if gold is not None:
        result.update(text_metrics(preds, gold))
        result["accuracy_by_position"] = position_accuracy(preds, gold, cfg["position_edges"])
    print(f"[{name}] {split}: " + " ".join(f"{k}={v:.4f}" for k, v in result.items() if isinstance(v, float)), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/part1/cipher.yaml")
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--splits", nargs="*", default=["validation", "test"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--ckpt_dir", default=None)
    args = parser.parse_args()
    load_env()
    cfg = load_config(args.config)
    device = get_device(args.device)
    out_dir = cfg["output_dir"]
    if args.heldout:
        model = load_model(cfg["final_model"], cfg, device, args.local, args.ckpt_dir)
        path = os.path.join(out_dir, f"heldout_result_{cfg['roll_number']}.jsonl")
        result = run_split(model, cfg["final_model"], cfg["heldout_split"], cfg["heldout_root"], cfg, device, path)
        os.makedirs(cfg["results_dir"], exist_ok=True)
        with open(os.path.join(cfg["results_dir"], "heldout_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({"model": cfg["final_model"], **result}, f, indent=2)
        print(f"wrote {path}", flush=True)
        return
    names = args.models or list(cfg["models"].keys())
    metrics_path = os.path.join(cfg["results_dir"], "metrics.json")
    report = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as f:
            report = json.load(f)
    for name in names:
        model = load_model(name, cfg, device, args.local, args.ckpt_dir)
        entry = {"kind": model.kind, "parameters": count_parameters(model),
                 "flops": count_flops(model, cfg["flops_length"], device)}
        for split in args.splits:
            try:
                resolve_split(cfg["data_root"], split)
            except FileNotFoundError:
                print(f"skipping {split}: no data under {cfg['data_root']}", flush=True)
                continue
            per_model = os.path.join(out_dir, name, f"{split}_decrypt.jsonl")
            entry[split] = run_split(model, name, split, cfg["data_root"], cfg, device, per_model)
            if name == cfg["final_model"]:
                write_jsonl(os.path.join(out_dir, f"{split}_decrypt.jsonl"), *read_jsonl(per_model))
        report[name] = entry
        os.makedirs(cfg["results_dir"], exist_ok=True)
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"wrote {metrics_path}", flush=True)


def read_jsonl(path):
    ids, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            ids.append(rec["id"])
            texts.append(rec["text"])
    return ids, texts


if __name__ == "__main__":
    main()
