import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch_geometric.datasets import UPFD
from torch_geometric.loader import DataLoader

from src.common import get_device, init_wandb, load_config, load_env, set_seed
from src.part2.models import build_model

METRICS = ["accuracy", "precision", "recall", "f1"]


def load_splits(root, name, feature):
    return {split: UPFD(root, name, feature, split) for split in ["train", "val", "test"]}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    for data in loader:
        data = data.to(device)
        preds.append(model(data).argmax(-1).cpu())
        labels.append(data.y.cpu())
    p = torch.cat(preds).numpy()
    y = torch.cat(labels).numpy()
    return {
        "accuracy": float(accuracy_score(y, p)),
        "precision": float(precision_score(y, p, zero_division=0)),
        "recall": float(recall_score(y, p, zero_division=0)),
        "f1": float(f1_score(y, p, zero_division=0)),
    }


def model_config(cfg, model_name):
    return {**cfg, **(cfg.get("model_overrides") or {}).get(model_name, {})}


def run_one(model_name, feature, seed, splits, cfg, device, use_wandb, log):
    cfg = model_config(cfg, model_name)
    set_seed(seed)
    loaders = {
        "train": DataLoader(splits["train"], batch_size=cfg["batch_size"], shuffle=True),
        "val": DataLoader(splits["val"], batch_size=cfg["eval_batch_size"]),
        "test": DataLoader(splits["test"], batch_size=cfg["eval_batch_size"]),
    }
    model = build_model(model_name, splits["train"].num_features, cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    patience = cfg.get("patience")
    tag = f"es{patience}" if patience else f"e{cfg['max_epochs']}"
    run = init_wandb(use_wandb, cfg["wandb_project"], f"{model_name}-{feature}-{tag}-s{seed}",
                     {**cfg, "model": model_name, "feature": feature, "seed": seed},
                     group=f"{model_name}-{feature}-{tag}")
    best_f1, best_epoch, best_state = -1.0, -1, None
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        total, count = 0.0, 0
        for data in loaders["train"]:
            data = data.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(data), data.y)
            loss.backward()
            optimizer.step()
            total += loss.item() * data.num_graphs
            count += data.num_graphs
        val = evaluate(model, loaders["val"], device)
        if val["f1"] > best_f1:
            best_f1, best_epoch = val["f1"], epoch
            best_state = copy.deepcopy(model.state_dict())
        if run is not None:
            run.log({"epoch": epoch, "train_loss": total / count, **{f"val_{k}": v for k, v in val.items()}})
        if patience and epoch - best_epoch >= patience:
            break
    stopped_epoch = epoch
    hit_limit = not (patience and stopped_epoch - best_epoch >= patience)
    model.load_state_dict(best_state)
    test = evaluate(model, loaders["test"], device)
    if run is not None:
        run.summary.update({"best_epoch": best_epoch, "stopped_epoch": stopped_epoch, "hit_epoch_limit": hit_limit,
                            "best_val_f1": best_f1, **{f"test_{k}": v for k, v in test.items()}})
        run.finish()
    log(f"{model_name:6s} {feature:8s} seed={seed} best_epoch={best_epoch:4d} stopped={stopped_epoch:4d}"
        f"{' HIT_LIMIT' if hit_limit else ''} val_f1={best_f1:.4f} "
        + " ".join(f"{k}={v:.4f}" for k, v in test.items()))
    return {"seed": seed, "lr": cfg["lr"], "dropout": cfg["dropout"], "best_epoch": best_epoch,
            "stopped_epoch": stopped_epoch, "hit_epoch_limit": hit_limit, "best_val_f1": best_f1, "test": test}


def summarise(runs):
    out = {}
    for k in METRICS:
        vals = np.array([r["test"][k] for r in runs])
        out[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/part2/gnn.yaml")
    parser.add_argument("--ta", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    load_env()
    cfg = load_config(args.config)
    if not os.path.exists(cfg["tuned_overrides"]):
        raise FileNotFoundError(f"{cfg['tuned_overrides']} not found; run `uv run python -m src.part2.tune` first")
    cfg["model_overrides"] = load_config(cfg["tuned_overrides"])
    missing = [m for m in cfg["architecture"]["models"] if m not in cfg["model_overrides"]]
    if missing:
        raise ValueError(f"{cfg['tuned_overrides']} has no tuned settings for {missing}")
    device = get_device(args.device)
    os.makedirs(cfg["output_dir"], exist_ok=True)
    os.makedirs(cfg["results_dir"], exist_ok=True)
    os.makedirs(cfg["log_dir"], exist_ok=True)
    suffix = "_ta" if args.ta else ""
    log_path = os.path.join(cfg["log_dir"], f"gnn{suffix}_{time.strftime('%Y%m%d_%H%M%S')}.log")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"device={device}")
    experiments = [("part_a", m, cfg["architecture"]["feature"]) for m in cfg["architecture"]["models"]]
    experiments += [("part_b", cfg["ablation"]["model"], f) for f in cfg["ablation"]["features"]]

    datasets, done, full = {}, {}, {"part_a": {}, "part_b": {}}
    for section, model_name, feature in experiments:
        key = model_name if section == "part_a" else feature
        if (model_name, feature) in done:
            full[section][key] = done[(model_name, feature)]
            log(f"reusing {model_name}/{feature} for {section}")
            continue
        if feature not in datasets:
            datasets[feature] = load_splits(cfg["data_root"], cfg["dataset"], feature)
        runs = [run_one(model_name, feature, s, datasets[feature], cfg, device, args.wandb, log) for s in cfg["seeds"]]
        entry = {"model": model_name, "feature": feature, "runs": runs, "summary": summarise(runs)}
        done[(model_name, feature)] = entry
        full[section][key] = entry
        s = entry["summary"]
        log(f"[{section}] {key}: " + " ".join(f"{k}={s[k]['mean']:.4f}±{s[k]['std']:.4f}" for k in METRICS))

    limited = [f"{e['model']}/{e['feature']}/s{r['seed']}" for e in done.values() for r in e["runs"] if r["hit_epoch_limit"]]
    log(f"runs that hit the epoch limit: {len(limited)} {limited}")
    means = {sec: {k: {m: v["summary"][m]["mean"] for m in METRICS} for k, v in full[sec].items()} for sec in full}
    with open(os.path.join(cfg["output_dir"], f"results{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(means, f, indent=2)
    with open(os.path.join(cfg["results_dir"], f"results_full{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "results": full}, f, indent=2)
    log(f"wrote {os.path.join(cfg['output_dir'], f'results{suffix}.json')}")


if __name__ == "__main__":
    main()
