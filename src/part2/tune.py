import argparse
import itertools
import json
import os

import numpy as np
import yaml

from src.common import get_device, load_config, load_env
from src.part2.run import load_splits, run_one


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/part2/gnn.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    load_env()
    cfg = load_config(args.config)
    tune = cfg["tuning"]
    device = get_device(args.device)
    feature = cfg["architecture"]["feature"]
    splits = load_splits(cfg["data_root"], cfg["dataset"], feature)
    names = list(tune["grid"].keys())
    out_path = os.path.join(cfg["results_dir"], "tuning.json")
    os.makedirs(cfg["results_dir"], exist_ok=True)
    report = {}
    for model_name in cfg["architecture"]["models"]:
        trials = []
        for values in itertools.product(*tune["grid"].values()):
            params = dict(zip(names, values))
            trial_cfg = {**cfg, **params, "model_overrides": {}, "wandb_project": cfg["wandb_project"] + "-tuning"}
            runs = [run_one(model_name, feature, s, splits, trial_cfg, device, args.wandb, lambda m: None)
                    for s in tune["seeds"]]
            vals = np.array([r["best_val_f1"] for r in runs])
            std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            trials.append({"params": params, "val_f1_mean": float(vals.mean()), "val_f1_std": std,
                           "best_epochs": [r["best_epoch"] for r in runs],
                           "stopped_epochs": [r["stopped_epoch"] for r in runs],
                           "hit_epoch_limit": [r["hit_epoch_limit"] for r in runs]})
            print(f"{model_name:6s} {params} val_f1={vals.mean():.4f}±{std:.4f} "
                  f"stopped={[r['stopped_epoch'] for r in runs]}"
                  f"{' HIT_LIMIT' if any(r['hit_epoch_limit'] for r in runs) else ''}", flush=True)
        best = max(trials, key=lambda t: t["val_f1_mean"])
        report[model_name] = {"best": best, "trials": trials}
        print(f"best {model_name}: {best['params']} val_f1={best['val_f1_mean']:.4f}", flush=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    with open(cfg["tuned_overrides"], "w", encoding="utf-8") as f:
        yaml.safe_dump({m: r["best"]["params"] for m, r in report.items()}, f, sort_keys=False)
    print(f"wrote {cfg['tuned_overrides']}", flush=True)


if __name__ == "__main__":
    main()
