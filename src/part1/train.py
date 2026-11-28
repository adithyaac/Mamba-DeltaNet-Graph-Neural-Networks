import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.common import get_device, init_wandb, load_config, load_env, set_seed
from src.part1.data import IGNORE, NULL_LABEL, BucketSampler, build_windows, make_batch
from src.part1.models import CipherModel, count_parameters


def model_config(cfg, name):
    return {**cfg["model_defaults"], **cfg["models"][name]}


def uses_decay(name, param):
    return param.dim() >= 2 and "embed" not in name and not name.endswith("A_log")


def lr_at(step, cfg):
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * (step + 1) / cfg["warmup_steps"]
    frac = (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"])
    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * min(1.0, frac)))


@torch.no_grad()
def evaluate_windows(model, data, batch_size, device):
    model.eval()
    tokens, labels, lengths = data
    order = np.argsort(lengths)
    loss_sum = 0.0
    count = correct = 0
    letter_correct = letter_count = 0
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        x, y = make_batch(tokens, labels, lengths, idx, device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=IGNORE, reduction="sum").item()
        mask = y != IGNORE
        pred = logits.argmax(-1)
        count += mask.sum().item()
        correct += ((pred == y) & mask).sum().item()
        letters = mask & (y != NULL_LABEL)
        letter_count += letters.sum().item()
        letter_correct += ((pred == y) & letters).sum().item()
    return {"loss": loss_sum / count, "label_accuracy": correct / count, "char_accuracy": letter_correct / letter_count}


def save_checkpoint(path, model, optimizer, step, best, history):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "best": best,
                "history": history, "kind": model.kind, "model_cfg": model.cfg}, tmp)
    os.replace(tmp, path)


def train(name, cfg, device, use_wandb, ckpt_root, log):
    mcfg = model_config(cfg, name)
    set_seed(cfg["seed"])
    window = cfg["window"]
    ckpt_dir = os.path.join(ckpt_root, name)
    os.makedirs(ckpt_dir, exist_ok=True)
    last_path, best_path = os.path.join(ckpt_dir, "last.pt"), os.path.join(ckpt_dir, "best.pt")
    state = torch.load(last_path, map_location=device, weights_only=False) if os.path.exists(last_path) else None
    if state is not None and state["step"] >= cfg["max_steps"]:
        log(f"[{name}] already finished at step {state['step']}, skipping")
        return {"model": name, "best_val_char_accuracy": state["best"], "history": state["history"]}
    model = CipherModel(mcfg["kind"], mcfg).to(device)
    model.grad_checkpoint = bool(mcfg.get("grad_checkpoint", False))
    params = count_parameters(model)
    train_data = build_windows(cfg["data_root"], "train", window, cfg.get("cache_dir"), cfg.get("train_limit"))
    val_data = build_windows(cfg["data_root"], "validation", window, cfg.get("cache_dir"))
    log(f"[{name}] parameters={params} train_windows={len(train_data[2])} device={device}")
    decay = [p for n, p in model.named_parameters() if uses_decay(n, p)]
    no_decay = [p for n, p in model.named_parameters() if not uses_decay(n, p)]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"], betas=(0.9, 0.95))
    step, best, history = 0, -1.0, []
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, best, history = state["step"], state["best"], state["history"]
        log(f"[{name}] resumed at step {step} best={best:.4f}")
    sampler = BucketSampler(train_data[2], window, cfg["token_budget"], cfg["bucket_boundaries"], cfg["seed"] + step)
    run = init_wandb(use_wandb, cfg["wandb_project"], name, {**cfg, **mcfg, "model": name, "parameters": params}, group=name)
    if run is not None:
        run.define_metric("step")
        run.define_metric("*", step_metric="step")
    model.train()
    t0, seen, loss_acc, loss_n = time.time(), 0, 0.0, 0
    while step < cfg["max_steps"]:
        idx, _ = sampler.sample()
        x, y = make_batch(*train_data, idx, device)
        for g in optimizer.param_groups:
            g["lr"] = lr_at(step, cfg)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=IGNORE)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        step += 1
        seen += int((y != IGNORE).sum())
        loss_acc += loss.item()
        loss_n += 1
        if step % cfg["log_every"] == 0:
            rate = seen / (time.time() - t0)
            log(f"[{name}] step {step} loss={loss_acc / loss_n:.4f} lr={lr_at(step, cfg):.2e} tok/s={rate:.0f}")
            if run is not None:
                run.log({"step": step, "train_loss": loss_acc / loss_n, "lr": lr_at(step, cfg), "tokens_per_sec": rate})
            loss_acc, loss_n = 0.0, 0
        if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
            val = evaluate_windows(model, val_data, cfg["eval_batch_size"], device)
            model.train()
            history.append({"step": step, **val})
            improved = val["char_accuracy"] > best
            if improved:
                best = val["char_accuracy"]
                torch.save({"model": model.state_dict(), "kind": mcfg["kind"], "model_cfg": mcfg, "step": step,
                            "val": val, "parameters": params}, best_path)
            save_checkpoint(last_path, model, optimizer, step, best, history)
            log(f"[{name}] eval step {step} val_loss={val['loss']:.4f} val_char_acc={val['char_accuracy']:.4f} "
                f"val_label_acc={val['label_accuracy']:.4f}{' *' if improved else ''}")
            if run is not None:
                run.log({"step": step, **{f"val_{k}": v for k, v in val.items()}})
    if run is not None:
        run.summary.update({"best_val_char_accuracy": best, "parameters": params})
        run.finish()
    return {"model": name, "parameters": params, "best_val_char_accuracy": best, "history": history}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/part1/cipher.yaml")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--ckpt_dir", default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--train_limit", type=int, default=None)
    args = parser.parse_args()
    load_env()
    cfg = load_config(args.config)
    if args.max_steps:
        cfg["max_steps"] = args.max_steps
    if args.train_limit:
        cfg["train_limit"] = args.train_limit
    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ckpt_root = args.ckpt_dir or cfg["checkpoint_dir"]
    os.makedirs(cfg["log_dir"], exist_ok=True)
    os.makedirs(cfg["results_dir"], exist_ok=True)
    log_path = os.path.join(cfg["log_dir"], f"train_{time.strftime('%Y%m%d_%H%M%S')}.log")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    summary = {}
    for name in args.models or list(cfg["models"].keys()):
        summary[name] = train(name, cfg, device, args.wandb, ckpt_root, log)
        with open(os.path.join(cfg["results_dir"], f"train_{name}.json"), "w", encoding="utf-8") as f:
            json.dump(summary[name], f, indent=2)


if __name__ == "__main__":
    main()
