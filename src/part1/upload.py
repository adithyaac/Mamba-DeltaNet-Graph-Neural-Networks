import argparse
import json
import os
import tempfile

import torch

from src.common import load_config, load_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/part1/cipher.yaml")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--ckpt_dir", default=None)
    args = parser.parse_args()
    load_env()
    cfg = load_config(args.config)
    from huggingface_hub import HfApi
    api = HfApi()
    root = args.ckpt_dir or cfg["checkpoint_dir"]
    for name in args.models or list(cfg["models"].keys()):
        state = torch.load(os.path.join(root, name, "best.pt"), map_location="cpu", weights_only=False)
        repo = cfg["hf_repos"][name]
        api.create_repo(repo, private=False, exist_ok=True)
        api.update_repo_settings(repo, private=False)
        with tempfile.TemporaryDirectory() as tmp:
            torch.save({"model": state["model"], "kind": state["kind"], "model_cfg": state["model_cfg"]},
                       os.path.join(tmp, "model.pt"))
            with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"kind": state["kind"], "model_cfg": state["model_cfg"], "step": state["step"],
                           "val": state["val"], "parameters": state["parameters"]}, f, indent=2)
            api.upload_folder(folder_path=tmp, repo_id=repo, commit_message=f"{name} best checkpoint")
        print(f"uploaded {name} to https://huggingface.co/{repo}", flush=True)


if __name__ == "__main__":
    main()
