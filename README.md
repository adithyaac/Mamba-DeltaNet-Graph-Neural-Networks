# Mamba, DeltaNet and Graph Neural Networks

Two experiments in PyTorch:

1. **Learning a cipher with sequence models.** Transformer, Mamba, DeltaNet and a Mamba-DeltaNet hybrid, all implemented from scratch with no `mamba_ssm` or `fla`, are trained to decrypt an unknown cipher. Mamba's selective scan runs on a custom fused **Triton kernel** (forward and backward).
2. **Fake news detection with GNNs.** GCN, GraphSAGE, GAT and Bi-GCN classify news-propagation graphs from the UPFD GossipCop dataset, compared against a text-only baseline and across four node-feature types.

Design decisions are documented in [`CHOICES.md`](CHOICES.md). The cipher analysis and the hypotheses fixed before any model code was written are in [`docs/DESIGN.md`](docs/DESIGN.md).

---

## Part 1: Can sequence models learn a cipher?

### The task
Each training example pairs a plaintext (`a`-`z` and space) with its ciphertext over 81 symbols. Analysing the data first showed that:
- 18 of the 81 symbols are **nulls**, inserted at random. Removing them leaves one symbol per plaintext character.
- The cipher is deterministic and invertible at each step. But a symbol says nothing about its letter on its own, nor together with the previous symbol.
- Every cipher symbol depends on the **entire preceding plaintext**. Once two plaintexts differ, their ciphertexts are unrelated from then on.

All models are causal per-token taggers. Each input symbol is labelled with a plaintext character or `NULL`, and dropping the `NULL`s gives the decryption.

### Models (about 4.8-5.0M parameters each, width 256)
| Model | Architecture | Parameters |
|---|---|---|
| Transformer | 6 layers, RoPE, SwiGLU, causal attention | 4.77M |
| Mamba | 11 blocks, selective SSM (state 16, expansion 2), S4D-real init | 4.85M |
| DeltaNet | 6 layers, chunkwise delta rule (WY/UT form), short convolutions | 4.80M |
| Hybrid | 4 × [Mamba → DeltaNet], interleaved | 4.96M |

**Triton selective scan** ([`src/part1/triton_scan.py`](src/part1/triton_scan.py)):
- Each GPU program keeps its block of the SSM state in registers and walks through time.
- The backward kernel carries ∂L/∂h in reverse and reduces parameter gradients with atomic adds.
- It matches a double-precision reference on outputs and all gradients to a relative error of about 4e-6 ([`check_kernel.py`](src/part1/check_kernel.py)).
- It raised Mamba's training throughput on a Colab T4 from about 1.8k to 31k tokens/s.

**Training:**
- Every model gets the same budget: 3,000 steps of 32,768 tokens, about 95M tokens, roughly the Chinchilla-optimal 20 tokens per parameter.
- AdamW with warmup and cosine decay.
- One Colab T4 GPU, 30 to 55 minutes per model.

### Results (test set)
| Model | Char acc | Word acc | Levenshtein / char | Exact match | MFLOPs / token |
|---|---|---|---|---|---|
| **Mamba** | **0.1789** | 0.0015 | 0.821 | **22.8%** | 10.2 |
| Hybrid | 0.1783 | 0.0014 | 0.822 | 22.2% | 11.1 |
| DeltaNet | 0.1776 | 0.0013 | 0.822 | 21.2% | 11.1 |
| Transformer | 0.1775 | 0.0013 | 0.822 | 21.3% | 12.6 |
| Always predict space | 0.169 | – | – | – | – |

Precision, recall and F1 equal character accuracy, because every model removes the nulls perfectly.

### What happened: memorisation, not decryption
![Test accuracy by character position](docs/position_accuracy.png)

Every model decodes the first few characters almost perfectly. From about position 20 all of them sit on the always-space baseline, and past position 64 they output only spaces.

Splitting characters by whether their plaintext prefix also occurs in a training message explains why:

| Characters | Mamba accuracy | Always space |
|---|---|---|
| On a prefix seen in training (41.9k) | 0.423 | 0.154 |
| On an unseen prefix (1.13M) | 0.1698 | 0.1692 |

All of the gain comes from prefixes the models saw in training. Because each symbol depends on the whole plaintext prefix, the models can only recall prefixes they have seen; on new text they never get past guessing spaces. The architectures differ only in how much they memorise, and Mamba memorises the most.

The four pre-registered hypotheses, from [`docs/DESIGN.md`](docs/DESIGN.md):

| Hypothesis | Outcome |
|---|---|
| H1: the hybrid beats Mamba and DeltaNet | Partly rejected: it beats DeltaNet, not Mamba |
| H2: accuracy falls with position | Confirmed |
| H3: recurrent models degrade less on long messages | Not supported: all models are at baseline |
| H4: prefixes seen in training score far higher | Confirmed, strongly |

---

## Part 2: Fake news detection on UPFD GossipCop

**Setup:**
- Each sample is a propagation graph. Node 0 is the news post and the other nodes are users who retweeted it.
- The models are:
  - a root-only MLP, a text-only baseline that sees just node 0
  - GCN, GraphSAGE and GAT, with max pooling plus UPFD's news concatenation
  - Bi-GCN, with top-down and bottom-up branches
- Learning rate and dropout were tuned on validation F1 with separate seeds.
- Each model is evaluated at its best-validation-F1 epoch, with patience-based stopping.
- Results are the mean ± std over 5 seeds on the fixed test split.

### Architectures (BERT features)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Root-only MLP | .7365 ± .0026 | .7516 ± .0182 | .7096 ± .0308 | .7293 ± .0084 |
| GCN | .9489 ± .0041 | .9391 ± .0052 | .9602 ± .0104 | .9495 ± .0043 |
| GraphSAGE | .9228 ± .0094 | .9150 ± .0119 | .9326 ± .0084 | .9237 ± .0091 |
| **GAT** | **.9553** ± .0050 | **.9414** ± .0065 | **.9712** ± .0039 | **.9561** ± .0049 |
| Bi-GCN | .9297 ± .0033 | .9207 ± .0084 | .9407 ± .0046 | .9306 ± .0030 |

### Feature ablation (GraphSAGE)
| Features | Accuracy | F1 |
|---|---|---|
| profile (10-d) | .9428 ± .0021 | .9437 ± .0019 |
| spacy (300-d) | .9589 ± .0046 | .9592 ± .0045 |
| bert (768-d) | .9228 ± .0094 | .9237 ± .0091 |
| **content (310-d: spacy + profile)** | **.9677** ± .0028 | **.9678** ± .0026 |

**Findings:**
- **The propagation graph adds 19-23 F1 points over the source text alone.** Who shares a story is a much stronger signal than what it says.
- **GAT is the best architecture, with GCN close behind.**
- **User features beat text embeddings.** The 10 profile features alone outperform 768-dimensional BERT, and combining profile and tweet-history features (`content`) is best.

Full per-seed results are in [`results/part2/results_full.json`](results/part2/results_full.json).

---

## Repository layout
```
src/part1/        models.py, triton_scan.py, data.py, train.py, infer.py, metrics.py, analysis.py, ...
src/part2/        models.py, run.py, tune.py
config/part1|2/   hyperparameters (cipher.yaml, gnn.yaml, tuned.yaml)
scripts/part1|2/  entry points (training, inference, GNN experiments)
results/part1|2/  metrics, training histories, tuning grids, analysis
output/part1|2/   final decryptions (Part 1) and results.json (Part 2)
docs/DESIGN.md    cipher analysis and pre-registered hypotheses
CHOICES.md        implementation and design decisions
```

## Running it
Requires [uv](https://docs.astral.sh/uv/). A CUDA GPU is needed to train with the Triton kernel; without one, Mamba falls back to a plain PyTorch scan.

```bash
uv sync
cp .env.example .env   # optional: HUGGINGFACE_KEY / WANDB_KEY for uploads and logging
```

**Part 1.** The cipher dataset was provided by the course and is not included. Place it under `data/part1/data_new/{train,validation,test}/`.
```bash
uv run python -m src.part1.check_kernel          # verify the Triton kernel against the reference scan
uv run python -m src.part1.bench                 # throughput benchmark
bash scripts/part1/test_training.sh --wandb      # train all four models (or: --models mamba)
bash scripts/part1/test_assn.sh                  # evaluate using the pretrained models from HuggingFace
bash scripts/part1/test_assn.sh --local          # evaluate local checkpoints instead
uv run python -m src.part1.analysis              # seen/unseen prefix and per-position analysis
```

**Part 2.** UPFD downloads automatically through PyTorch Geometric.
```bash
uv run python -m src.part2.tune                  # hyperparameter search (writes config/part2/tuned.yaml)
bash scripts/part2/test_gnn.sh --wandb           # 5 seeds × all configurations → output/part2/results.json
```

## Pretrained models and logs
- HuggingFace: [Mamba](https://huggingface.co/Adi-AI/anlp-a3-cipher-mamba) (final), [Hybrid](https://huggingface.co/Adi-AI/anlp-a3-cipher-hybrid), [DeltaNet](https://huggingface.co/Adi-AI/anlp-a3-cipher-deltanet), [Transformer](https://huggingface.co/Adi-AI/anlp-a3-cipher-transformer)
- Weights & Biases: [Part 1](https://forge.coreweave.com/wandb/adithya-coder-iiit-hyderabad/anlp-a3-cipher), [Part 2](https://forge.coreweave.com/wandb/adithya-coder-iiit-hyderabad/anlp-a3-part2), [Part 2 tuning](https://forge.coreweave.com/wandb/adithya-coder-iiit-hyderabad/anlp-a3-part2-tuning)

## References
- Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023
- Yang et al., *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*, NeurIPS 2024
- Dou et al., *User Preference-aware Fake News Detection* (UPFD), SIGIR 2021
- Kipf & Welling (GCN), ICLR 2017; Hamilton et al. (GraphSAGE), NeurIPS 2017; Veličković et al. (GAT), ICLR 2018; Bian et al. (Bi-GCN), AAAI 2020

Built for the Advanced NLP course (Monsoon 2026) at IIIT Hyderabad.
