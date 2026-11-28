# Implementation Choices

## Part 1: Cipher decryption

### Data and task (`src/part1/data.py`)
- `data/part1/data_new` is used, as instructed by the TAs. The data analysis behind these choices is in `docs/DESIGN.md`, Section 1.
- **Inputs.** The raw ciphertext is the input, nulls included. Every symbol is a token: 81 cipher symbols, plus `PAD` and `UNK` for any symbol never seen in training.
- **Labels.** Each input token is labelled with one of the 27 plaintext characters or `NULL`.
  - Training labels come from aligning `cipher.jsonl` with `cleaned.jsonl`. Each of the 18 null symbols gets `NULL`, and every other symbol takes the next plaintext character.
  - The alignment was checked to reproduce the plaintext exactly for every message.
  - The model is never told which symbols are nulls; it learns to predict `NULL` for them.
- **Output.** Dropping the tokens predicted as `NULL` gives the decrypted text. The output therefore contains only `a`-`z` and space, which is the plaintext alphabet.
- **Training windows.** Training uses the first 512 symbols of each message.
  - The cipher state depends on the whole plaintext prefix, so a window that starts mid-message lacks the information needed to decrypt it. Windows therefore always start at the beginning of a message.
  - Messages are grouped into buckets by length (32/64/128/256/512), and each batch holds at most 32,768 tokens. This avoids padding short messages, such as section titles, up to 512.

### Models (`src/part1/models.py`)
All four models share the token embedding, a final RMSNorm and a linear classifier over the 28 labels. All are causal. Parameter counts: Transformer 4.77M, Mamba 4.85M, DeltaNet 4.80M, hybrid 4.96M.
- **Transformer.** 6 pre-norm layers with width 256 and 4 heads.
  - Causal self-attention with rotary position embeddings, written out explicitly: scores, mask, softmax.
  - SwiGLU feed-forward with a hidden size of about 8/3 × width.
- **Mamba** (Gu & Dao, 2023). 11 blocks with width 256, an inner width of 512 (expansion 2) and state size N = 16. Each block follows the paper:
  - an input projection to the x and z branches
  - a causal depthwise convolution (kernel 4) followed by SiLU
  - input-dependent Δ, B and C from a linear projection, with Δ through a rank-16 projection and softplus
  - the selective scan `h_t = exp(Δ_t A) h_{t-1} + Δ_t B_t x_t`, `y_t = C_t h_t + D x_t`
  - gating by SiLU(z), then the output projection
  - Initialisation as in the paper: A uses S4D-real (`A = −(1..N)`), the Δ bias is set so that softplus(bias) lies in [1e-3, 1e-1], and D = 1.
  - B is discretised as `Δ B`, as in the authors' implementation; A uses zero-order hold.
  - As in the paper, a Mamba block has no separate MLP. Its parameter count is about half a Transformer layer's, which is why it has 11 blocks against 6 layers.
  - **Computing the scan.** The recurrence `h_t = a_t h_{t−1} + b_t` is associative: `(a₁, b₁) ∘ (a₂, b₂) = (a₁a₂, a₂b₁ + b₂)`. It is therefore computed with a parallel prefix scan, the idea behind the paper's hardware-aware algorithm:
    - Within blocks of 64 time steps, a Hillis-Steele scan computes all states in log₂(64) = 6 element-wise passes.
    - The final state of each block is carried into the next block. This keeps memory bounded on 38k-symbol messages.
    - Only decay factors no larger than 1 are multiplied together, and nothing is divided, so the scan is numerically stable.
  - **Reference implementation.** A plain step-by-step loop is kept and can be selected with `scan: sequential`. The two agree to within 1e-14 on outputs and 1e-11 on gradients in double precision, at all tested lengths and step sizes. Training uses the fused Triton kernel below; see Training for why.
  - **Fused Triton kernel (`src/part1/triton_scan.py`, the optional bonus).** This kernel follows the idea of the paper's hardware-aware scan and is the version used for training.
    - The grid has one program per (sequence, block of 32 channels).
    - Each program keeps its 32 × N block of the state `h` in registers and walks forward over time.
    - At every step it reads only `x_t`, `Δ_t`, `B_t` and `C_t`, and writes only `y_t`.
    - The (L × D × N) tensors of the plain PyTorch scan, which bounded its throughput, are never written to memory.
    - **Backward.** A second kernel walks backwards in time, carrying `∂L/∂h` in registers. At every step it forms the gradients for x, Δ, B, C, A and D from the stored states.
      - The paper recomputes these states inside the kernel. Here the forward pass writes them out once and the backward kernel reads them back.
      - Per-block activation checkpointing limits this to one block's states at a time.
      - The B, C, A and D gradients are reduced across programs with atomic adds.
    - **Verification.** `src/part1/check_kernel.py` compares the kernel with the double-precision step-by-step scan and requires agreement before the kernel is used.
      - Compared on the output and all six gradients, at awkward shapes and step sizes, and on a full checkpointed Mamba model.
      - In Triton's interpreter, the relative error is about 1e-7.
    - On a CPU the model automatically falls back to the step-by-step scan, which gives the same results.
- **DeltaNet** (Yang et al., 2024). 6 layers with width 256 and 4 heads. Each layer is:
  - q, k, v projections, each followed by a causal depthwise convolution (kernel 4) and SiLU
  - L2 normalisation of q and k, and `β = sigmoid(W_β x)` per head
  - the delta rule `S_t = S_{t−1} + β_t k_tᵀ (v_t − k_t S_{t−1})`, `o_t = q_t S_t`
  - a per-head RMSNorm on the output, then the output projection
  - a SwiGLU MLP block, as in the paper's Llama-style architecture
  - The delta rule is computed with the paper's chunkwise parallel algorithm, chunk size 64:
    - `T = (I + tril(diag(β) K Kᵀ, −1))⁻¹ diag(β)`, `W = T K`, `U = T V`
    - each chunk computes `O = Q S + (Q Kᵀ ⊙ M)(U − W S)` and `S ← S + Kᵀ (U − W S)`
  - It matches the step-by-step recurrence to within 2e-6.
- **Hybrid.** 4 × [Mamba block → DeltaNet block], with the same component settings. The design and its rationale are fixed in `docs/DESIGN.md`. Measured in Transformer-layer units (a Mamba block counts as half a layer), its depth is 6, the same as the Transformer and DeltaNet.
- **Causality check.** For every model, changing tokens from position t onwards leaves all outputs before t exactly unchanged. Right-padding does not change outputs at real positions.

### Training (`src/part1/train.py`)
- AdamW with betas (0.9, 0.95) and weight decay 0.1. Decay is not applied to norms, biases, embeddings, or Mamba's `A_log` and `D`. The official Mamba implementation also exempts `A_log` and `D`: decaying `A_log` would pull every state's decay rate towards A = −1 and erase the S4D-real initialisation. Gradients are clipped at norm 1.0, and dropout is 0.
- **Equal budget.** Every model trains for 3,000 steps of at most 32,768 tokens each. That is about 98M token slots (padding inside length buckets makes the real count slightly lower), the same data in the same order (seed 0). With about 4.8-5.0M parameters, this is close to the ~20 tokens per parameter that Chinchilla (Hoffmann et al., 2022) finds compute-optimal.
  - About 94.7M real tokens are seen, against 135.4M in the training windows (the first 512 symbols of each of the 569,670 training messages), so roughly 0.7 epochs. Batches are drawn at random, so training is counted in steps rather than epochs.
  - Validation loss stays at the level of training loss throughout (Mamba: 2.408 against 2.416 at step 3,000), and validation accuracy was still rising slowly at the end, by about 0.06 points per 250 steps.
- **Learning rate.** It peaks at 2e-3 after 150 warmup steps, then follows a cosine decay to 2e-4. The peak is twice the 1e-3 first used at 8,192 tokens per step, following square-root scaling for the 4× larger batch.
- **Batch size and scan.** Both were chosen from `src/part1/bench.py` measurements on the Colab T4.
  - **Plain PyTorch scans.** With these, Mamba reached only ~1,800 tokens/s. The step-by-step loop levels off at that rate once the batch reaches 32,768 tokens, and at that size the parallel scan does not fit in memory. That speed would have allowed only about 13M tokens per model.
  - **With the fused Triton scan,** at 32,768 tokens per step and with per-block activation checkpointing:

    | Model | Tokens per second |
    |---|---|
    | Mamba | ~35,800 |
    | Hybrid | ~34,200 |
    | DeltaNet | ~40,500 |
    | Transformer | ~52,500 |

    This made the Chinchilla-scale budget possible.
  - 32,768 tokens per step is the largest batch at which every model fits in memory. At 65,536, DeltaNet runs out of memory.
- **Checkpoint selection.** Every 250 steps the model is evaluated on validation windows (the first 512 symbols of each validation message). The checkpoint with the best validation character accuracy, over non-null positions, is kept.
- **Resuming.** `last.pt` stores the model, optimiser, step and history, so an interrupted Colab run continues where it stopped.
- **Memory.** Mamba and the hybrid use activation checkpointing per block. The step-by-step scan otherwise stores one state per time step.

### Inference and metrics (`src/part1/infer.py`, `src/part1/metrics.py`)
- **Loading.** Models are downloaded from the public HuggingFace repositories by default. `--local` loads `models/part1/<model>/best.pt` instead.
- **Long messages.**
  - The recurrent models (Mamba, DeltaNet, hybrid) read each message in a single pass, however long. Their state is carried across the whole message at linear cost.
  - The Transformer reads messages longer than its 512-symbol training window in overlapping windows with stride 256. Each position is predicted from the window that gives it the most preceding context.
  - Inference stays far below 10 GB of GPU memory: the models have about 5M parameters, and batches are capped at 65,536 tokens.
- **Metrics**, computed over all messages in a split (micro-averaged):
  - **Character accuracy:** matching characters at the same position, divided by the longer of the predicted and gold lengths.
  - **Precision and recall:** matching characters divided by predicted length and by gold length respectively. F1 is their harmonic mean.
  - **Word accuracy:** the same position-wise comparison over space-separated words.
  - **Levenshtein distance:** mean per message, and normalised by the gold length (character error rate).
  - Accuracy by position in the message is also reported, to test H2 in the design.
- **FLOPs.** Forward FLOPs per token for a 512-token sequence are measured with `torch.utils.flop_counter`, which counts matrix multiplications and convolutions. To that is added an analytic count for Mamba's element-wise selective scan, `9 · L · D_inner · N` per layer, which the counter does not see. Parameter counts are exact.
- **Outputs.**
  - `output/part1/{split}_decrypt.jsonl` comes from the final model, `final_model` in `config/part1/cipher.yaml`, chosen by validation character accuracy. This is Mamba: its best validation-window character accuracy was 0.2090, against 0.2059 for the hybrid, 0.2035 for DeltaNet and 0.2028 for the Transformer. It is also the default for `--heldout`.
  - Per-model outputs go to `output/part1/<model>/`, which is gitignored.
  - `results/part1/metrics.json` holds all metrics, parameter counts and FLOPs.
  - `--heldout` reads `data/part1/heldout` and writes `output/part1/heldout_result_2023101024.jsonl`.
  - `results/part1/train_<model>.json` holds each model's validation history (every 250 steps).
- **Analysis** (`src/part1/analysis.py`, written to `results/part1/analysis.json`), for H2-H4 in the design:
  - Each validation and test message is matched against the training plaintext. The length of the longest shared prefix splits its characters into "seen prefix" and "unseen", and accuracy is reported for each, next to the always-space baseline for the same characters.
  - Accuracy is reported for each of the first 64 character positions, and by message length (0-64, 64-256, 256-1,024, 1,024-4,096, 4,096+).

## Part 2: UPFD GossipCop

### Data
- Loaded with `torch_geometric.datasets.UPFD(root="data/part2", name="gossipcop", feature=...)` and the fixed `train`/`val`/`test` splits it provides (20/10/70). The splits are never re-drawn.
- Features are used as provided. `profile` and `content` already lie in [0, 1] and `spacy`/`bert` are pre-computed embeddings, so no extra normalisation is applied. This keeps the feature ablation a pure change of input.
- UPFD edges point from parent to child (news → retweeter → ...). GCN, GraphSAGE and GAT see the graph as undirected (each edge is added in both directions). Bi-GCN uses the original direction for its top-down branch and the reversed direction for its bottom-up branch.

### Models (`src/part2/models.py`)
- **Root-Only MLP**: takes only the features of node 0 of each graph (`data.ptr[:-1]`). It is a 3-layer MLP with ReLU and dropout. Retweeter nodes and edges are never read.
- **GCN / GraphSAGE / GAT**: share one wrapper so that only the convolution changes.
  - 2 graph-convolution layers with hidden size 128.
  - Dropout is applied to the input of every layer, including the raw features, as in the GCN and GAT papers. Each layer is followed by its activation.
  - The node embeddings are combined with global max pooling, as in the UPFD paper.
  - In parallel, node 0's raw features go through a linear layer with ReLU. This "news concatenation" from UPFD keeps the source text directly available to the classifier, so any gain over the MLP comes from the propagation structure.
  - The pooled vector and the news vector are concatenated and passed to a 2-layer classifier.
- **GraphSAGE** uses the mean aggregator, `σ(W·[h_v ‖ mean(h_u)])`. As in Algorithm 1 of the paper, each layer's output is L2-normalised after the activation. Neighbourhood sampling is not used: UPFD graphs are small, so each layer aggregates over all neighbours.
- **GAT** follows the paper:
  - 4 heads with concatenation (32 dimensions per head, 128 in total)
  - LeakyReLU(0.2) attention scores, which is PyG's default
  - dropout on the attention weights
  - ELU between layers
- GCN, GraphSAGE and GAT were proposed for node classification. Graph-level max pooling and the news concatenation follow the UPFD paper (Dou et al., SIGIR 2021), the standard setup for this dataset.
- **Bi-GCN** follows Bian et al. (AAAI 2020):
  - There are two separate 2-layer GCN branches: top-down, on the original edges, and bottom-up, on the reversed edges.
  - Root feature enhancement uses the paper's equations: `H₁ = ReLU(ÂXW₀)`, `Ĥ₁ = [H₁ ‖ X_root]`, `H₂ = ReLU(ÂĤ₁W₁)`, `Ĥ₂ = [H₂ ‖ H₁_root]`. The authors' released code instead applies ReLU after the concatenation, which also clips the root's raw features, and uses the root's layer-1 state from before the activation. The paper's version is followed here.
  - Each branch is mean-pooled, the two results are concatenated, and a linear layer classifies them.
  - DropEdge (p = 0.2) is applied during training only, as in the paper. The two branches drop edges independently, as in the authors' code.

### Training and evaluation (`src/part2/run.py`)
- Cross-entropy loss, Adam with weight decay 1e-4, batch size 128.
- Final runs use patience-based stopping: training stops once validation F1 has not improved for 100 epochs (`patience`), with an upper limit of 1,000 epochs (`max_epochs`).
  - The evaluated checkpoint is always the epoch with the best validation F1, as the assignment requires. Patience only decides when to stop looking.
  - The same rule applies to every model and feature type.
  - Every run records `best_epoch`, `stopped_epoch` and `hit_epoch_limit` in `results/part2/results_full.json`. The log ends with the list of runs that reached the limit, so convergence can be verified.
- Why a fixed epoch count was not used:
  - An early 60-epoch run often peaked at the last epoch.
  - In a 150-epoch run, the WandB validation curves were flat for GCN, GAT, Bi-GCN, the MLP and GraphSAGE + spacy. GraphSAGE + content, + profile and + BERT were still rising. The likely reason is the per-layer L2 normalisation slowing GraphSAGE down.
  - Any fixed budget would have to be guessed. Patience lets each run train until it has converged.
  - The 150-epoch results are kept in `results/part2/results_full_150ep.json` and `results/part2/results_150ep.json`.
- After every epoch the model is evaluated on the validation split. The weights from the epoch with the best validation F1 are restored before the single evaluation on the test split.
- Metrics are accuracy and binary precision, recall and F1, with fake news (label 1) as the positive class. The encoding was verified by matching GNN-FakeNews' `gos_news_list.txt` (the news ID of each graph) against FakeNewsNet's `gossipcop_fake.csv` and `gossipcop_real.csv`: all 2,732 graphs labelled 1 are fake and all 2,732 graphs labelled 0 are real.
- Seeds 0–4 are used for every configuration. The reported values are the mean and the sample standard deviation (ddof = 1) over the 5 seeds.
- On GPU, PyG's scatter-based pooling is not bit-wise deterministic, so reruns can differ in the last decimal places.
- Model and feature names follow the keys of `results_template.json`: `part_a` is the architecture comparison and `part_b` is the feature ablation.
- The GraphSAGE + BERT configuration appears in both experiments. It is trained once and reused, so the two tables agree exactly.

### Hyperparameter selection (`src/part2/tune.py`)
- Each architecture gets the same small grid: learning rate in {1e-3, 3e-4} × dropout in {0.3, 0.5}. Other settings stay fixed.
- Tuning uses separate seeds (100–102) and selects on mean **validation** F1 only. The test split plays no part in choosing hyperparameters.
- Tuning uses the same stopping rule as the final runs (patience 100, at most 1,000 epochs).
  - A first round of tuning used a fixed 150 epochs. At a fixed budget, slow-converging models favour whichever settings learn fastest rather than those that end best. For GraphSAGE, the chosen setting (lr 1e-3, dropout 0.3: 0.933) led the slower lr 3e-4 setting by only 0.006 while GraphSAGE was still improving.
  - Tuning was therefore repeated under the final-run protocol. The first round is kept in `results/part2/tuning_150ep.json` and `results/part2/tuned_150ep.yaml`.
- The chosen values are written to `config/part2/tuned.yaml`, which `run.py` requires: it stops with an error if the file is missing or lacks a model, so it never silently falls back to defaults. The full grid, including each trial's best and stopped epochs, is saved to `results/part2/tuning.json`. The tuned file is committed, so `test_gnn.sh` reproduces the results without re-tuning.
- For the feature ablation, GraphSAGE uses the hyperparameters selected with BERT features for all four feature types, so only the input changes.

### Outputs
- `output/part2/results.json` holds the mean values in the template format. The `--ta` flag writes `results_ta.json` instead.
- `results/part2/results_full.json` holds the per-seed results, best epochs, means and standard deviations.
- `logs/part2/` holds the run logs. With `--wandb`, each run logs its training curves to WandB.
