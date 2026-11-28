# Mamba-DeltaNet Hybrid: Design and Hypothesis

This file was written and committed before any Part 1 model code. It is not modified afterwards.

## 1. What the data shows (`data/part1/data_new`)

These findings come from statistics on the training split. They are measured, not assumed.

- **Alphabets.** Plaintext uses `a`-`z` and space (27 symbols). Ciphertext uses 81 symbols.
- **Nulls.** 18 symbols (`!'+,-./:;<=>?[]_{}`) are nulls. Removing them leaves exactly one cipher symbol per plaintext character, in every sampled message. About 12% of raw ciphertext symbols are nulls, inserted at random positions.
- **Core symbols.** The remaining 63 symbols are almost uniformly frequent.
- **Deterministic.** Identical plaintext prefixes always produce identical (null-free) ciphertext prefixes, even when the nulls fall differently.
- **No fixed substitution.** On its own, a cipher symbol tells us nothing about its plaintext letter: H(p | c) equals H(p).
- **Dependence on the whole prefix.** Each cipher symbol depends on the entire preceding plaintext:
  - Once two messages' plaintexts differ at some position, their ciphertexts become unrelated from then on. After the first difference, positions with the same letter match only about 2% of the time, near the 1.6% chance level. A single earlier difference at any distance up to 120 symbols is enough to break the match.
  - No local rule predicts the symbol. This was tested for: absolute position; a periodic key with period 2-13, 16, 26, 27 or 63; the previous 1-8 plaintext symbols; the previous 1-2 cipher symbols; any single earlier plaintext position up to 79 back; and per-letter or per-word counters.
- **Letter counts.** These carry a little information. Prefixes with the same letters in a different order agree 5.4% of the time, against 1.6% by chance. Order matters for almost all of the state.
- **Invertible at each step.** For a fixed prefix, different next letters always give different cipher symbols, with no clashes in over 10^6 cases. Decryption is therefore well defined and causal: `p_i` is determined by `c_1..c_i`.
- **Prefix overlap with training.** Only 1.9% (validation) and 3.5% (test) of characters lie on a plaintext prefix that also occurs in training. These are mostly short messages such as section headings.
- **Message lengths.** The median is 35 characters, but 92% of all characters are in messages longer than 1,024 raw symbols, and the longest is 38,694.

The cipher therefore behaves like a state machine: `c_i = E(s_i, p_i)` and `s_{i+1} = F(s_i, p_i)`. A fresh state-dependent substitution is applied at every step, and the state is driven by the plaintext itself. The step function `E(s, ·)` is invertible.

## 2. Task formulation shared by all four models

- **Input.** The raw ciphertext, nulls included, one token per symbol (81 symbols plus padding).
- **Output.** One label per input token: one of the 27 plaintext characters or NULL. Deleting the NULL predictions gives the plaintext. The alignment is exact, so no sequence-to-sequence decoder or length prediction is needed.
- **Causal models.** All four models are causal. Encryption runs left to right, and `p_i` is a function of `c_1..c_i` alone. Mamba and DeltaNet are causal by construction, and the Transformer uses a causal mask, so the comparison isolates the sequence mixer and not access to the future.
- **Matched models.** The four models share the token embedding, the output head, the training data, the optimiser and the training budget. Their parameter counts are matched approximately (sizes go in `config/part1` and `CHOICES.md`).
- **Reference point.** Predicting the most frequent character (space) for every non-null position gives 16.9% character accuracy. Any gain above this means a model has recovered part of the cipher state.

## 3. Hybrid arrangement

The hybrid alternates the two layer types, starting with Mamba:

```
embed → [Mamba → DeltaNet] × N → norm → per-token classifier
```

- Each layer keeps its own block from its paper: the Mamba block with its selective SSM, and the DeltaNet layer with its delta-rule update.
- Each layer sits in a pre-norm residual stream with the same model width.
- The number of layers of each type is equal, and the total depth matches the single-architecture models.

## 4. Why this arrangement should work

Decrypting this cipher means repeating three operations at every position:

1. **Skipping nulls.** About 12% of tokens carry nothing and must not disturb the state.
2. **Tracking the state.** Fold the newly decrypted letter into a running summary of the plaintext history (the role of `F`).
3. **Looking up.** Given that state and the current symbol, retrieve the plaintext letter (the inverse of `E(s, ·)`, a state-indexed lookup).

The two mechanisms suit different operations:

- **Mamba suits skipping and tracking.** Its step size Δ, B and C depend on the input (the selection mechanism). For a null token the model can drive Δ → 0, which keeps `h_t ≈ h_{t-1}`. This is the selective-copying ability the Mamba paper motivates. Its gated, decaying diagonal state is a compact, cheap running summary of the cleaned history.
- **DeltaNet suits the lookup.** Its matrix-valued state `S_t = S_{t-1} + β_t (v_t − S_{t-1} k_t) k_tᵀ` stores key→value associations, and `S_t q_t` retrieves them. Because the delta rule first removes the old value stored at a key, the mapping can be overwritten when the cipher state changes. A linear-attention memory would instead keep adding interference. The lookup of item 3 is this kind of associative retrieval.
- **Why interleave rather than stack?** The true state update `s_{i+1} = F(s_i, p_i)` needs the letter just decrypted. In an interleaved stack, a DeltaNet layer's lookup output feeds the next Mamba layer's state update, which feeds the next lookup. The stack can refine "track → decrypt → track again" several times. Stacking all Mamba layers and then all DeltaNet layers gives one track-then-lookup pass, so the lookups cannot inform the state.
- **Why Mamba first?** The first layer sees raw tokens that contain nulls. Putting the selective layer first lets it gate them out before the first associative write, so DeltaNet's memory is not filled with keys from information-free symbols.

## 5. Predictions to test in the report

The analysis in Section 1 suggests the state function may be close to pseudo-random. Absolute accuracies may therefore stay near the reference point for most positions in long messages. The hypothesis concerns relative behaviour:

- **H1.** The hybrid reaches lower validation loss and higher character accuracy than pure Mamba and pure DeltaNet with matched parameters.
- **H2.** All models are most accurate early in a message, while their estimate of the state is still close to correct, and fall towards the reference point as position increases. This will be measured as accuracy by position.
- **H3.** The models that keep a recurrent state (Mamba, DeltaNet, hybrid) degrade less with message length than the Transformer. All models train on bounded windows, but at inference the recurrent models carry their state across the whole message at linear cost. The Transformer must cover the message with attention windows of at most its training length, and attention costs grow quadratically with the window.
- **H4.** On messages whose plaintext prefix also occurs in training, every model scores far above its average. Splitting results by whether the prefix was seen in training separates memorisation from learning the cipher.

If H1 fails, so that the hybrid is no better than its components, it would mean the bottleneck is computing the state itself, which no arrangement of these layers solves, rather than the lookup. The report will analyse the results against these predictions.
