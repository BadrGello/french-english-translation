# Part 1 — Transformer (French → English): implementation guide

This document explains everything implemented for the **Transformer part** of Lab 3, so you can follow
(and defend) every line during the discussion. All code is in
[`NLP_Lab_3_Seq2Seq_NMT.ipynb`](./NLP_Lab_3_Seq2Seq_NMT.ipynb): Sections 1–4, the shared beam search / BLEU /
plotting functions in Section 6, and the Transformer experiments and results in Section 7. The LSTM (Section 5) is untouched.

**Headline result:** the final Transformer (lab baseline with `hidden_size=128`) reaches **54.85 test BLEU**
(beam k=5), compared with 45.00 for the lab baseline (§5).

**Files**

| Path | What it is |
| :--- | :--- |
| `NLP_Lab_3_Seq2Seq_NMT.ipynb` | the code (team notebook, outputs cleared) |
| `checkpoints/transformer_hidden_128.pt` | the trained final Transformer, ready for the live test (§6.1) |
| `results/NLP_Lab_3_Seq2Seq_NMT_executed.ipynb` | the full Colab run with every output and figure |
| `results/*.png` | the figures used below |

---

## 1. What was implemented (requirement → where)

| Lab requirement | Implementation | Notebook |
| :--- | :--- | :--- |
| BPE tokenization with the provided tokenizers | `encode_sentence`, `NMTDataset`, `collate_nmt_batch`, `create_dataloaders` | Section 1 |
| Padding ignored by attention | `src_pad_mask` + key-padding masks in every attention | Sections 1, 3 |
| Causal decoder self-attention | `make_causal_mask` (combined with target padding) | Sections 1, 3 |
| Embedding layer = token + **learned** positional embedding, **no dropout** (Note 3) | `TokenAndPositionalEmbedding` | Section 2 |
| **Vectorized** multi-head attention, no `nn.MultiheadAttention` / `scaled_dot_product_attention`, **no dropout on weights** (Note 2) | `MultiHeadAttention` | Section 2 |
| Feed-forward + Add & Norm (from `torch.nn`, Note 4) | `FeedForward`, `nn.LayerNorm` in the layers | Section 3 |
| Encoder self-attn, decoder causal self-attn, encoder–decoder cross-attn | `TransformerEncoderLayer`, `TransformerDecoderLayer` | Section 3 |
| Separate encoder/decoder embeddings, **weight tying** with output projection | `TransformerNMT.__init__` | Section 3 |
| Modular sub-modules combined in a single class (Note 5) | `TransformerNMT` | Section 3 |
| Pad tokens excluded from the loss | `nn.CrossEntropyLoss(ignore_index=pad)` | Section 4 |
| Saving & loading checkpoints (Note 8) | `save_checkpoint`, `load_checkpoint`, `load_transformer` | Section 4 |
| Baseline hyperparameters + experiments with justification | 2-stage sweep + final model (§5) | Section 7 |
| Beam search (Note 6) | `beam_search_decode` | Section 6 |
| BLEU (Note 6) | `evaluate_corpus_bleu` (sacrebleu) | Section 6 |
| Attention visualization (Note 7) | `plot_attention_heatmap`, `show_transformer_attention` | Sections 6, 7 |
| Live test (Note 9) | `normalize_french`, `translate(model, "...")`, saved checkpoint | Sections 1, 6, 7 |

`transformers` is only used to load the tokenizers (Note 1).

---

## 2. Workflow (one sentence through the system)

```
"Je suis étudiant."                                     (raw French)
  │ encode_sentence(tokenizer_fr)                        -> [<s>, je, suis, ..., </s>]   (≤ N ids)
  ▼
src_embedding  = token emb + learned position emb      (B, S, d)
  │ 3 × EncoderLayer: self-attn (pad-masked) → Add&Norm → FFN → Add&Norm
  ▼
enc_out                                                 (B, S, d)
  │
  │   tgt_in = [<s>, i, am, ...]  (training: teacher forcing / inference: the prefix generated so far)
  │   tgt_embedding                                     (B, T, d)
  │   3 × DecoderLayer: causal self-attn → Add&Norm → cross-attn(enc_out) → Add&Norm → FFN → Add&Norm
  ▼
logits = y @ E_tgtᵀ  (tied output projection)          (B, T, V_en)
  │ training: cross-entropy vs tgt_out = [i, am, ..., </s>] (pads ignored)
  │ inference: beam search over decode_step() until </s>
  ▼
"i am a student ."
```

---

## 3. Components and the reasoning behind them

### 3.1 Data (Section 1)
* **The dataset** (from the lab link): 8,701 train / 485 validation / 486 test sentence pairs, already
  lowercased, without accents and with punctuation split off (`je suis dure .` → `i m tough .`).
  Both BPE vocabularies have 3,200 tokens; ids: `<unk>`=0, `<s>`=1, `</s>`=2, `<pad>`=3.
  Sentences are short: on average 9 (fr) / 8 (en) ids, the longest is 18, so **no sentence is truncated**
  at N = 32.
* **`encode_sentence(tokenizer, text, max_len)`** → `[<s>] + BPE ids + [</s>]`, at most `max_len` ids.
  Long sentences are cut *before* `</s>` is appended, so every sequence still ends with `</s>` (the
  model always learns when to stop). The same function is used for training and for translation.
* **`decode_sentence(tokenizer, ids)`** is the inverse. The provided tokenizers mark the start of every
  word with `▁` but have **no decoder** for it, so `tokenizer.decode()` returns `▁i ▁m ▁sad ▁.`. We join
  the pieces and turn `▁` into spaces → `i m sad .` (the same format as the references, which matters for BLEU).
* **`normalize_french(text)`** puts free text typed in the live test into the dataset format
  (`"Je suis étudiant."` → `je suis etudiant .`): lowercase, strip accents, apostrophes → spaces,
  punctuation split off. Without it, capitals/accents become rare or unknown BPE pieces.
* **Lengths.** Source ≤ N ids (N = `max_sequence_length` = 32 = number of positional embeddings).
  Target ≤ N + 1 ids, because the shift drops one token: `tgt_in = tgt[:, :-1]`, `tgt_out = tgt[:, 1:]`,
  both ≤ N, so the decoder never needs a position ≥ N.
* **Dynamic padding.** `collate_nmt_batch` pads each batch only to its own longest sentence (less wasted
  compute than always padding to N). `src_pad_mask` is `True` on real tokens.
* **Causal mask.** `torch.tril` of shape `(1, 1, T, T)`; broadcasting over batch and heads.

### 3.2 Embedding (Section 2)
`token_embedding(ids) + position_embedding(0..L-1)`, no dropout, no scaling.
Both tables are initialized `N(0, 0.02)` (as in BERT/GPT-2, which also use learned positions + tied
output weights). Reason: with weight tying the token table *is* the output layer; PyTorch's default
`N(0, 1)` would give huge initial logits. The `<pad>` row is zero (`padding_idx`) and gets no gradient.

### 3.3 Multi-head attention (Section 2)
Fully vectorized — all heads in one matrix multiply:
1. `Q, K, V = W_q(query), W_k(key), W_v(value)`, then `(B, L, d) → (B, H, L, d/H)` (`view` + `transpose`).
2. `scores = Q Kᵀ / sqrt(d_k)` → `(B, H, L_q, L_k)`.
3. `scores.masked_fill(~mask, -inf)`: masked keys get probability exactly 0 after softmax.
   No row is ever fully masked (every sentence has `<s>`/`</s>`, and a causal row always sees itself),
   so `-inf` never produces NaN.
4. `softmax` (no dropout) → `weights @ V` → merge heads → `W_o`.

One mask argument covers all three uses: `(B,1,1,S)` source padding for encoder self-attn and
cross-attn, `(B,1,T,T)` causal ∧ target-padding for decoder self-attn.

### 3.4 Layers and the model (Section 3)
* **Post-norm** `x = LayerNorm(x + Dropout(sublayer(x)))` — exactly the "Add & Norm" of the lab figure /
  original paper. `hidden_dropout_prob` is applied only to sub-layer outputs (the lab forbids dropout in
  the embeddings and attention weights).
* **FFN**: `Linear(d, 4d) → ReLU → Linear(4d, d)` (ReLU as in the original paper).
* **Weight tying**: `self.output_proj.weight = self.tgt_embedding.token_embedding.weight` — the *same*
  `Parameter` object (checked with `is` in the sanity checks), no output bias.
* **`decode_step`** is stateless: it re-runs the decoder on the whole prefix and returns the logits of the
  last position (+ the last layer's cross-attention). A key/value cache would be faster but more code; with
  prefixes of ≤ 32 tokens it is not needed.

### 3.5 Training (Section 4)
* Adam with the given learning rate, cross-entropy with `ignore_index=<pad>`.
* Reported loss = average over real (non-pad) target tokens; validation perplexity = `exp(loss)`.
* Gradient clipping at norm 1.0 (cheap protection against rare loss spikes with post-norm).
* `fit_model` keeps the checkpoint with the **lowest validation loss** (= early-stopping-style model
  selection without stopping the run).
* Checkpoint contents: model weights, optimizer state (to resume training), epoch, val loss, the model
  config (so `load_transformer(path)` can rebuild the exact architecture) and the loss history.

### 3.6 Beam search, BLEU, attention plots (Section 6)
* **Beam search** processes the `k` beams of one sentence as one batch. Each step it scores every
  extension `score + log p(token)`, takes the top `2k`; candidates ending in `</s>` become finished, the
  best `k` others continue. It stops when `k` hypotheses have finished (or at N tokens) and returns the one
  with the best length-normalized score `Σ log p / len^α` (`α = length_penalty = 0.7`; without it beam
  search prefers too-short outputs). Taking `2k` guarantees `k` non-`</s>` candidates. The initial beam
  scores are `[0, -inf, ...]` so the first step does not produce `k` copies of the same hypothesis.
  `beam_width=1` is greedy decoding.
* The functions only use `encode` / `decode_step`, so they are **model-agnostic**; the LSTM only needs to
  add `reorder_dec_state(dec_state, beam_idx)` for its recurrent state.
* **BLEU** = `sacrebleu.corpus_bleu(hypotheses, [references])` on detokenized text.
* **Attention plots**: for a test sentence, last-layer cross-attention per head, plus encoder
  self-attention and decoder causal self-attention (averaged over heads).
* **`translate(model, fr_text)`** = `normalize_french` → beam search (k=5) → `decode_sentence`; it works for
  any model and is what to use in the live test.

---

## 4. Assumptions and deviations

| # | Assumption / decision | Why |
| :--- | :--- | :--- |
| 1 | `<s>`/`</s>` are added to both source and target; sentences longer than N would be **truncated** (not dropped). | Keeps every pair and every sequence ends with `</s>`. In this dataset no sentence exceeds N, so it never triggers. |
| 2 | Target is allowed N + 1 ids so the shifted decoder input/labels are ≤ N. | Uses all N decoder positions. |
| 3 | Post-norm layers, ReLU FFN. | Matches the lab figure and the original paper. |
| 4 | Embeddings initialized `N(0, 0.02)`, embeddings not multiplied by √d. | Stable start with weight tying (BERT/GPT-2 practice). |
| 5 | Decoder self-attention masks target `<pad>` keys as well as future positions. | The lab says padding must be ignored by attention. (Causality alone would already hide them for real tokens.) |
| 6 | Optimizer Adam (no schedule/warm-up), gradient clipping 1.0. | Lab only fixes the learning rate; this is the simplest stable choice. |
| 7 | Within a run, the saved checkpoint is the epoch with the lowest validation loss. Across runs, the final model is the one with the best greedy validation BLEU (all 485 sentences). | The test split stays untouched until the final numbers, and the last (possibly over-fitted) epoch is never reported. |
| 8 | Stage 2 automatically combines every single change that beat the baseline. | No manual edits between runs, so the notebook runs end to end. (It turned out to be too naive; see §5.2.) |
| 9 | Beam search length penalty α = 0.7, early stop after k finished hypotheses. | Common defaults; avoids the short-output bias. |
| 10 | `decode_sentence` instead of `tokenizer.decode`. | The provided tokenizers have no `▁` decoder (found when the first run produced `▁i ▁m ...` and BLEU ≈ 0). |
| 11 | Live-test input is normalized with `normalize_french`. | The training data is lowercase, accent-free, with split punctuation; raw input must match it. |
| 12 | Beam search / BLEU / heatmap functions were implemented in Section 6 (Person 3's section) in a model-agnostic way. | They are required to produce the Transformer results (Notes 6, 7); Person 3 can reuse them for the LSTM. |

---

## 5. Experiments and results

All numbers come from one complete run of the notebook on Google Colab (T4 GPU). The executed copy, with every
output and figure, is [`results/NLP_Lab_3_Seq2Seq_NMT_executed.ipynb`](./results/NLP_Lab_3_Seq2Seq_NMT_executed.ipynb).
Each epoch takes about 10 s, because the dataset is small.

### 5.1 Stage 1 — one change at a time (full training split, scored on validation)

| Run | Change vs. baseline | Params | Best val loss | Val BLEU (greedy) |
| :--- | :--- | ---: | ---: | ---: |
| **baseline** | lab table (d=32, 4 heads, 3+3 layers, dropout 0.1, lr 1e-3, 10 epochs) | 295,936 | 1.439 | 41.87 |
| lr_3e-4 | learning rate 3e-4 | 295,936 | 2.085 | 13.53 |
| lr_3e-3 | learning rate 3e-3 | 295,936 | 1.339 | 47.82 |
| heads_2 | 2 heads | 295,936 | 1.424 | 43.06 |
| heads_8 | 8 heads | 295,936 | 1.463 | 43.87 |
| layers_2 | 2+2 layers | 266,240 | 1.457 | 42.66 |
| layers_4 | 4+4 layers | 325,632 | 1.404 | 44.80 |
| dropout_0.0 | no dropout | 295,936 | 1.386 | 45.65 |
| dropout_0.3 | dropout 0.3 | 295,936 | 1.546 | 38.01 |
| hidden_64 | d=64, FFN 256 | 763,904 | 1.230 | 49.39 |
| **hidden_128** | d=128, FFN 512 | 2,215,936 | **1.122** | **55.52** |
| epochs_30 | 30 epochs | 295,936 | 1.370 | 48.27 |

![Stage 1 validation loss](./results/transformer_stage1_val_loss.png)

**What the sweep shows (and why):**
* **Model width is the biggest lever.** d=32 is too small for 3,200-token vocabularies: d=64 gives +7.5 BLEU
  and d=128 gives +13.7. The bigger models learn faster too (lower validation loss at every epoch).
* **The baseline underfits.** Everything that adds capacity or learning speed helps: a higher learning rate,
  no dropout, 4 layers, more epochs. Everything that slows learning hurts: lr 3e-4 is far too slow
  in 10 epochs (BLEU 13.5), and dropout 0.3 regularizes a model that isn't overfitting yet.
* **Head count barely matters** at d=32 (±1–2 BLEU, within noise for 485 sentences).
* **30 epochs:** validation loss is lowest around epoch 12, then rises (overfitting). Best-epoch checkpointing
  keeps the good epoch, so more epochs never hurt the saved model, but they waste time.

### 5.2 Stage 2 — combining the improvements (a negative result)

Nine of the eleven changes beat the baseline. The automatic rule combined all of them (d=128, 4+4 layers,
8 heads, no dropout, lr 3e-3, 30 epochs). **That run never learned**: the loss stayed at ≈4.68 (it only learned
word frequencies) from epoch 1 to 30, so its validation BLEU was 0.00.
Reason: this is a **post-norm** Transformer (as in the lab figure). Post-norm models are known to be unstable
at the start of training when the learning rate is high and there is no warm-up. lr 3e-3 was fine for the tiny
3+3-layer d=32 model, but not for one 9× bigger and deeper. The improvements are **not additive**.
A safer stage 2 would add changes one at a time, or use warm-up; we did not run that.

The final selection rule (best validation BLEU over **all** runs) is robust to this, so it picked **hidden_128**.

### 5.3 Final model and test results

**Final Transformer = baseline with `hidden_size=128`, `intermediate_size=512`** (4 heads, 3+3 layers, dropout 0.1,
lr 1e-3, batch 32, N=32). The checkpoint is from the best epoch (7 of 10): after epoch 7 the validation loss
rises again (train 0.23 vs. val 1.25 at epoch 10), so checkpoint selection matters here.

![Final model loss](./results/transformer_final_loss.png)

Test BLEU (486 sentences, sacreBLEU):

| Model | Greedy (k=1) | Beam k=3 | Beam k=5 |
| :--- | ---: | ---: | ---: |
| Baseline (lab table) | 42.51 | 44.70 | 45.00 |
| **Final (hidden_128)** | **52.87** | **54.66** | **54.85** |

* Beam search adds about 2 BLEU over greedy decoding; most of the gain comes already at k=3.
* Example test translations (final, k=5):
  `je vais prendre ma voiture .` → `i m going to take my car .` (exact);
  `ils sont en dessous .` → `they re downstairs .` (exact);
  `il adore les chats .` → `he s a cat person .` (ref: `he s a cat lover .`);
  `il n est pas idiot .` → `he s no fool .` (ref: `he is not stupid .`, correct meaning, different words).
* Live-test style inputs: `Je suis étudiant.` → `i am a student .`. Long, out-of-domain sentences
  (e.g. about the environment) are poor, because the training data is 8.7k short, simple sentences.
* sacreBLEU prints *"It looks like you forgot to detokenize"*: expected, because the dataset itself is
  tokenized (`i m tough .`). Hypotheses and references use the same format, so the scores are consistent.

### 5.4 Attention

Cross-attention of the last decoder layer for `je ne suis pas malheureux .` → `i m not unhappy .`
(one panel per head):

![Cross-attention per head](./results/transformer_cross_attention_heads.png)

The heads learn clean alignments: `i`→`je`, `not`→`ne`/`pas`, `unhappy`→`mal·heure·ux`, `.`→`.`.
Different heads specialize: head 3 looks at `pas` for `m`/`not`, head 1 at `heure`.

![Encoder and decoder self-attention](./results/transformer_self_attention.png)

The decoder self-attention is strictly lower-triangular (the causal mask works). Encoder self-attention is
spread out, mixing context into every source token.

---

## 6. How to run and reproduce

### 6.1 Live test with the committed checkpoint (about 2 minutes, no training)
1. Open `NLP_Lab_3_Seq2Seq_NMT.ipynb` in Google Colab (a GPU is optional for this).
2. The repository is private, so Colab can't download the checkpoint by itself. In the **Files** panel, create
   a folder `checkpoints` and upload `checkpoints/transformer_hidden_128.pt` into it.
   (Running the notebook locally from a clone needs no upload.)
3. Run Sections 0–6, then the last cell (**Live test from the saved checkpoint**):
   ```python
   live_model = load_transformer("./checkpoints/transformer_hidden_128.pt")
   translate(live_model, "Je ne suis pas fatigué.")
   ```
   Inputs work best when they resemble the training data: short, everyday sentences.

### 6.2 Full reproduction (about 35–45 min on a Colab T4)
1. **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all.**
2. Section 0 installs packages and downloads the dataset and tokenizers from the lab Google Drive folder.
   Section 7 runs the sweep, picks the final model, and prints test BLEU, plots and demo translations.
3. Every run is seeded (`set_seed(42)`), so results are reproducible up to GPU nondeterminism. Checkpoints are
   written to `./checkpoints/transformer_<run>.pt`; only the final one is tracked by git.

**Smoke test (a few minutes):** set `QUICK_RUN = True` at the top of Section 7 (2,000 training pairs, 1 epoch per run).

---

## 7. Testing performed

| Test | How | Outcome |
| :--- | :--- | :--- |
| Data pipeline | Section 1 check cell prints a batch: shapes, the `<s>`/`</s>` shift between `tgt_in` and `tgt_out`, padding, the causal mask, and length statistics | ✔ correct shift and masks; 0 % of sentences longer than N |
| Output shapes | sanity check cell (Section 3) | ✔ logits `(B, T, V)`, attention `(B, H, L_q, L_k)`, one map per layer |
| Weight tying | `output_proj.weight is tgt_embedding.token_embedding.weight` | ✔ same Parameter |
| Attention is a distribution and ignores `<pad>` | rows sum to 1; exactly 0 weight on padded source keys | ✔ |
| Causality | changing target token 3 leaves logits 0–2 unchanged and changes 3+; position 0 attends only to itself | ✔ |
| Padding invariance | changing the ids under source `<pad>` does not change the output | ✔ |
| `decode_step` = `forward` | next-token logits from incremental decoding equal the teacher-forced logits | ✔ |
| Checkpoint save/load | every evaluation in Section 7 reloads the model from disk via `load_transformer` (architecture rebuilt from the stored config) | ✔ the reloaded models give the reported BLEU; stored epoch/val loss match the training log |
| End-to-end | Kaggle smoke run, then two full Colab runs | ✔ The smoke run exposed a cell-ordering bug: the sweep used BLEU before Section 6 defined it, so the experiments moved to Section 7. The first full run exposed the `▁` decoding bug (BLEU ≈ 0.06). After both fixes: test BLEU 54.85. |
| Normalization / detokenization | `normalize_french` and the `▁` join checked locally on sample strings | ✔ `"J’ai été là, non?"` → `j ai ete la , non ?` |

**Differences between the committed notebook and the executed copy in `results/`.** After the run, the
live-test code was reorganized. No model, training or evaluation logic changed:
* `load_transformer` moved from the Section 7 results cell to Section 4, next to `load_checkpoint`.
* `translate(model, text)` moved to Section 6 (it was `translate(text, model=None)` in the demo cell), and
  `live_translate_demo` now uses it, so both models get the same input normalization.
* A final "Live test from the saved checkpoint" cell was added (§6.1).
