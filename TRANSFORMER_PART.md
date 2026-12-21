# Part 1 — Transformer (French → English): implementation guide

This document explains everything implemented for the **Transformer part** of Lab 3, so you can follow
(and defend) every line during the discussion. The code is in
[`NLP_Lab_3_Seq2Seq_NMT.ipynb`](./NLP_Lab_3_Seq2Seq_NMT.ipynb): Sections 1–4 (data, model, training, checkpoints)
and Section 6 (experiments and results). Beam search, BLEU and the attention plots are the shared, model-agnostic
functions of Section 5, written by Person 3 for both models. Section 9 compares the two models and holds the live demo.

**Headline result:** the final Transformer (lab baseline with `hidden_size=128`) reaches **54.85 test BLEU**
(beam k=5), compared with 45.00 for the lab baseline (§5). These numbers were measured with the original beam search,
before Part 2 was added. Re-scored with the current beam search shared with the Bi-LSTM (Section 6.2), the same checkpoint
gets **54.89** at beam 4 and **54.95** at beam 5; the Bi-LSTM gets 59.37 at beam 4 (§5.5).

**Files**

| Path | What it is |
| :--- | :--- |
| `NLP_Lab_3_Seq2Seq_NMT.ipynb` | the code (team notebook) |
| `checkpoints/transformer_hidden_128.pt` | the trained final Transformer, loaded by Section 6.2, the live test (§6.1) and the Section 9 demo |
| `results/NLP_Lab_3_Seq2Seq_NMT_executed.ipynb` | the full Colab run of the notebook **before Part 2 was added**: the hyperparameter sweep (§5) with every output and figure |
| `results/transformer_*.png` | the figures used below |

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
| Baseline hyperparameters + experiments with justification | 2-stage sweep (§5), final model reloaded or retrained | Section 6 (6.1 sweep, 6.2 final model) |
| Beam search (Note 6) | `beam_search_decode` | Section 5 |
| BLEU (Note 6) | `evaluate_corpus_bleu` (sacrebleu) | Section 5 |
| Attention visualization (Note 7) | `visualize_attention` (head-averaged), `show_transformer_attention` (per head + self-attention) | Sections 5, 6 |
| Live test (Note 9) | `normalize_french`, `translate_tf("...")`, `interactive_translate_demo`, saved checkpoint | Sections 1, 5, 6, 9 |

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

### 3.6 Beam search, BLEU, attention plots (Section 5, shared with Part 2)
These functions are Person 3's shared implementation; they only use the `encode` / `decode_step` contract, so the
same code decodes and scores both models.
* **Beam search** (current version): the input is first normalized with `normalize_french`. Each live hypothesis
  keeps its own token ids, cumulative log-probability, decoder state and attention rows. Every step expands each
  live hypothesis with its top `k` tokens (`<s>` and `<pad>` are never allowed), ranks all candidates by the GNMT
  length-normalized score `Σ log p / ((5 + len) / 6)^α` (`α = length_penalty = 0.7`; without it beam search prefers
  too-short outputs), keeps the best `k` live ones and moves the ones ending in `</s>` to the finished list. It stops
  once `k` hypotheses have finished and none of the live ones scores better, or at N tokens. `beam_width=1` is
  greedy decoding.
* **The original version** (used for every number in §5): the `k` beams of one sentence ran as one batch, the top
  `2k` candidates were taken each step, the score was `Σ log p / len^α`, and it stopped after `k` finished
  hypotheses. Same idea, slightly different length penalty and stopping rule, so scores can differ a little.
* **BLEU** = `sacrebleu.corpus_bleu(hypotheses, [references])` on detokenized text (`evaluate_corpus_bleu` /
  `evaluate_bleu`).
* **Attention plots**: `visualize_attention` shows the last-layer cross-attention averaged over heads (the same view
  as for the LSTM). Section 6.2's `show_transformer_attention` adds one panel per head, plus encoder self-attention and
  decoder causal self-attention (averaged over heads).
* **Live test**: `translate_tf(fr_text)` in Section 6.2 = beam search (k=4) on the final Transformer, which includes
  `normalize_french` and `decode_sentence`. `interactive_translate_demo` (last cell, Section 9) shows both models side
  by side.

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
| 9 | Beam search length penalty α = 0.7 (`len^α` in the original version, GNMT `((5 + len)/6)^α` in the current one), early stop once k hypotheses have finished. | Common defaults; avoids the short-output bias. |
| 10 | `decode_sentence` instead of `tokenizer.decode`. | The provided tokenizers have no `▁` decoder (found when the first run produced `▁i ▁m ...` and BLEU ≈ 0). |
| 11 | Live-test input is normalized with `normalize_french`. | The training data is lowercase, accent-free, with split punctuation; raw input must match it. |
| 12 | The first beam search / BLEU / heatmap functions were written for the Transformer results; Person 3 later replaced them with the current implementation (now Section 5), also model-agnostic. Section 6.2 uses the current one. | One shared implementation means both models are decoded and scored the same way. |

---

## 5. Experiments and results

All numbers in §5.1–5.4 come from one complete run of the notebook on Google Colab (T4 GPU), made before Part 2 was
added. The sweep cells and their recorded outputs are in **Section 6.1** of the notebook; the full executed copy of that
run is [`results/NLP_Lab_3_Seq2Seq_NMT_executed.ipynb`](./results/NLP_Lab_3_Seq2Seq_NMT_executed.ipynb).
Section 6.2 then scores the final model with the current beam search (§5.5). Each epoch takes about 10 s, because the
dataset is small.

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

### 5.5 Re-scoring with the current beam search, and the comparison with the Bi-LSTM

Part 2 replaced the beam search (§3.6), and the Bi-LSTM's **59.37** test BLEU (beam 4; greedy 58.03) was measured
with the new version. The 54.85 above therefore isn't directly comparable to it. Section 6.2 of the notebook reloads
`transformer_hidden_128.pt` and scores it on the test split with the **same** `beam_search_decode` / `evaluate_bleu`
as the LSTM, at beam 1, 4 and 5 (step 2). Section 9 puts both models side by side. The heatmaps (steps 3a, 3b) are
saved to `results/transformer_attention_test_*.png`, `results/transformer_cross_attention_heads.png` and
`results/transformer_self_attention.png`.

**Results** (notebook Section 6.2, Colab T4, committed checkpoint; Bi-LSTM numbers from Person 3's run in Section 8):

| Model | Parameters | Greedy (k=1) | Beam k=4 | Beam k=5 |
| :--- | ---: | ---: | ---: | ---: |
| Transformer (hidden_128), current beam search | 2,215,936 | 52.87 | **54.89** | 54.95 |
| Bi-LSTM + attention (dropout_0_1) | 16,040,576 | 58.03 | **59.37** | — |

* The current beam search gives almost the same Transformer score as the original one (54.95 vs 54.85 at beam 5;
  greedy is identical, 52.87), so the change of decoder is not what separates the two models.
* With the same decoding and scoring, the Bi-LSTM is about **4.5 BLEU** better at beam 4, with about **7 times** as many
  parameters. Most of them are in its 512-unit bidirectional LSTM and its output layer over `[decoder state; context;
  previous embedding]`. The dataset is small (short, everyday sentences), so the larger recurrent model still has the
  edge; the Transformer gained the most from extra width (§5), which points the same way.
* Beam search helps both models by about 1.3–2 BLEU over greedy decoding.
* In the step 2 examples, the remaining Transformer errors are mostly valid paraphrases ("he s a cat person" for
  "he s a cat lover", "i m not unhappy" for "i m not miserable"), which BLEU scores as errors. A real failure from the
  live test: "Il fait très beau aujourd'hui." → "he is a very good today ."

---

## 6. How to run and reproduce

### 6.1 Results and live test with the committed checkpoint (no training)
1. Open `NLP_Lab_3_Seq2Seq_NMT.ipynb` in Google Colab (a GPU is optional, but it makes the BLEU step much faster).
2. The repository is private, so Colab can't download the checkpoint by itself. In the **Files** panel, create
   a folder `checkpoints` and upload `checkpoints/transformer_hidden_128.pt` into it.
   (Running the notebook locally from a clone needs no upload.)
3. Run notebook Sections 0–5, skip Section 6.1 (the sweep, which keeps its recorded outputs), then run
   **Section 6.2**. Step 1 loads the checkpoint, step 2 prints the test BLEU, and step 4 is the live test:
   ```python
   translate_tf("Je ne suis pas fatigué.")
   ```
   Inputs work best when they resemble the training data: short, everyday sentences.
   The interactive demo with both models is the last cell (Section 9). It needs the LSTM checkpoint, which only
   exists after Section 8 has run in the same Colab session; type `quit` to stop it.

### 6.2 Reproduction
* **Final model only (about 2 min on a Colab T4):** set `RETRAIN_TRANSFORMER = True` in notebook Section 6.2 step 1. It trains
  the final configuration with the same seed, data order and initialization as the original run, and saves it to
  `checkpoints/transformer_retrained.pt` (the committed checkpoint is never overwritten). Results match up to GPU
  nondeterminism.
* **The whole sweep (about 35–45 min):** run the cells of notebook Section 6.1. They run the 12 stage-1 runs and the
  combined run, pick the final model and print the test BLEU of the baseline and the final model. This replaces the
  recorded outputs and rewrites `checkpoints/transformer_*.pt` (including `transformer_hidden_128.pt`, retrained with
  the same seed). `QUICK_RUN = True` in the first 6.1 cell is a few-minute smoke test (2,000 training pairs, 1 epoch
  per run). Every run is seeded (`set_seed(42)`).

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
| Checkpoint save/load | every evaluation in Section 6 reloads the model from disk via `load_transformer` (architecture rebuilt from the stored config) | ✔ the reloaded models give the reported BLEU; stored epoch/val loss match the training log |
| End-to-end | Kaggle smoke run, then two full Colab runs | ✔ The smoke run exposed a cell-ordering bug: the sweep used BLEU before the beam search / BLEU section defined it, so the experiments moved after it. The first full run exposed the `▁` decoding bug (BLEU ≈ 0.06). After both fixes: test BLEU 54.85. |
| Normalization / detokenization | `normalize_french` and the `▁` join checked locally on sample strings | ✔ `"J’ai été là, non?"` → `j ai ete la , non ?` |
| Current Section 6 | run locally with the notebook's real code, stand-in tokenizers and a 10-sentence stand-in dataset: the whole 6.1 sweep (12 runs + stage 2 + the test-BLEU cell) with the current shared functions, then 6.2 with the committed checkpoint: loading, retraining (`RETRAIN_TRANSFORMER = True`), BLEU at beam 1/4/5, both heatmap cells, the comparison with and without LSTM results, the live test | ✔ every cell runs and every figure is saved. Then run in Colab on a T4 with the real data: test BLEU 52.87 / 54.89 / 54.95 at beam 1 / 4 / 5 (§5.5). |

**Differences between the current notebook and the executed copy in `results/`.** Sections 1–4 (data, model,
training, checkpoints) are unchanged, except that the Section 0 download check now looks for three specific files.
Since that run:
* `load_transformer` moved from the old Section 7 results cell to Section 4, next to `load_checkpoint`.
* Part 2 was added (Person 3). It replaced the beam search / BLEU / plotting functions with the current
  implementation (§3.6), removed `translate(model, text)`, and removed the old sweep section.
* The Transformer results section was then rebuilt by merging that run back in. **6.1** holds the original sweep cells (stage 1, stage 2, the
  baseline/final test BLEU) with their recorded outputs; their code runs unchanged with the current functions. The
  test-BLEU numbers in 6.1 were produced with the original beam search, so re-running that cell can change them
  slightly. The original attention and live-test cells were left out, because they call functions Part 2 replaced.
  **6.2** reloads (or retrains) the final model and evaluates it with the current shared functions (§5.5).
* Finally the notebook was reordered (no code changed): shared evaluation tools (5) → Part 1 results (6) → Part 2
  model (7) → Part 2 results (8) → comparison & live demo (9). A top-to-bottom run of every code cell in the new order
  with stand-in data passed, including the comparison with both models and the demo.
* The outputs of the Section 1 data check and the Section 3 sanity checks also come from that run (same code).
