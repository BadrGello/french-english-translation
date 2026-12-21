# CSE: NLP — Lab 3: Sequence-to-Sequence Models (NMT)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BadrGello/Natural-Language-Processing-Lab-3/blob/main/NLP_Lab_3_Seq2Seq_NMT.ipynb)

French → English Neural Machine Translation implementing both a **from-scratch Encoder–Decoder Transformer** and a **Bi-LSTM + Additive Attention** model inside a single Google Colab notebook: [`NLP_Lab_3_Seq2Seq_NMT.ipynb`](./NLP_Lab_3_Seq2Seq_NMT.ipynb).

---

## Team Division (3 Members — 2 on Start/Transformer, 1 on Bi-LSTM & Evaluation)

| Member | Notebook Sections | Scope |
| :--- | :--- | :--- |
| **Person 1** *(Start + Transformer Part 1A)* | **Sections 1 & 2** | `NMTDataset`, BPE tokenization (`text_fr` → `text_en`), `collate_nmt_batch`, padding & causal masks, `TokenAndPositionalEmbedding` (learned positional embeddings, no dropout), vectorized `MultiHeadAttention` from scratch (no `nn.MultiheadAttention` / `scaled_dot_product_attention`, no attention dropout). |
| **Person 2** *(Transformer Part 1B + Shared Training)* | **Sections 3, 4 & 6** | `TransformerEncoderLayer`, `TransformerDecoderLayer`, `TransformerNMT` with decoder weight tying (`output_proj.weight = token_emb.weight`), shared training/validation loop (`ignore_index=PAD_ID_EN`), checkpoint save/load, Part 1 baseline + hyperparameter experiments, Transformer results (**Section 6**). |
| **Person 3** *(Part 2 Bi-LSTM + Beam Search & Eval)* | **Sections 5, 7 & 8** | shared `beam_search_decode`, BLEU evaluation, attention visualization heatmaps, live demo helper (Section 5); `AdditiveAttention` (Bahdanau), `Seq2SeqLSTM` (Bi-LSTM encoder, linear state init projection, unidirectional LSTM decoder, combined output layer) (Section 7); Part 2 baseline + hyperparameter experiments and results (Section 8). |
| **All** | **Section 9** | Comparison of the two models and the interactive live demo. |

---

## Shared Model Contract

Both `TransformerNMT` and `Seq2SeqLSTM` expose the exact same 3 methods so training, checkpointing, Beam Search, BLEU, and visualization work without modification across both architectures:

1. `logits, attn_info = model(src_ids, tgt_in_ids, src_pad_mask)`
2. `enc_state = model.encode(src_ids, src_pad_mask)`
3. `next_logits, dec_state, step_attn = model.decode_step(tgt_prefix_ids, enc_state, src_pad_mask, dec_state)`
4. Only for models with a recurrent decoder state (the LSTM): `dec_state = model.reorder_dec_state(dec_state, beam_idx)` — used by beam search to keep the state of the surviving beams.

## Status & Results

| Part | Status | Test BLEU | Details |
| :--- | :--- | ---: | :--- |
| 1. Transformer | **done**: model and training in Sections 1–4, experiments and results in Section 6 | **54.89** (beam 4), 54.95 (beam 5); greedy 52.87; lab baseline config: 45.00 | [`TRANSFORMER_PART.md`](./TRANSFORMER_PART.md) |
| 2. Bi-LSTM + attention | **done**: Section 7 (model), Section 8 (experiments, BLEU, heatmaps) | **59.37** (beam 4); greedy 58.03 | Section 8 outputs in the notebook, `results/lstm_*` |

Both models are scored with the **same** beam search and BLEU code (Section 5). At beam 4 the Bi-LSTM is about 4.5 BLEU
ahead (59.37 vs 54.89), with about 7 times as many parameters (16.0M vs 2.2M); see
Section 9 of the notebook and [`TRANSFORMER_PART.md` §5.5](./TRANSFORMER_PART.md). Section 6.1 also keeps the Transformer's original test scores
(54.85 at beam 5, measured before Part 2 with the earlier beam search).

## Repository Layout

| Path | Contents |
| :--- | :--- |
| `NLP_Lab_3_Seq2Seq_NMT.ipynb` | the team notebook. Order: setup (0) → Part 1 Transformer (1–4) → shared beam search / BLEU / plots (5) → Part 1 results (6) → Part 2 Bi-LSTM (7–8) → comparison & live demo (9). Recorded outputs: Section 8 from Person 3's run; Section 6.1 (Transformer sweep) and the Section 1/3 checks from the original Transformer run; Section 6.2 from a Colab T4 run with the committed checkpoint. |
| `TRANSFORMER_PART.md` | Part 1 walkthrough: design, assumptions, experiments, results, tests |
| `checkpoints/transformer_hidden_128.pt` | trained final Transformer (the only tracked checkpoint) |
| `results/NLP_Lab_3_Seq2Seq_NMT_executed.ipynb` | the full executed Colab run of the notebook **before Part 2 was added** (its sweep cells and outputs are now merged into Section 6.1) |
| `results/transformer_*.png` | Transformer figures (loss curves, attention) |
| `results/lstm_*` | Bi-LSTM attention heatmaps, per-epoch experiment log, checkpoint reload check |

---

## Running on Google Colab

1. Open `NLP_Lab_3_Seq2Seq_NMT.ipynb` in **Google Colab** with a **T4 GPU** runtime (`Runtime → Change runtime type → T4 GPU`).
2. Run **Section 0** — it automatically downloads `parallel_en_fr_corpus`, `tokenizer_fr`, and `tokenizer_en` from the lab Google Drive folder and initializes `TransformerConfig` and `LSTMConfig`.
3. **Transformer results and live test without training:** upload `checkpoints/transformer_hidden_128.pt` into a `checkpoints/` folder in Colab's Files panel (the repo is private). Run Sections 0–5, skip Section 6.1 (the sweep, which keeps its recorded outputs), then run **Section 6.2**. Sections 7–9 (Bi-LSTM, comparison, demo) are not needed for this. Without the uploaded file, 6.2 retrains the final configuration (about 2 min on a T4). See [`TRANSFORMER_PART.md` §6](./TRANSFORMER_PART.md#6-how-to-run-and-reproduce).
   - **Run all** reruns everything and replaces the recorded outputs: 35–45 min for the Transformer sweep in 6.1 plus about 10 min for the 5 LSTM runs. The last cell is the interactive demo of both models (Section 9): type French sentences, then `quit` to stop.
4. To avoid `.ipynb` merge conflicts while working in parallel:
   - Each member edits **only their assigned sections** (Sections `1–2`, `3–4`, or `5–6`) and clears cell outputs (`Edit → Clear all outputs`) before committing.
