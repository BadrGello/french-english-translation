# CSE: NLP — Lab 3: Sequence-to-Sequence Models (NMT)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BadrGello/Natural-Language-Processing-Lab-3/blob/main/NLP_Lab_3_Seq2Seq_NMT.ipynb)

French → English Neural Machine Translation implementing both a **from-scratch Encoder–Decoder Transformer** and a **Bi-LSTM + Additive Attention** model inside a single Google Colab notebook: [`NLP_Lab_3_Seq2Seq_NMT.ipynb`](./NLP_Lab_3_Seq2Seq_NMT.ipynb).

---

## Team Division (3 Members — 2 on Start/Transformer, 1 on Bi-LSTM & Evaluation)

| Member | Notebook Sections | Scope |
| :--- | :--- | :--- |
| **Person 1** *(Start + Transformer Part 1A)* | **Sections 1 & 2** | `NMTDataset`, BPE tokenization (`text_fr` → `text_en`), `collate_nmt_batch`, padding & causal masks, `TokenAndPositionalEmbedding` (learned positional embeddings, no dropout), vectorized `MultiHeadAttention` from scratch (no `nn.MultiheadAttention` / `scaled_dot_product_attention`, no attention dropout). |
| **Person 2** *(Transformer Part 1B + Shared Training)* | **Sections 3 & 4** | `TransformerEncoderLayer`, `TransformerDecoderLayer`, `TransformerNMT` with decoder weight tying (`output_proj.weight = token_emb.weight`), shared training/validation loop (`ignore_index=PAD_ID_EN`), checkpoint save/load, Part 1 baseline + hyperparameter experiments. |
| **Person 3** *(Part 2 Bi-LSTM + Beam Search & Eval)* | **Sections 5 & 6** | `AdditiveAttention` (Bahdanau), `Seq2SeqLSTM` (Bi-LSTM encoder, linear state init projection, unidirectional LSTM decoder, combined output layer), Part 2 baseline + hyperparameter experiments, `beam_search_decode`, BLEU evaluation, attention visualization heatmaps, live demo helper. |

---

## Shared Model Contract

Both `TransformerNMT` and `Seq2SeqLSTM` expose the exact same 3 methods so training, checkpointing, Beam Search, BLEU, and visualization work without modification across both architectures:

1. `logits, attn_info = model(src_ids, tgt_in_ids, src_pad_mask)`
2. `enc_state = model.encode(src_ids, src_pad_mask)`
3. `next_logits, dec_state, step_attn = model.decode_step(tgt_prefix_ids, enc_state, src_pad_mask, dec_state)`

---

## Running on Google Colab

1. Open `NLP_Lab_3_Seq2Seq_NMT.ipynb` in **Google Colab** with a **T4 GPU** runtime (`Runtime → Change runtime type → T4 GPU`).
2. Run **Section 0** — it automatically downloads `parallel_en_fr_corpus`, `tokenizer_fr`, and `tokenizer_en` from the lab Google Drive folder and initializes `TransformerConfig` and `LSTMConfig`.
3. To avoid `.ipynb` merge conflicts while working in parallel:
   - Each member edits **only their assigned sections** (Sections `1–2`, `3–4`, or `5–6`) and clears cell outputs (`Edit → Clear all outputs`) before committing.
