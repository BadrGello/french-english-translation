# French to English translation

Two models that translate short French sentences into English, built in PyTorch and tested on the same sentences:

- a **Transformer** written from scratch, attention included
- a **bidirectional LSTM** with attention

[Open the notebook in Colab](https://colab.research.google.com/github/BadrGello/french-english-translation/blob/main/NLP_Lab_3_Seq2Seq_NMT.ipynb)

## Results

BLEU score on 486 test sentences (higher is better):

| Model | Parameters | Greedy | Beam search |
|---|---|---|---|
| Transformer | 2.2 million | 52.87 | 54.89 |
| Bi-LSTM with attention | 16.0 million | 58.03 | **59.37** |

The LSTM wins, but it is about 7 times bigger, so this isn't a fair fight between the two designs.

Some translations from the Transformer:

| French | Our translation | Expected |
|---|---|---|
| je vais prendre ma voiture . | i m going to take my car . | the same |
| il n est pas idiot . | he s no fool . | he is not stupid . |
| Il fait très beau aujourd'hui. | he is a very good today . | (wrong: it means "the weather is lovely today") |

## What we learned

- **Size mattered most.** Making the Transformer four times wider raised its validation BLEU from 41.87 to 55.52. Nothing else came close.
- **Good changes don't always add up.** Nine settings each beat the baseline. Used together, the model learned nothing and scored 0, most likely because the learning rate was too high for the bigger model.
- **Training longer didn't help.** In the 30-epoch run, the validation loss was lowest around epoch 12 and then got worse.

This is where the Transformer looks in the French sentence as it writes each English word:

![Attention heatmaps, one per head](results/transformer_cross_attention_heads.png)

## Data

8,701 sentence pairs for training, 485 for validation and 486 for testing. They are short, lowercase and have no accents, so long or formal sentences come out badly.

## Run it

1. Open the notebook in Colab and choose a T4 GPU.
2. Run sections 0 to 5. This downloads the data and sets up the Transformer.
3. To use our trained Transformer, run this in a new cell, then run section 6.2. Without it, the model trains again in about 2 minutes.

   ```
   !wget -nc -P checkpoints https://github.com/BadrGello/french-english-translation/raw/main/checkpoints/transformer_hidden_128.pt
   ```

4. Sections 7 to 9 train the LSTM (about 10 minutes) and let you type your own sentences.

## Made by

Badr Elsayed, Abdelrahman Amgad and Braa Mostafa, for an NLP course at Alexandria University.
