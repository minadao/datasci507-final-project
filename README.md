# Genre Recognition and Text-Based Search for Music with Pretrained Audio–Language Embeddings

DATASCI 507 final project (individual). Author: Mina Dao

This project asks how much **genre information** a pretrained audio–language model (LAION-CLAP) captures, and whether it can **recognize or find music from text alone**. On the FMA-small dataset (8,000 clips, 8 genres) it compares handcrafted librosa features with frozen CLAP audio embeddings under the same classifier, and evaluates CLAP zero-shot genre prediction and text-to-music search.

The full write-up is in [`report/`](report/) (IEEE conference format).

## Main results

All test scores use FMA's official test split (800 clips). Chance is 0.125.

| Approach | Accuracy | Macro-F1 |
|---|---|---|
| A. Librosa features (518) + logistic regression | 0.451 | 0.449 |
| B. Librosa features + random forest | 0.475 | 0.473 |
| **C. CLAP embeddings + logistic regression** | **0.589** | **0.584** |
| D. CLAP zero-shot (prompt ensemble, no training) | 0.369 | 0.279 |

- **CLAP embeddings beat handcrafted features** by 13.8 points with the same classifier.
- **Zero-shot depends heavily on wording:** accuracy ranges from 0.244 to 0.397 across six prompt templates.
- **Text search works for concrete sounds, not broad genres:** genre prompts reach mean precision@10 of 0.312 ("Instrumental" 0.90, "Pop" 0.00). For 10 free-form queries judged by listening, precision@5 is 0.66 (piano, orchestral, fast rock: 5/5; dance pop, rap, experimental: 1/5).

![Model comparison](results/full/fig_model_comparison.png)

## Repository structure

```
.
├── README.md
├── requirements.txt 
├── clap_music_search.py      # CLAP embeddings, zero-shot genre prediction, prompt-template comparison, text search
├── genre_classifier.py       # compares approaches A-D on the official split, makes the main figures
├── baseline_only.py          # librosa-feature baseline only (no audio or GPU needed)
├── fma_clap_colab.ipynb      # runs everything on Google Colab + Google Drive
├── results/full/             # outputs of the full run (7,997 clips)
│   ├── model_comparison.csv          # table above
│   ├── prompt_template_comparison.csv
│   ├── genre_precision_at_10.csv
│   ├── free_query_results.csv        # top-10 results for 20 free-form queries
│   ├── free_query_results.xlsx       # same, with my listening judgments (0/1) for 10 queries
│   ├── failed_clips.csv              # 3 MP3s that could not be decoded
│   └── fig_*.png                     # figures used in the report
└── report/                   # IEEE paper: main.tex, figures, final PDF
```

## Data

[Free Music Archive (FMA)](https://github.com/mdeff/fma), `fma_small` subset: 8,000 clips of 30 s, 8 balanced genres (Electronic, Experimental, Folk, Hip-Hop, Instrumental, International, Pop, Rock), official split 6,400 / 800 / 800. The data is **not included** in this repository; download it from the FMA README:

- `fma_metadata.zip` (342 MiB): labels, splits, 518 precomputed librosa features
- `fma_small.zip` (7.2 GiB): the audio

3 MP3s could not be decoded and were skipped, leaving 7,997 clips (6,397 / 800 / 800).

## Method (short)

- **CLAP embedding:** each clip is resampled to 48 kHz and cut into three 10-s windows; the window embeddings from `laion/clap-htsat-unfused` are normalized and averaged into one 512-d vector. CLAP is frozen (no fine-tuning).
- **Supervised (A–C):** classifiers are trained on the training split, the regularization strength `C` is chosen on the validation split, and each model is scored once on the test split. A and C use the identical classifier, so the comparison isolates the representation.
- **Zero-shot (D):** each genre name is inserted into six prompt templates (`"a {} song"`, `"{} music"`, `"some {} tunes"`, `"listening to some {}"`, `"the genre is {}"`, `"just some {} music"`); their text embeddings are averaged, and each clip gets the genre with the highest cosine similarity.
- **Text search:** queries are embedded with CLAP's text encoder and clips ranked by cosine similarity. Genre prompts are scored with precision@10 using FMA labels. Free-form queries were judged by listening (first 10–15 s; a result counts only if it *sounds* like the query; vocal details were ignored, except that the rap query required rapping).

## How to run

### Option 1: Google Colab (recommended, needs a GPU for the CLAP step)

1. Put `clap_music_search.py`, `genre_classifier.py` and `fma_clap_colab.ipynb` in a Google Drive folder named `fma-project` (optionally also `fma_metadata/`).
2. Open the notebook in Colab, set **Runtime → Change runtime type → GPU**, and run the cells in order:
   - cell 1 mounts Drive, cell 2 installs packages, cell 3 downloads and checks FMA (several minutes),
   - cell 4 is a 200-clip test, cell 5b is the full run (about 1–2 hours on a free T4 GPU),
   - cell 6 shows the results, cell 7 plays the free-form search results for listening.

### Option 2: locally

```bash
pip install -r requirements.txt
# download and unzip fma_metadata.zip and fma_small.zip (see Data above)

# baseline only: minutes on a laptop, no audio needed
python baseline_only.py --meta fma_metadata --out results/baseline

# CLAP pipeline: quick test, then full run (full run is slow without a GPU)
python clap_music_search.py --meta fma_metadata --audio fma_small --out results/test --limit 200
python genre_classifier.py  --meta fma_metadata --audio fma_small --out results/test --limit 200
python clap_music_search.py --meta fma_metadata --audio fma_small --out results/full
python genre_classifier.py  --meta fma_metadata --audio fma_small --out results/full
```

Run `clap_music_search.py` before `genre_classifier.py` with the same `--out` and `--limit`: the second script reuses the cached embeddings. Embedding is checkpointed every 200 clips, so an interrupted run resumes when you run the same command again. `--limit N` uses a balanced random subset of about N clips (seed 507).

If `librosa` cannot read the MP3s, install `ffmpeg`.

## Notes on reproducibility

- Embeddings were computed on a Google Colab T4 GPU with Python 3.13 and recent `transformers`. Newer `transformers` versions return an output object instead of a tensor from `get_audio_features` / `get_text_features`; `clap_music_search.py` handles both.
- Results are from a single official train/test split. With 800 test clips the standard error of an accuracy near 0.5 is about 0.018.
- The listening judgments are subjective (one listener, 10 queries × top 5).

## Use of generative AI

The report's acknowledgement section describes how AI tools were used.

## References

1. G. Tzanetakis and P. Cook, "Musical genre classification of audio signals," *IEEE Trans. Speech Audio Process.*, 10(5), 2002.
2. M. Defferrard, K. Benzi, P. Vandergheynst, and X. Bresson, "FMA: A Dataset for Music Analysis," *ISMIR*, 2017. [arXiv:1612.01840](https://arxiv.org/abs/1612.01840)
3. Y. Wu et al., "Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation," *ICASSP*, 2023. [arXiv:2211.06687](https://arxiv.org/abs/2211.06687)
4. B. Elizalde, S. Deshmukh, M. Al Ismail, and H. Wang, "CLAP: Learning Audio Concepts From Natural Language Supervision," *ICASSP*, 2023.
5. I. Manco, E. Benetos, E. Quinton, and G. Fazekas, "Contrastive Audio-Language Learning for Music," *ISMIR*, 2022. [arXiv:2208.12208](https://arxiv.org/abs/2208.12208)
6. LAION, [`laion/clap-htsat-unfused`](https://huggingface.co/laion/clap-htsat-unfused), Hugging Face model card.

The full reference list is in the report.
