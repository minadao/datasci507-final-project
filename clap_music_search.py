"""
Text-to-music search on FMA (small subset) with LAION-CLAP.

Steps
  1. Load FMA metadata and pick the `small` subset (8,000 clips, 8 genres).
  2. Embed every clip with CLAP (cached to disk, do this once).
  3. Evaluate: zero-shot genre accuracy + precision@10 for genre prompts.
  4. Run free-form queries and save top-10 results to CSV for manual judging.
  5. Make two figures: confusion matrix and precision@10 bar chart.

Setup (Colab with a GPU is recommended):
  pip install torch transformers librosa pandas numpy scikit-learn matplotlib seaborn tqdm
  # Download from https://github.com/mdeff/fma (links in the README):
  #   fma_metadata.zip  -> unzip so you have fma_metadata/tracks.csv
  #   fma_small.zip     -> unzip so you have fma_small/000/000002.mp3 ...

Usage:
  python clap_music_search.py --meta fma_metadata --audio fma_small --out results
  python clap_music_search.py ... --limit 200      # quick test on 200 clips first!
"""
import argparse
import ast
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from tqdm import tqdm
from transformers import ClapModel, ClapProcessor

MODEL_NAME = "laion/clap-htsat-unfused"
SR = 48_000          # CLAP expects 48 kHz audio
WIN_SEC = 10         # CLAP's unfused model looks at ~10 s windows
N_WIN = 3            # a 30 s clip -> three 10 s windows, embeddings averaged

# Prompt templates for zero-shot genre prediction. {} is replaced by the genre name.
# The script scores each template separately AND an "ensemble" (the average of all
# templates' text embeddings), and uses the ensemble for the main figures.
TEMPLATES = [
    "a {} song",
    "{} music",
    "some {} tunes",
    "listening to some {}",
    "the genre is {}",
    "just some {} music",
]

# Free-form queries for the manual part of the evaluation.
FREE_QUERIES = [
    "upbeat dance pop with female vocals",
    "slow sad pop ballad with guitar",
    "catchy pop song with male vocals",

    "fast energetic electronic dance beat",
    "bright synth pop with a catchy melody",
    "heavy bass drops for partying",

    "fast rock with electric guitars",
    "powerful rock song with male vocals",
    "emotional rock ballad with guitar solo",

    "rapping over a heavy trap beat",
    "chill hip-hop beat with smooth rap",

    "traditional Asian instruments",
    "folk melody with traditional drums",

    "soft acoustic guitar with gentle vocals",
    "warm folk song with acoustic strumming",

    "calm emotional piano instrumental",
    "dramatic orchestral music",
    "peaceful instrumental music with strings",

    "noisy experimental sounds",                  
    "strange glitchy electronic textures",
]


# 1. Metadata
def load_metadata(meta_dir: Path, limit: int | None = None) -> pd.DataFrame:
    # tracks.csv has a 2-level column header (features.csv has 3)
    tracks = pd.read_csv(meta_dir / "tracks.csv", 
                         index_col=0, header=[0, 1]).sort_index(axis=1)
    # keep only the small subset
    subset = tracks["set", "subset"]
    df = tracks[subset == "small"].copy()
    out = pd.DataFrame(
        {
            "genre": df["track", "genre_top"],
            "split": df["set", "split"],
            "title": df["track", "title"],
        }
    )
    out.index.name = "track_id"
    out = out.dropna(subset=["genre"])
    if limit:
        # keep a roughly balanced quick-test sample
        per_genre = max(1, limit // out["genre"].nunique())
        per_genre = min(per_genre, int(out["genre"].value_counts().min()))
        out = out.groupby("genre", group_keys=False).sample(n=per_genre, random_state=507)
    return out


def audio_path(audio_dir: Path, track_id: int) -> Path:
    tid = f"{track_id:06d}"
    return audio_dir / tid[:3] / f"{tid}.mp3"


# 2. Embeddings
def load_windows(path: Path) -> list[np.ndarray]:
    """
    Load a clip at 48 kHz and cut it into N_WIN windows of WIN_SEC seconds.
    """
    y, _ = librosa.load(path, sr=SR, mono=True)
    win = SR * WIN_SEC
    if len(y) < win:                       # pad very short clips
        y = np.pad(y, (0, win - len(y)))
    # evenly spaced window starts across the clip
    starts = np.linspace(0, max(len(y) - win, 0), N_WIN).astype(int)
    return [y[s : s + win] for s in starts]


def _as_tensor(out, kind):
    """Newer transformers versions return an output object instead of a plain tensor."""
    if torch.is_tensor(out):
        return out
    for attr in (f"{kind}_embeds", "pooler_output", "last_hidden_state"):
        val = getattr(out, attr, None)
        if val is not None:
            return val if val.dim() == 2 else val.mean(1)
    raise TypeError(f"Unexpected output type from CLAP: {type(out)}")


@torch.no_grad()
def embed_audio(df, audio_dir, model, processor, device, cache: Path):
    if cache.exists():
        z = np.load(cache, allow_pickle=True).item()
        print(f"Loaded cached embeddings: {len(z['ids'])} clips")
        return z["ids"], z["emb"]

    # Checkpoint: progress is saved every 200 clips, so a Colab disconnect or a
    # Slurm timeout doesn't lose everything. Re-run the same command to resume.
    partial = cache.with_name(cache.stem + "_partial.npy")
    ids, embs, failed = [], [], []
    if partial.exists():
        p = np.load(partial, allow_pickle=True).item()
        ids, embs = list(p["ids"]), list(p["emb"])
        print(f"Resuming from checkpoint: {len(ids)} clips already done")
    done = {int(i) for i in ids}
    for tid in tqdm(df.index, desc="Embedding clips"):
        if int(tid) in done:
            continue
        try:
            wins = load_windows(audio_path(audio_dir, tid))
            try:
                inputs = processor(audio=wins, sampling_rate=SR, return_tensors="pt")
            except TypeError:               # older transformers use `audios=`
                inputs = processor(audios=wins, sampling_rate=SR, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            e = _as_tensor(model.get_audio_features(**inputs), "audio")   # (N_WIN, 512)
            e = torch.nn.functional.normalize(e, dim=-1).mean(0)
            e = torch.nn.functional.normalize(e, dim=-1)
            ids.append(tid)
            embs.append(e.cpu().numpy())
            if len(ids) % 200 == 0:
                np.save(partial, {"ids": np.array(ids), "emb": np.vstack(embs)},
                        allow_pickle=True)
        except Exception as ex:             # a few FMA mp3s are corrupt
            failed.append((tid, f"{type(ex).__name__}: {str(ex)[:150]}"))
            if len(failed) <= 3:            # show the real reason right away
                print(f"\n  couldn't embed track {tid}: {type(ex).__name__}: {str(ex)[:300]}")
            if len(failed) == 20 and not ids:
                raise SystemExit("The first 20 clips all failed, so something is wrong with the setup, "
                                 "not the files. See the error messages above.")
    print(f"Embedded {len(ids)} clips, skipped {len(failed)} unreadable files")
    if failed:
        pd.DataFrame(failed, columns=["track_id", "error"]).to_csv(
            cache.with_name("failed_clips.csv"), index=False
        )
    emb = np.vstack(embs)
    np.save(cache, {"ids": np.array(ids), "emb": emb}, allow_pickle=True)
    partial.unlink(missing_ok=True)
    return np.array(ids), emb


@torch.no_grad()
def embed_text(texts, model, processor, device) -> np.ndarray:
    inputs = processor(text=texts, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    e = _as_tensor(model.get_text_features(**inputs), "text")
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


# 3. Evaluation
def genre_text_emb(genres, templates, model, processor, device) -> np.ndarray:
    """
    One text embedding per genre, averaged over all templates ("prompt ensembling").
    Returns an array of shape (n_genres, dim), each row normalized.
    """
    prompts = [t.format(g.lower()) for g in genres for t in templates]
    e = embed_text(prompts, model, processor, device)          # (n_genres * n_templates, dim)
    e = e.reshape(len(genres), len(templates), -1).mean(1)     # average over templates
    return e / np.linalg.norm(e, axis=1, keepdims=True)

def evaluate_genres(df, ids, emb, model, processor, device, out: Path):
    genres = sorted(df["genre"].unique())
    labels = df.loc[ids, "genre"].values
    split = df.loc[ids, "split"].values
    is_test = split == "test"

    # how sensitive is CLAP to prompt wording?
    # one row per template + the ensemble 
    rows = []
    for name, tmpl in [(t, [t]) for t in TEMPLATES] + [("ENSEMBLE (all templates)", TEMPLATES)]:
        tt = genre_text_emb(genres, tmpl, model, processor, device)
        pr = np.array(genres)[(emb @ tt.T).argmax(1)]
        rows.append({
            "prompt": name,
            "accuracy_all_clips": accuracy_score(labels, pr),
            "macro_f1_all_clips": f1_score(labels, pr, average="macro"),
            "accuracy_test_split": accuracy_score(labels[is_test], pr[is_test]) if is_test.any() else np.nan,
        })
    table = pd.DataFrame(rows)
    table.to_csv(out / "prompt_template_comparison.csv", index=False)
    print("\nZero-shot accuracy by prompt template:")
    print(table.round(3).to_string(index=False))

    # main results use the ensemble
    t = genre_text_emb(genres, TEMPLATES, model, processor, device)
    sims = emb @ t.T                                    # (n_clips, n_genres)

    # (a) zero-shot classification
    pred = np.array(genres)[sims.argmax(1)]
    acc = accuracy_score(labels, pred)
    f1 = f1_score(labels, pred, average="macro")
    print(f"\nZero-shot genre accuracy: {acc:.3f}   macro-F1: {f1:.3f}  "
          f"(chance = {1/len(genres):.3f})")

    cm = confusion_matrix(labels, pred, labels=genres, normalize="true")
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", xticklabels=genres, yticklabels=genres, cmap="Blues")
    plt.xlabel("Predicted (CLAP zero-shot)")
    plt.ylabel("True genre")
    plt.title("Zero-shot genre confusion matrix")
    plt.tight_layout()
    plt.savefig(out / "fig_confusion_matrix.png", dpi=200)
    plt.close()

    # (b) retrieval: precision@10 for each genre prompt
    p10 = {}
    for j, g in enumerate(genres):
        top = np.argsort(-sims[:, j])[:10]
        p10[g] = float((labels[top] == g).mean())
    print("\nPrecision@10 per genre prompt:")
    for g, v in p10.items():
        print(f"  {g:15s} {v:.2f}")
    print(f"  mean P@10: {np.mean(list(p10.values())):.3f}  (chance = {1/len(genres):.3f})")

    plt.figure(figsize=(7, 4))
    plt.bar(p10.keys(), p10.values())
    plt.axhline(1 / len(genres), color="gray", ls="--", label="chance")
    plt.ylabel("Precision@10")
    plt.title("Text-query retrieval: genre prompts")
    plt.xticks(rotation=30)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "fig_precision_at_10.png", dpi=200)
    plt.close()

    pd.DataFrame(
        {"genre": list(p10), "precision_at_10": list(p10.values())}
    ).to_csv(out / "genre_precision_at_10.csv", index=False)
    return acc, f1, p10


def run_free_queries(df, ids, emb, model, processor, device, out: Path):
    """
    Save top-10 for each query. 
    Then listen and judge using pre-declared rule.
    """
    t = embed_text(FREE_QUERIES, model, processor, device)
    sims = emb @ t.T
    rows = []
    for j, q in enumerate(FREE_QUERIES):
        for rank, i in enumerate(np.argsort(-sims[:, j])[:10], start=1):
            tid = int(ids[i])
            rows.append(
                {
                    "query": q,
                    "rank": rank,
                    "track_id": tid,
                    "title": df.loc[tid, "title"],
                    "true_genre": df.loc[tid, "genre"],
                    "similarity": round(float(sims[i, j]), 4),
                    "judged_relevant (fill in 0/1)": "",
                }
            )
    pd.DataFrame(rows).to_csv(out / "free_query_results.csv", index=False)
    print(f"\nSaved top-10 for {len(FREE_QUERIES)} free-form queries -> "
          f"{out/'free_query_results.csv'}. Then fill in the last column by listening)")


# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True, help="folder with tracks.csv")
    ap.add_argument("--audio", type=Path, required=True, help="folder fma_small")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--limit", type=int, default=None, help="use only ~N clips (quick test)")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    df = load_metadata(args.meta, args.limit)
    print(df["genre"].value_counts().to_string())

    model = ClapModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = ClapProcessor.from_pretrained(MODEL_NAME)

    cache = args.out / f"clap_embeddings{'_n'+str(args.limit) if args.limit else ''}.npy"
    ids, emb = embed_audio(df, args.audio, model, processor, device, cache)

    evaluate_genres(df, ids, emb, model, processor, device, args.out)
    run_free_queries(df, ids, emb, model, processor, device, args.out)


if __name__ == "__main__":
    main()
