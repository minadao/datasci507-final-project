"""
Genre recognition on FMA small: handcrafted features vs CLAP embeddings.

Compares, on FMA's official train/validation/test split:
  A. librosa features (features.csv, 518 dims) + logistic regression   [baseline]
  B. librosa features + random forest                                  [baseline]
  C. CLAP audio embeddings + logistic regression                       [idea 1]
  D. CLAP zero-shot (text prompts, no training)                        [idea 2]

Outputs (in --out):
  fig_model_comparison.png  two-panel figure: model comparison + confusion matrix
  fig_tsne.png              2-D embedding plot colored by genre
  model_comparison.csv      the numbers behind the figure

Needs clap_music_search.py in the same folder (it reuses its functions).
If you already ran that script with the same --out, the embeddings are cached
and this script reuses them (no re-embedding).

Usage:
  python genre_classifier.py --meta fma_metadata --audio fma_small --out results
  python genre_classifier.py ... --limit 200     # quick test; use the same --limit
                                                 # as before so the cache matches
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from transformers import ClapModel, ClapProcessor

from clap_music_search import (MODEL_NAME, TEMPLATES, embed_audio, genre_text_emb,
                               load_metadata)


def load_features(meta_dir: Path) -> pd.DataFrame:
    """
    features.csv has a 3-level column header 
    flatten it to plain columns.
    """
    f = pd.read_csv(meta_dir / "features.csv", index_col=0, header=[0, 1, 2])
    f.columns = ["_".join(map(str, c)) for c in f.columns]
    return f


def fit_logreg(Xtr, ytr, Xva, yva):
    """
    Pick regularization strength C on the validation split, 
    then refit on train.
    """
    best_c, best_acc = None, -1
    for c in [0.01, 0.1, 1, 10]:
        m = LogisticRegression(C=c, max_iter=3000).fit(Xtr, ytr)
        a = accuracy_score(yva, m.predict(Xva))
        if a > best_acc:
            best_c, best_acc = c, a
    print(f"  best C = {best_c} (validation accuracy {best_acc:.3f})")
    return LogisticRegression(C=best_c, max_iter=3000).fit(Xtr, ytr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_metadata(args.meta, args.limit)

    # CLAP embeddings (cached by clap_music_search.py) 
    model = ClapModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = ClapProcessor.from_pretrained(MODEL_NAME)
    cache = args.out / f"clap_embeddings{'_n'+str(args.limit) if args.limit else ''}.npy"
    ids, emb = embed_audio(df, args.audio, model, processor, device, cache)
    ids = np.array(ids)

    # librosa features, aligned to the same clips 
    feats = load_features(args.meta)
    common = [i for i in ids if i in feats.index]
    keep = np.isin(ids, common)
    ids, emb = ids[keep], emb[keep]
    X_feat = feats.loc[ids].values
    meta = df.loc[ids]
    y = meta["genre"].values
    split = meta["split"].values
    genres = sorted(set(y))
    print(f"\n{len(ids)} clips | train {np.sum(split=='training')}, "
          f"val {np.sum(split=='validation')}, test {np.sum(split=='test')}")

    tr, va, te = split == "training", split == "validation", split == "test"
    results, preds = {}, {}

    # A. librosa features + logistic regression 
    print("A. librosa features + logistic regression")
    sc = StandardScaler().fit(X_feat[tr])
    Xs = sc.transform(X_feat)
    m = fit_logreg(Xs[tr], y[tr], Xs[va], y[va])
    preds["Librosa feats\n+ LogReg"] = m.predict(Xs[te])

    # B. librosa features + random forest 
    print("B. librosa features + random forest")
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0).fit(X_feat[tr], y[tr])
    preds["Librosa feats\n+ RF"] = rf.predict(X_feat[te])

    # CLAP embeddings + logistic regression 
    print("C. CLAP embeddings + logistic regression")
    sc2 = StandardScaler().fit(emb[tr])
    Es = sc2.transform(emb)
    m2 = fit_logreg(Es[tr], y[tr], Es[va], y[va])
    preds["CLAP emb.\n+ LogReg"] = m2.predict(Es[te])

    #  D. CLAP zero-shot (no training) 
    print("D. CLAP zero-shot")
    t = genre_text_emb(genres, TEMPLATES, model, processor, device)   # average over all templates
    preds["CLAP\nzero-shot"] = np.array(genres)[(emb[te] @ t.T).argmax(1)]

    # metrics 
    rows = []
    for name, p in preds.items():
        acc = accuracy_score(y[te], p)
        f1 = f1_score(y[te], p, average="macro")
        rows.append({"model": name.replace("\n", " "), "accuracy": acc, "macro_f1": f1})
        print(f"  {name.replace(chr(10), ' '):32s} acc {acc:.3f}  macro-F1 {f1:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "model_comparison.csv", index=False)
    chance = 1 / len(genres)

    # Figure: comparison + confusion matrix 
    best_name = res.loc[res["accuracy"].idxmax(), "model"]
    best_key = [k for k in preds if k.replace("\n", " ") == best_name][0]
    cm = confusion_matrix(y[te], preds[best_key], labels=genres, normalize="true")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.1]})
    x = np.arange(len(preds))
    ax[0].bar(x - 0.2, res["accuracy"], 0.4, label="Accuracy")
    ax[0].bar(x + 0.2, res["macro_f1"], 0.4, label="Macro-F1")
    ax[0].axhline(chance, color="gray", ls="--", label=f"Chance ({chance:.2f})")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(list(preds.keys()), fontsize=9)
    ax[0].set_ylabel("Score (FMA small, test split)")
    ax[0].set_title("(a) Genre recognition: four approaches")
    ax[0].legend()
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", cbar=False,
                xticklabels=genres, yticklabels=genres, ax=ax[1])
    ax[1].set_xlabel("Predicted")
    ax[1].set_ylabel("True genre")
    ax[1].set_title(f"(b) Confusion matrix: {best_name}")
    plt.setp(ax[1].get_xticklabels(), rotation=40, ha="right")
    plt.tight_layout()
    plt.savefig(args.out / "fig_model_comparison.png", dpi=200)
    plt.close()

    # t-SNE of CLAP embeddings (test split)
    n = te.sum()
    if n > 10:
        z = TSNE(n_components=2, perplexity=min(30, n - 1), random_state=0).fit_transform(emb[te])
        plt.figure(figsize=(7, 6))
        sns.scatterplot(x=z[:, 0], y=z[:, 1], hue=y[te], s=18, palette="tab10")
        plt.title("t-SNE of CLAP audio embeddings (test clips)")
        plt.xticks([]); plt.yticks([])
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        plt.tight_layout()
        plt.savefig(args.out / "fig_tsne.png", dpi=200)
        plt.close()

    print(f"\nSaved figures + table to {args.out}/")


if __name__ == "__main__":
    main()
