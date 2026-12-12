"""
Fast first look at the data + baseline. Needs ONLY fma_metadata.zip (342 MiB), no audio, no GPU.

  curl -O https://os.unil.cloud.switch.ch/fma/fma_metadata.zip
  unzip -q fma_metadata.zip
  pip install pandas numpy scikit-learn matplotlib seaborn
  python baseline_only.py --meta fma_metadata

Makes:
  fig_baseline_overview.png   (a) genre counts in fma_small, (b) confusion matrix of a
                      librosa-features baseline on FMA's official test split
  baseline_results.txt  the numbers to paste into your write-up
"""
import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--meta", type=Path, default=Path("fma_metadata"),
                help="folder containing tracks.csv and features.csv (default: ./fma_metadata)")
ap.add_argument("--out", type=Path, default=Path("."))
args = ap.parse_args()
if not (args.meta / "tracks.csv").exists():
    raise SystemExit(
        f"Oops, I can't find {args.meta / 'tracks.csv'}.\n"
        "Try putting this script in the same folder as the unzipped 'fma_metadata' folder, "
        "or run:  python baseline_only.py --meta <path to fma_metadata>"
    )
T0 = time.time()

print("Opening tracks.csv...")
# tracks.csv has a 2-level column header (features.csv has 3)
tracks = pd.read_csv(args.meta / "tracks.csv", index_col=0, header=[0, 1]).sort_index(axis=1)
small = tracks[tracks["set", "subset"] == "small"]
meta = pd.DataFrame({"genre": small["track", "genre_top"], "split": small["set", "split"]}).dropna()

print("Opening features.csv (it's big, about 0.6 GB, so this is the slow bit - hang tight!)...")
feats = pd.read_csv(args.meta / "features.csv", index_col=0, header=[0, 1, 2])
meta = meta[meta.index.isin(feats.index)]
X = feats.loc[meta.index].values.astype("float32")
del feats, tracks, small                      # free memory
y = meta["genre"].values
split = meta["split"].values
tr, va, te = split == "training", split == "validation", split == "test"
genres = sorted(set(y))
print(f"Found {len(meta)} clips across {len(genres)} genres: {tr.sum()} to train on, {va.sum()} to tune with, {te.sum()} to test on")

sc = StandardScaler().fit(X[tr])
Xs = sc.transform(X)
best_c, best_acc = 0.1, -1
for c in [0.01, 0.1, 1]:                      # pick C on the validation split
    a = accuracy_score(y[va], LogisticRegression(C=c, max_iter=3000).fit(Xs[tr], y[tr]).predict(Xs[va]))
    if a > best_acc:
        best_c, best_acc = c, a
pred = LogisticRegression(C=best_c, max_iter=3000).fit(Xs[tr], y[tr]).predict(Xs[te])
acc, f1 = accuracy_score(y[te], pred), f1_score(y[te], pred, average="macro")
chance = 1 / len(genres)
text = (f"Librosa features (518) + logistic regression (C={best_c}), FMA small, official split\n"
        f"Test accuracy: {acc:.3f} | macro-F1: {f1:.3f} | chance: {chance:.3f}\n"
        f"Train/val/test sizes: {tr.sum()}/{va.sum()}/{te.sum()}\n")
print(f"\nBaseline result: {acc:.1%} accuracy, macro-F1 {f1:.3f} (random guessing would get {chance:.1%})")
print(f"(C = {best_c} worked best on the validation set)")
(args.out / "baseline_results.txt").write_text(text)

cm = confusion_matrix(y[te], pred, labels=genres, normalize="true")
counts = meta["genre"].value_counts().reindex(genres)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].bar(genres, counts.values)
ax[0].set_title("(a) FMA small: clips per genre")
ax[0].set_ylabel("Number of clips")
plt.setp(ax[0].get_xticklabels(), rotation=40, ha="right")
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", cbar=False,
            xticklabels=genres, yticklabels=genres, ax=ax[1])
ax[1].set_title(f"(b) Baseline confusion matrix (acc {acc:.2f})")
ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("True genre")
plt.setp(ax[1].get_xticklabels(), rotation=40, ha="right")
plt.tight_layout()
plt.savefig(args.out / "fig_baseline_overview.png", dpi=200)
print(f"Saved your figure as fig_baseline_overview.png and the numbers as baseline_results.txt. Took {time.time()-T0:.0f} s ^^")
