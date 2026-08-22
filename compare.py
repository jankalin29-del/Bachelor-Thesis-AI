"""Compare the model's clustering against the hand categorisation.

Reads `hand_labels.txt` (one integer per line, in beat order, 183 lines) and
writes the contingency figure plus the agreement scores reported in Chapter 4.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from algorithm import SegmentBuilder, Clusterer

SEED = 42
FRACTION = 0.1
PERCENTILE = 25


def model_labels(segments, seed=SEED):
    clusterer = Clusterer(segments)
    clusterer.estimate_threshold(fraction=FRACTION, percentile=PERCENTILE,
                                 seed=seed)
    labels = [0] * len(segments)
    for category, members in enumerate(clusterer.cluster()):
        for i in members:
            labels[i] = category
    return labels, clusterer.threshold


def contingency(model, hand):
    table = np.zeros((max(model) + 1, max(hand) + 1), dtype=int)
    for m, h in zip(model, hand):
        table[m, h] += 1
    return table


def main():
    with open("hand_labels.txt") as f:
        hand = [int(line) for line in f if line.strip()]

    segments = SegmentBuilder("bach.mxl").build()
    if len(hand) != len(segments):
        raise SystemExit(f"{len(hand)} hand labels but {len(segments)} segments")

    model, threshold = model_labels(segments)
    ari = adjusted_rand_score(hand, model)
    nmi = normalized_mutual_info_score(hand, model)
    print(f"threshold {threshold:.3f}  model categories {max(model) + 1}  "
          f"hand categories {max(hand) + 1}")
    print(f"ARI {ari:.3f}   NMI {nmi:.3f}")

    table = contingency(model, hand)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    im = ax.imshow(table, cmap="YlOrRd", aspect="auto")
    for (i, j), count in np.ndenumerate(table):
        if count:
            ax.text(j, i, count, ha="center", va="center", fontsize=11)
    ax.set_xlabel("Hand category", fontsize=16)
    ax.set_ylabel("Model category", fontsize=16)
    ax.set_xticks(range(table.shape[1]))
    ax.set_yticks(range(table.shape[0]))
    ax.tick_params(labelsize=12)
    cb = fig.colorbar(im, ax=ax); cb.set_label("segments", fontsize=14); cb.ax.tick_params(labelsize=11)
    fig.tight_layout()
    fig.savefig("contingency.png", dpi=200)
    print("wrote contingency.png")


if __name__ == "__main__":
    main()
