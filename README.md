# Categorizing musical motifs

A small, deliberately simple cognitive model of how a listener groups the
recurring ideas in a piece of music, together with the data needed to reproduce
the results reported in my BSc thesis in Artificial Intelligence (Radboud
University).

The model segments a score beat by beat, measures how dissimilar any two
segments are on four features, and groups them with an online clustering
algorithm. It is written to be *explanatory* rather than predictive: the aim is
for its internal steps to correspond to something a listener plausibly does, not
for its output to score as well as possible.

## What the model does

Each one-beat segment is described by four vectors:

| Feature | Symbol | What it is |
| --- | --- | --- |
| Pitch | `p` | the sounding pitch classes |
| Rhythm | `r` | note durations, in quarter-lengths |
| Contour | `k` | signed semitone intervals between consecutive notes |
| Tonal weight | `phi * p_kappa` | how much of the piece each pitch class occupies, times its Krumhansl–Kessler key-profile score |

Two segments are compared by summing the Euclidean distances of the first,
second and fourth of these, then scaling that sum by the distance between their
contours (segments with identical contours skip the scaling). Larger means
further apart.

Segments are then grouped by a leader algorithm: walking through the piece in
order, each segment joins the first category whose founding member lies within a
threshold, or founds a new category. There is no lookahead and no revision,
which is the constraint a listener actually works under.

The threshold is not fixed in advance. It is read off the distribution of
distances within a random sample of the piece — the `fraction` parameter sets
how large that sample is, standing in for how much listening experience is
brought to bear, and `percentile` sets how strict the resulting criterion is.

## Files

| File | Purpose |
| --- | --- |
| `algorithm.py` | The model: segmentation, features, dissimilarity, clustering |
| `compare.py` | Compares the model's output against a hand categorization and plots the contingency table |
| `bach.mxl` | The score: J. S. Bach, Partita in A minor for solo flute, BWV 1013, first movement |
| `hand_labels.txt` | My own categorization: 183 lines, one integer per line, in beat order, 37 categories labelled 0–36 |

## Requirements

Python 3.9 or later.

```bash
pip install music21                          # algorithm.py
pip install matplotlib numpy scikit-learn    # additionally for compare.py
```

## Running it

```bash
python algorithm.py
```

Prints the estimated threshold and the members of each category:

```
estimated threshold: 67.57
Category 0: segments [0, 5, 6, 9, 10, ...]
```

```bash
python compare.py
```

Prints the agreement scores and writes `contingency.png`:

```
threshold 67.573  model categories 16  hand categories 37
ARI 0.057   NMI 0.410
```

Both are deterministic: the only randomness is the sample the threshold is drawn
from, and it is seeded (`seed=42`).

## Reproducing the thesis results

The run above is the one reported in the thesis. On this movement the model
produces 16 categories against the 37 I identified by hand, with an Adjusted
Rand Index of 0.057 and a Normalized Mutual Information of 0.410 — pairwise
agreement close to chance, while the coarser partition still carries information
about the finer one.

Across 51 different samples the threshold ranges from 44.45 to 72.02 and the
category count from 14 to 22, so no single run should be read as *the* output of
the model. In every run one category absorbs between a fifth and half of the
piece, which is the main finding the thesis discusses.

## Known quirk

`algorithm.py` runs its demo at import time, so importing it (as `compare.py`
does) will print a clustering before anything else happens. Wrapping the last
eight lines in `if __name__ == "__main__":` fixes this; it is left as-is so the
file matches the listing in the thesis appendix.

## Data

`bach.mxl` is derived from [a MuseScore edition by user amfem](https://musescore.com/user/23784/scores/6255073),
exported to MusicXML with minor editorial adjustments for readability. The music
itself is by J. S. Bach and is in the public domain.

`hand_labels.txt` is my own categorization of the movement, made from the score.
It is one person's judgement rather than ground truth, and the thesis discusses
at some length what that does and does not license.

## License

MIT — see [LICENSE](LICENSE).
