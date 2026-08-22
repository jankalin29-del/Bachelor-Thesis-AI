from music21 import converter, pitch, interval
from itertools import groupby
from math import floor, sqrt
from music21.analysis import discrete

kk = discrete.KrumhanslKessler()
major = kk.getWeights('major')
minor = kk.getWeights('minor')


class Segment:
    def __init__(self, pitch_names, rhythm, contour, phi, p_kappa):
        self.pitch_names = pitch_names
        self.p = [pitch.Pitch(n).pitchClass for n in pitch_names]
        self.r = rhythm
        self.k = contour
        self.phi = phi
        self.p_kappa = p_kappa


class SegmentBuilder:
    def __init__(self, path):
        self.score = converter.parse(path)
        self.notes = list(self.score.flatten().notes)
        self._freq = self._compute_freq()
        self._kk = self._compute_kk()

    def _compute_freq(self):
        durations = {pc: 0.0 for pc in range(12)}
        for n in self.notes:
            d = n.duration.quarterLength
            for p in (n.pitches if n.isChord else [n.pitch]):
                durations[p.pitchClass] += d
        total = sum(durations.values()) or 1
        return {pc: durations[pc] / total for pc in range(12)}

    def _compute_kk(self):
        key = self.score.analyze('key')
        profile = major if key.mode == 'major' else minor
        tonic = key.tonic.pitchClass
        return {pc: profile[(pc - tonic) % 12] for pc in range(12)}

    def build(self):
        segments = []
        for _, group in groupby(self.notes, key=lambda n: floor(n.offset)):
            group_notes = list(group)
            ps = [(n.pitch if n.isNote else n.pitches[0]) for n in group_notes]
            pitch_names = [p.nameWithOctave for p in ps]
            rhythm = [n.duration.quarterLength for n in group_notes]
            contour = [interval.Interval(ps[i], ps[i + 1]).semitones
                       for i in range(len(ps) - 1)]
            phi = [self._freq[p.pitchClass] for p in ps]
            p_kappa = [self._kk[p.pitchClass] for p in ps]
            segments.append(Segment(pitch_names, rhythm, contour, phi, p_kappa))
        return segments


class Dissimilarity:
    """Dissimilarity between two segments: larger means further apart."""

    @staticmethod
    def euclidean(v1, v2):
        n = max(len(v1), len(v2))
        a = list(v1) + [0] * (n - len(v1))
        b = list(v2) + [0] * (n - len(v2))
        return sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    @staticmethod
    def _expand_rhythms(r1, r2):
        values = [d for d in list(r1) + list(r2) if d > 0]
        if not values:
            return list(r1), list(r2)
        grid = min(values)

        def expand(r):
            out = []
            for d in r:
                slots = max(1, round(d / grid))
                out.append(d)
                out.extend([0] * (slots - 1))
            return out
        return expand(r1), expand(r2)

    def w(self, m1, m2):
        """Distance value: the sum of the three feature distances."""
        weighted_1 = [phi * pk for phi, pk in zip(m1.phi, m1.p_kappa)]
        weighted_2 = [phi * pk for phi, pk in zip(m2.phi, m2.p_kappa)]
        r1, r2 = self._expand_rhythms(m1.r, m2.r)
        return (self.euclidean(weighted_1, weighted_2)
                + self.euclidean(m1.p, m2.p)
                + self.euclidean(r1, r2))

    def __call__(self, m1, m2):
        if m1.k == m2.k:
            return self.w(m1, m2)
        return self.euclidean(m1.k, m2.k) * self.w(m1, m2)


class Clusterer:
    def __init__(self, segments, dissimilarity=None, threshold=50):
        self.segments = segments
        self.d = dissimilarity or Dissimilarity()
        self.threshold = threshold

    def estimate_threshold(self, fraction=0.1, percentile=25, seed=None):
        import random

        rng = random.Random(seed)
        n = len(self.segments)
        k = max(2, min(n, round(n * fraction)))

        idx = rng.sample(range(n), k)
        sample = [self.segments[i] for i in idx]

        dists = sorted(self.d(sample[i], sample[j])
                       for i in range(k) for j in range(i + 1, k))

        pos = (percentile / 100) * (len(dists) - 1)
        lo, hi = int(pos), min(int(pos) + 1, len(dists) - 1)
        theta = dists[lo] + (dists[hi] - dists[lo]) * (pos - lo)

        self.threshold = theta
        return theta

    def cluster(self):
        categories = []

        for i, seg in enumerate(self.segments):
            placed = False
            for cat in categories:
                rep = self.segments[cat[0]]
                if self.d(seg, rep) <= self.threshold:
                    cat.append(i)
                    placed = True
                    break
            if not placed:
                categories.append([i])

        return categories


segs = SegmentBuilder("bach.mxl").build()
clusterer = Clusterer(segs)
theta = clusterer.estimate_threshold(fraction=0.1, percentile=25, seed=42)
print(f"estimated threshold: {theta:.2f}")

clusters = clusterer.cluster()
for i, cat in enumerate(clusters):
    print(f"Category {i}: segments {cat}")
