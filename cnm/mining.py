"""Dataset transformation: teacher embeddings -> clusters -> "hard" batches / pairs.

AnySimLite embeds documents with a PLM, clusters them with DBSCAN and samples dissimilar
pairs 8:2 intra-/inter-cluster.  We keep the idea but make it scalable:

* teacher = sentence-transformers MiniLM if available (Colab), else TF-IDF + SVD (no download);
* clustering = MiniBatchKMeans (DBSCAN optional for small sets) ;
* ``HardBatchSampler`` builds task-homogeneous batches whose members mostly share a cluster,
  so in-batch contrastive negatives are "not too dissimilar";
* ``sample_pairs`` reproduces the 8:2 labelled-pair construction for the AnySimLite baseline.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN, MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .utils import log, stable_hash

_ST_MODEL = None


def _minilm_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def resolve_teacher(method: str) -> str:
    if method == "auto":
        return "minilm" if _minilm_available() else "tfidf_svd"
    return method


def teacher_embeddings(texts: list[str], method: str = "auto", cache_path: str | Path | None = None,
                       dim: int = 128, batch_size: int = 256) -> tuple[np.ndarray, str]:
    """Return (embeddings [N, D] float32 L2-normalised, method_used)."""
    method = resolve_teacher(method)
    if cache_path is not None:
        # cache key includes a content hash so a different subsample never reuses stale embeddings
        sample = "\x1f".join(texts[:: max(1, len(texts) // 2000)])
        key = f"{len(texts)}-{stable_hash(sample):08x}"
        cache_path = Path(str(cache_path) + f".{method}.{key}.npy")
        if cache_path.exists():
            emb = np.load(cache_path)
            if emb.shape[0] == len(texts):
                return emb.astype(np.float32), method
    if method == "minilm":
        global _ST_MODEL
        try:
            from sentence_transformers import SentenceTransformer

            if _ST_MODEL is None:
                _ST_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            emb = _ST_MODEL.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                   normalize_embeddings=True, show_progress_bar=len(texts) > 5000)
            emb = emb.astype(np.float32)
        except Exception as e:  # noqa: BLE001
            log.warning(f"MiniLM teacher unavailable ({e}); falling back to tfidf_svd")
            return teacher_embeddings(texts, "tfidf_svd", cache_path=None, dim=dim)
    elif method == "tfidf_svd":
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)
        X = vec.fit_transform(texts)
        k = int(min(dim, max(2, min(X.shape) - 1)))
        svd = TruncatedSVD(n_components=k, random_state=0)
        emb = normalize(svd.fit_transform(X)).astype(np.float32)
    else:
        raise ValueError(f"unknown teacher {method}")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, emb.astype(np.float16))
    return emb, method


def cluster_embeddings(emb: np.ndarray, method: str = "kmeans", n_clusters: int | None = None,
                       seed: int = 0) -> np.ndarray:
    n = emb.shape[0]
    if n_clusters is None:
        n_clusters = int(np.clip(np.sqrt(n), 4, 2000))
    n_clusters = min(n_clusters, max(2, n // 2))
    if method == "dbscan":
        if n > 30_000:
            log.warning("DBSCAN on >30k items is slow/memory hungry; using kmeans instead")
        else:
            from sklearn.neighbors import NearestNeighbors

            nn = NearestNeighbors(n_neighbors=5).fit(emb)
            d, _ = nn.kneighbors(emb)
            eps = float(np.percentile(d[:, -1], 60))
            lab = DBSCAN(eps=max(eps, 1e-3), min_samples=5, metric="euclidean").fit_predict(emb)
            noise = lab < 0
            if noise.any():  # assign noise points to their own singleton-ish cluster via kmeans on them
                lab = lab.copy()
                lab[noise] = lab.max() + 1 + np.arange(noise.sum()) % max(1, n_clusters)
            return lab.astype(np.int64)
    km = MiniBatchKMeans(n_clusters=n_clusters, batch_size=4096, n_init=3, random_state=seed)
    return km.fit_predict(emb).astype(np.int64)


class HardBatchSampler:
    """Task-homogeneous batches: hard_ratio of the items come from a few clusters (mixed labels
    where possible), the rest uniformly at random.  Post-fixes: no duplicates, a binary minority
    class gets >= B/4 members, and every label present gets >= 2 members so SupCon anchors have
    positives."""

    def __init__(self, labels: np.ndarray, clusters: np.ndarray, batch_size: int, hard_ratio: float,
                 seed: int = 0):
        self.labels = np.asarray(labels)
        self.clusters = np.asarray(clusters)
        self.B = int(batch_size)
        self.hard_ratio = hard_ratio
        self.rng = np.random.default_rng(seed)
        self.n = len(self.labels)
        by_cluster = defaultdict(list)
        for i, c in enumerate(self.clusters):
            by_cluster[int(c)].append(i)
        self.by_cluster = {c: np.array(v) for c, v in by_cluster.items()}
        self.cluster_ids = np.array(list(self.by_cluster.keys()))
        sizes = np.array([len(self.by_cluster[c]) for c in self.cluster_ids], dtype=np.float64)
        self.cluster_p = sizes / sizes.sum()
        self._label_cache: dict = {}

    def _label_index(self, labels: np.ndarray, key) -> dict[int, np.ndarray]:
        if key not in self._label_cache:
            d = defaultdict(list)
            for i, y in enumerate(labels):
                d[int(y)].append(i)
            self._label_cache[key] = {k: np.array(v) for k, v in d.items()}
        return self._label_cache[key]

    def next_batch(self, labels: np.ndarray | None = None, key="default") -> np.ndarray:
        labels = self.labels if labels is None else np.asarray(labels)
        B = min(self.B, self.n)
        n_hard = int(round(self.hard_ratio * B))
        chunk = max(2, B // 8)
        picked: list[int] = []
        seen: set[int] = set()
        tries = 0
        while len(picked) < n_hard and tries < 10 * B:
            tries += 1
            c = self.rng.choice(self.cluster_ids, p=self.cluster_p)
            members = self.by_cluster[int(c)]
            take = min(len(members), chunk, n_hard - len(picked))
            for i in self.rng.choice(members, size=take, replace=False).tolist():
                if i not in seen:
                    seen.add(i)
                    picked.append(i)
        while len(picked) < B:
            i = int(self.rng.integers(self.n))
            if i not in seen:
                seen.add(i)
                picked.append(i)
        idx = np.array(picked)
        by_label = self._label_index(labels, key)
        # binary tasks: make sure the minority class is well represented (>= B/4)
        if len(by_label) == 2:
            for y, members in by_label.items():
                cnt = int((labels[idx] == y).sum())
                need = min(B // 4 - cnt, len(members) - cnt)
                if need > 0:
                    cand = members[~np.isin(members, idx)]
                    other = np.where(labels[idx] != y)[0]
                    k = min(need, len(cand), len(other))
                    if k > 0:
                        idx[self.rng.choice(other, size=k, replace=False)] = self.rng.choice(cand, size=k, replace=False)
        # singletons get a partner (replacing an item of a label that has > 2 members)
        ys = labels[idx]
        uniq, counts = np.unique(ys, return_counts=True)
        for y, cnt in zip(uniq, counts):
            if cnt == 1 and len(by_label[int(y)]) > 1:
                cand = by_label[int(y)]
                cand = cand[~np.isin(cand, idx)]
                ys_now = labels[idx]
                u2, c2 = np.unique(ys_now, return_counts=True)
                rich = np.where(np.isin(ys_now, u2[c2 > 2]))[0]
                if len(cand) and len(rich):
                    idx[self.rng.choice(rich)] = self.rng.choice(cand)
        return idx


class PairSampler:
    """AnySimLite labelled-pair construction, with the label/cluster indexes built once.

    similar pairs   : two items of the same class, the class drawn uniformly (class-balanced, so an
                      imbalanced task such as Jigsaw does not reward collapsing the majority class);
    dissimilar pairs: with prob `hard_ratio` intra-cluster (same teacher cluster, different class —
                      "not too dissimilar"), otherwise inter-cluster (two classes drawn uniformly).
    """

    def __init__(self, labels: np.ndarray, clusters: np.ndarray):
        self.labels = np.asarray(labels)
        self.clusters = np.asarray(clusters)
        by_label = defaultdict(list)
        for i, y in enumerate(self.labels):
            by_label[int(y)].append(i)
        self.by_label = {k: np.array(v) for k, v in by_label.items()}
        self.pos_classes = [k for k, v in self.by_label.items() if len(v) > 1]
        self.classes = list(self.by_label)
        by_cluster = defaultdict(list)
        for i, c in enumerate(self.clusters):
            by_cluster[int(c)].append(i)
        self.mixed = [np.array(v) for v in by_cluster.values() if len(np.unique(self.labels[v])) > 1]
        # inter-cluster negatives: item -> its cluster, per class
        self.cluster_of = self.clusters

    def sample(self, n_pairs: int, rng: np.random.Generator, pos_frac: float = 0.5, hard_ratio: float = 0.8):
        labels = self.labels
        I, J, Y = [], [], []
        n_pos = int(round(pos_frac * n_pairs))
        for _ in range(n_pos):
            c = self.pos_classes[int(rng.integers(len(self.pos_classes)))] if self.pos_classes else self.classes[0]
            cand = self.by_label[c]
            i, j = rng.choice(cand, size=2, replace=len(cand) < 2)
            I.append(int(i)); J.append(int(j)); Y.append(1)
        for _ in range(n_pairs - n_pos):
            if self.mixed and rng.random() < hard_ratio:
                members = self.mixed[int(rng.integers(len(self.mixed)))]
                i = int(rng.choice(members))
                cand = members[labels[members] != labels[i]]
                j = int(rng.choice(cand))
            elif len(self.classes) > 1:
                ca, cb = rng.choice(self.classes, size=2, replace=False)
                i = int(rng.choice(self.by_label[int(ca)]))
                pool = self.by_label[int(cb)]
                other = pool[self.cluster_of[pool] != self.cluster_of[i]]  # inter-cluster when possible
                j = int(rng.choice(other if len(other) else pool))
            else:  # degenerate single-class data
                i, j = int(rng.integers(len(labels))), int(rng.integers(len(labels)))
            I.append(i); J.append(j); Y.append(0 if labels[i] != labels[j] else 1)
        return np.array(I), np.array(J), np.array(Y, dtype=np.float32)


def sample_pairs(labels: np.ndarray, clusters: np.ndarray, n_pairs: int, rng: np.random.Generator,
                 pos_frac: float = 0.5, hard_ratio: float = 0.8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convenience wrapper (builds the indexes each call; training uses a cached PairSampler)."""
    return PairSampler(labels, clusters).sample(n_pairs, rng, pos_frac, hard_ratio)
