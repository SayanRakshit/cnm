"""Text -> integer features.

Two featurizers share one interface (``encode(text) -> (word_ids[T,K] int32, char_ids[C] uint8)``):

* ``HashedFeaturizer``  – vocabulary-free (hashed unigrams/bigrams, optional sub-word n-grams,
  hash-embedding trick with ``n_hashes`` rows per feature).  Shared by all tasks (CNM).
* ``VocabFeaturizer``   – a per-task word vocabulary (K=1), i.e. the AnySimLite design where the
  embedding table is task-specific.

Both produce the same character-channel ids so the two models share the char CNN design.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch

from .config import FeatConfig
from .utils import stable_hash

TOKEN_RE = re.compile(r"\w+(?:'\w+)?|[^\w\s]", re.UNICODE)

CHAR_PAD, CHAR_UNK = 0, 96
CHAR_VOCAB = 97  # 0 pad, 1..95 printable ASCII 32..126, 96 unknown


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def truncate(seq, max_len: int, mode: str = "head_tail"):
    """Keep the first max_len items ('head') or the first half + last half ('head_tail': long
    reviews often carry their verdict at the end)."""
    if len(seq) <= max_len:
        return seq
    if mode == "head":
        return seq[:max_len]
    h = max_len // 2
    return seq[:h] + seq[-(max_len - h):]


def char_ids(text: str, max_chars: int, mode: str = "head_tail") -> np.ndarray:
    t = truncate(text.lower(), max_chars, mode) or " "
    out = np.empty(len(t), dtype=np.uint8)
    for i, ch in enumerate(t):
        o = ord(ch)
        out[i] = (o - 31) if 32 <= o < 127 else CHAR_UNK
    return out


@dataclass
class Encoded:
    word: np.ndarray  # [T, K] int32, 0 = pad
    char: np.ndarray  # [C] uint8, 0 = pad


class HashedFeaturizer:
    def __init__(self, cfg: FeatConfig):
        self.cfg = cfg
        self.n_feats = 1 + int(cfg.use_bigrams) + (cfg.max_subgrams if cfg.subword_ngram > 0 else 0)
        self.K = self.n_feats * cfg.n_hashes
        self.n_rows = cfg.n_buckets  # row 0 is padding

    @property
    def name(self) -> str:
        return "hashed"

    def _bucket(self, feat: str, h: int) -> int:
        return 1 + stable_hash(feat, salt=h) % (self.cfg.n_buckets - 1)

    def word_ids(self, tokens: Sequence[str]) -> np.ndarray:
        cfg = self.cfg
        tokens = truncate(list(tokens), cfg.max_tokens, cfg.truncation) or ["<empty>"]
        T = len(tokens)
        out = np.zeros((T, self.K), dtype=np.int32)
        prev = "<s>"
        for i, tok in enumerate(tokens):
            feats = [f"u:{tok}"]
            if cfg.use_bigrams:
                feats.append(f"b:{prev}_{tok}")
            if cfg.subword_ngram > 0:
                n = cfg.subword_ngram
                padded = f"<{tok}>"
                grams = [padded[j : j + n] for j in range(max(1, len(padded) - n + 1))]
                if len(grams) > cfg.max_subgrams:  # evenly spaced subset keeps head, middle and tail
                    idx = np.linspace(0, len(grams) - 1, cfg.max_subgrams).round().astype(int)
                    grams = [grams[j] for j in idx]
                feats.extend(f"s:{g}" for g in grams)
            col = 0
            for f in feats:
                for h in range(cfg.n_hashes):
                    out[i, col] = self._bucket(f, h)
                    col += 1
            prev = tok
        return out

    def encode(self, text: str) -> Encoded:
        return Encoded(self.word_ids(tokenize(text)), char_ids(text, self.cfg.max_chars, self.cfg.truncation))

    def encode_many(self, texts: Iterable[str]) -> list[Encoded]:
        return [self.encode(t) for t in texts]


class VocabFeaturizer:
    """AnySimLite-style per-task word vocabulary (unknown words -> id 1)."""

    def __init__(self, cfg: FeatConfig, min_freq: int = 2, max_size: int = 50_000):
        self.cfg = cfg
        self.min_freq = min_freq
        self.max_size = max_size
        self.vocab: dict[str, int] = {}
        self.K = 1
        self.n_rows = 2

    @property
    def name(self) -> str:
        return "vocab"

    def fit(self, texts: Iterable[str]) -> "VocabFeaturizer":
        cnt: Counter = Counter()
        for t in texts:
            cnt.update(tokenize(t))
        words = [w for w, c in cnt.most_common(self.max_size) if c >= self.min_freq]
        self.vocab = {w: i + 2 for i, w in enumerate(words)}  # 0 pad, 1 unk
        self.n_rows = len(self.vocab) + 2
        return self

    def word_ids(self, tokens: Sequence[str]) -> np.ndarray:
        tokens = truncate(list(tokens), self.cfg.max_tokens, self.cfg.truncation) or ["<empty>"]
        return np.array([[self.vocab.get(t, 1)] for t in tokens], dtype=np.int32)

    def encode(self, text: str) -> Encoded:
        return Encoded(self.word_ids(tokenize(text)), char_ids(text, self.cfg.max_chars, self.cfg.truncation))

    def encode_many(self, texts: Iterable[str]) -> list[Encoded]:
        return [self.encode(t) for t in texts]


def collate(items: Sequence[Encoded], device: torch.device | None = None) -> dict[str, torch.Tensor]:
    """Pad a list of Encoded into batch tensors."""
    B = len(items)
    T = max(e.word.shape[0] for e in items)
    K = items[0].word.shape[1]
    C = max(e.char.shape[0] for e in items)
    word = np.zeros((B, T, K), dtype=np.int64)
    wmask = np.zeros((B, T), dtype=bool)
    char = np.zeros((B, C), dtype=np.int64)
    cmask = np.zeros((B, C), dtype=bool)
    for i, e in enumerate(items):
        t, c = e.word.shape[0], e.char.shape[0]
        word[i, :t] = e.word
        wmask[i, :t] = True
        char[i, :c] = e.char
        cmask[i, :c] = True
    out = {
        "word": torch.from_numpy(word),
        "wmask": torch.from_numpy(wmask),
        "char": torch.from_numpy(char),
        "cmask": torch.from_numpy(cmask),
    }
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out
