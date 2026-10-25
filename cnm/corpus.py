"""General-English distillation corpus: words + short phrases + sentences.

Why: a hashed encoder only learns embedding rows for features that occur in its training texts.  A
word that never appears in any training task ("nasdaq", "yankees") therefore has a meaningless
embedding at test time, which is fatal for adding a *new topic* task from 20 shots (regime 2, v1-v5:
AG News 33-43 % vs 62 % for TF-IDF and 81 % for potion).  Model2Vec/potion sidestep this by distilling
the teacher over a whole vocabulary; CNM does the same for its shared encoder — and adds phrases and
sentences so that composition is distilled as well, not only word identity.

Sources, tried in order (everything is cached under ``<cache_dir>/_general/``):

    words      wordfreq top-N English words -> MiniLM tokenizer whole-word vocabulary -> training texts
    sentences  Hugging Face wikitext-103 (streamed, cleaned) -> Brown corpus (nltk_data on GitHub) -> training texts
    phrases    random 2-5-word spans of the sentences

No labels are involved anywhere, and no text of an evaluation task is used (the training-text fallback
only sees the tasks the encoder is being trained on).
"""
from __future__ import annotations

import io
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import GeneralConfig
from .features import tokenize
from .utils import download, ensure_dir, log

WORD_RE = re.compile(r"^[a-z]+(?:'[a-z]+)?$")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
BROWN_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip"


# ----------------------------------------------------------------------------------------------
# words
# ----------------------------------------------------------------------------------------------


def _words_wordfreq(n: int) -> list[str]:
    from wordfreq import top_n_list  # pip install wordfreq

    ws = top_n_list("en", int(n * 1.3) + 100, ascii_only=True)
    return [w for w in ws if WORD_RE.match(w)][:n]


def _words_tokenizer(n: int) -> list[str]:
    from transformers import AutoTokenizer  # comes with sentence-transformers

    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    ws = sorted(w for w in tok.get_vocab() if WORD_RE.match(w) and len(w) > 1)
    return ws[:n]


def words_from_texts(texts: list[str], n: int) -> list[str]:
    cnt: Counter = Counter()
    for t in texts:
        cnt.update(w for w in tokenize(t) if WORD_RE.match(w))
    return [w for w, _ in cnt.most_common(n)]


# ----------------------------------------------------------------------------------------------
# sentences
# ----------------------------------------------------------------------------------------------


def _clean_wikitext(line: str) -> str:
    line = line.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    line = re.sub(r"\s*'\s*(s|t|re|ve|ll|d|m)\b", r"'\1", line)   # band ' s -> band's
    line = re.sub(r"\s+([.,;:!?%')\]])", r"\1", line)
    line = re.sub(r"([(\[$])\s+", r"\1", line)
    line = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', line)
    return re.sub(r"\s{2,}", " ", line).strip()


def _keep(s: str, min_words: int, max_words: int) -> bool:
    w = s.split()
    return min_words <= len(w) <= max_words and sum(c.isalpha() for c in s) >= 0.6 * len(s.replace(" ", ""))


def _sentences_wikitext(n: int, min_words: int, max_words: int, config: str = "wikitext-103-raw-v1") -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", config, split="train", streaming=True)
    out: list[str] = []
    for row in ds:
        line = row["text"].strip()
        if not line or line.startswith("=") or "<unk>" in line:
            continue
        for s in SENT_SPLIT.split(_clean_wikitext(line)):
            s = s.strip()
            if _keep(s, min_words, max_words):
                out.append(s)
                if len(out) >= n:
                    return out
    return out


def _sentences_brown(n: int, min_words: int, max_words: int, cache_dir: Path) -> list[str]:
    """Brown corpus (1.1M words, 15 genres incl. news/editorial/fiction) from the nltk_data GitHub mirror."""
    z = download(BROWN_URL, cache_dir / "brown.zip", retries=2, timeout=300)
    out: list[str] = []
    with zipfile.ZipFile(z) as zf:
        names = sorted(nm for nm in zf.namelist() if re.search(r"/c[a-r]\d\d$", nm))
        for nm in names:
            for line in io.TextIOWrapper(zf.open(nm), encoding="latin-1"):
                toks = [t.rsplit("/", 1)[0] for t in line.split()]
                if not toks:
                    continue
                s = _clean_wikitext(" ".join(toks)).replace("``", '"').replace("''", '"')
                if _keep(s, min_words, max_words):
                    out.append(s)
    rng = np.random.default_rng(0)
    rng.shuffle(out)
    return out[:n]


def sentences_from_texts(texts: list[str], n: int, min_words: int, max_words: int, seed: int = 0) -> list[str]:
    out = []
    for t in texts:
        for s in SENT_SPLIT.split(t.strip()):
            if _keep(s.strip(), min_words, max_words):
                out.append(s.strip())
    rng = np.random.default_rng(seed)
    rng.shuffle(out)
    return out[:n]


def phrases_from_sentences(sentences: list[str], n: int, seed: int = 0, min_len: int = 2, max_len: int = 5) -> list[str]:
    if not sentences or n <= 0:
        return []
    rng = np.random.default_rng(seed)
    out: list[str] = []
    tries = 0
    while len(out) < n and tries < 20 * n:  # bounded: all sentences could be shorter than min_len
        tries += 1
        s = sentences[int(rng.integers(len(sentences)))].split()
        L = int(rng.integers(min_len, max_len + 1))
        if len(s) < L:
            continue
        i = int(rng.integers(0, len(s) - L + 1))
        ph = " ".join(s[i : i + L]).strip(" ,.;:!?\"'()")
        if ph:
            out.append(ph)
    return out


# ----------------------------------------------------------------------------------------------
# assembly + cache
# ----------------------------------------------------------------------------------------------


@dataclass
class GeneralCorpus:
    texts: list[str]
    groups: dict[str, np.ndarray]  # group name -> indices into texts (words / phrases / sentences)
    sources: dict[str, str]

    def __len__(self) -> int:
        return len(self.texts)


def general_corpus(cache_dir: str | Path | None, cfg: GeneralConfig, fallback_texts: list[str] | None = None,
                   allow_network: bool = True, seed: int = 0) -> GeneralCorpus:
    """Build (or load from cache) the general-English corpus described in the module docstring."""
    d = ensure_dir(Path(cache_dir) / "_general") if cache_dir else None
    tag = f"w{cfg.n_words}-s{cfg.n_sentences}-p{cfg.n_phrases}-l{cfg.max_words}" + ("" if allow_network else "-local")
    cache = d / f"corpus-{tag}.txt" if d else None
    meta = d / f"corpus-{tag}.meta" if d else None
    if cache is not None and cache.exists() and meta is not None and meta.exists():
        texts = cache.read_text(encoding="utf-8").split("\n")
        lines = meta.read_text(encoding="utf-8").split("\n")
        counts = dict(kv.split("=") for kv in lines[0].split(",") if kv)
        sources = dict(kv.split("=", 1) for kv in lines[1].split(",") if kv) if len(lines) > 1 else {}
        if "training-texts" not in sources.values():  # a corpus built from task texts depends on the task subset
            log.info(f"[general] distillation corpus from cache: {counts} sources={sources}")
            return _assemble(texts, {k: int(v) for k, v in counts.items()}, sources)
    fallback_texts = fallback_texts or []
    sources: dict[str, str] = {}
    # --- words ---------------------------------------------------------------------------------
    words: list[str] = []
    if allow_network and cfg.n_words > 0:
        for name, fn in (("wordfreq", lambda: _words_wordfreq(cfg.n_words)), ("minilm-vocab", lambda: _words_tokenizer(cfg.n_words))):
            try:
                words = fn()
                if len(words) >= min(1000, cfg.n_words):
                    sources["words"] = name
                    break
            except Exception as e:  # noqa: BLE001
                log.warning(f"[general] word source {name} unavailable: {e}")
    if not words and cfg.n_words > 0:
        words = words_from_texts(fallback_texts, cfg.n_words)
        sources["words"] = "training-texts"
    # --- sentences -----------------------------------------------------------------------------
    sents: list[str] = []
    if allow_network and cfg.n_sentences > 0:
        for name, fn in (("wikitext-103", lambda: _sentences_wikitext(cfg.n_sentences, cfg.min_words, cfg.max_words)),
                         ("brown", lambda: _sentences_brown(cfg.n_sentences, cfg.min_words, cfg.max_words, d or Path("."))),):
            try:
                sents = fn()
                if len(sents) >= min(1000, cfg.n_sentences // 2):
                    sources["sentences"] = name
                    break
                log.warning(f"[general] sentence source {name} returned only {len(sents)} sentences")
            except Exception as e:  # noqa: BLE001
                log.warning(f"[general] sentence source {name} unavailable: {e}")
    if not sents and cfg.n_sentences > 0:
        sents = sentences_from_texts(fallback_texts, cfg.n_sentences, cfg.min_words, cfg.max_words, seed)
        sources["sentences"] = "training-texts"
    phrases = phrases_from_sentences(sents, cfg.n_phrases, seed)
    sources["phrases"] = "spans-of-sentences"
    # de-duplicate within groups, keep order
    words = list(dict.fromkeys(w for w in words if w))
    sents = list(dict.fromkeys(s for s in sents if s))
    phrases = list(dict.fromkeys(p for p in phrases if p))
    texts = words + phrases + sents
    counts = {"words": len(words), "phrases": len(phrases), "sentences": len(sents)}
    if cache is not None and "training-texts" not in sources.values():
        cache.write_text("\n".join(texts), encoding="utf-8")
        meta.write_text(",".join(f"{k}={v}" for k, v in counts.items()) + "\n" + ",".join(f"{k}={v}" for k, v in sources.items()),
                        encoding="utf-8")
    log.info(f"[general] distillation corpus: {counts} sources={sources}")
    return _assemble(texts, counts, sources)


def _assemble(texts: list[str], counts: dict[str, int], sources: dict[str, str]) -> GeneralCorpus:
    groups, start = {}, 0
    for g in ("words", "phrases", "sentences"):
        n = counts.get(g, 0)
        groups[g] = np.arange(start, start + n)
        start += n
    groups = {g: idx for g, idx in groups.items() if len(idx)}
    return GeneralCorpus(texts[:start], groups, sources)
