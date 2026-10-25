"""Dataset loaders with on-disk caching and fixed, seeded splits.

Every loader returns a ``Task``; ``load_task`` caches it as JSONL under ``cache_dir/<name>/``.
Sources are tried in order (GitHub mirrors first because they need no credentials and work
in restricted networks, then the original hosts, then Hugging Face ``datasets``).

Tasks (the 8 public datasets of AnySimLite Table 2 + SLURP for real speech):
  snips, atis, sms_spam, ag_news, imdb, sentiment140, jigsaw, qqp, slurp, titlesim (synthetic
  stand-in for the private TitleSimCurated toy problem)
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .utils import download, ensure_dir, load_json, log, save_json

# --------------------------------------------------------------------------------------
# Task container
# --------------------------------------------------------------------------------------


@dataclass
class Task:
    name: str
    kind: str  # classify | multilabel | pair
    label_names: list[str]
    splits: dict[str, dict]  # split -> {"text": [...], "label": np.ndarray, ...extras}
    metric: str = "acc"  # acc | f1 | auc | pair

    @property
    def n_classes(self) -> int:
        return len(self.label_names)

    def split(self, name: str) -> dict:
        return self.splits[name]

    def texts(self, split: str) -> list[str]:
        return self.splits[split]["text"]

    def labels(self, split: str) -> np.ndarray:
        return self.splits[split]["label"]

    def summary(self) -> str:
        sizes = ", ".join(f"{k}={len(v['label'])}" for k, v in self.splits.items())
        return f"{self.name} [{self.kind}, {self.n_classes} labels, metric={self.metric}] {sizes}"


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def stratified_indices(labels: np.ndarray, frac: float, seed: int, min_n: int = 200, max_n: int = 5000):
    """Return (held_out_idx, rest_idx) with a stratified held-out fraction."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    n = len(labels)
    n_hold = int(np.clip(round(frac * n), min(min_n, n // 2), max_n))
    held = []
    classes, counts = np.unique(labels, return_counts=True)
    for c, cnt in zip(classes, counts):
        idx = np.where(labels == c)[0]
        k = max(1, int(round(n_hold * cnt / n))) if cnt > 1 else 0
        held.extend(rng.choice(idx, size=min(k, len(idx)), replace=False).tolist())
    held = np.array(sorted(set(held)), dtype=np.int64)
    rest = np.setdiff1d(np.arange(n), held)
    return held, rest


def _take(d: dict, idx: np.ndarray) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            out[k] = v[idx]
        else:
            out[k] = [v[i] for i in idx]
    return out


def _carve_val(train: dict, seed: int, frac: float = 0.05, stratify: bool = True) -> tuple[dict, dict]:
    y = train["label"]
    if stratify and y.ndim == 1:
        val_idx, tr_idx = stratified_indices(y, frac, seed)
    else:
        rng = np.random.default_rng(seed)
        n = len(y)
        perm = rng.permutation(n)
        k = int(np.clip(round(frac * n), min(200, n // 2), 5000))
        val_idx, tr_idx = np.sort(perm[:k]), np.sort(perm[k:])
    return _take(train, tr_idx), _take(train, val_idx)


def _hf(repo: str, config: str | None = None, **kw):
    from datasets import load_dataset  # imported lazily: optional dependency

    return load_dataset(repo, config, **kw) if config else load_dataset(repo, **kw)


def _read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [ln.rstrip("\n") for ln in f]


# --------------------------------------------------------------------------------------
# SNIPS / ATIS  (MiuLab SlotGated-SLU mirror: seq.in + label per split)
# --------------------------------------------------------------------------------------

MIULAB = "https://raw.githubusercontent.com/MiuLab/SlotGated-SLU/master/data"
ATIS_COARSE = ["atis_flight", "atis_airfare", "atis_ground_service", "atis_airline", "atis_abbreviation",
               "atis_aircraft", "atis_flight_time", "atis_quantity"]


def _miulab_split(ds: str, split: str, raw: Path) -> tuple[list[str], list[str]]:
    d = ensure_dir(raw / ds / split)
    seq = download(f"{MIULAB}/{ds}/{split}/seq.in", d / "seq.in")
    lab = download(f"{MIULAB}/{ds}/{split}/label", d / "label")
    x, y = _read_lines(seq), _read_lines(lab)
    x = [t.strip() for t in x]
    y = [t.strip() for t in y]
    n = min(len(x), len(y))
    return x[:n], y[:n]


def load_snips(raw: Path, seed: int = 0) -> Task:
    splits = {}
    names = None
    for sp, our in [("train", "train"), ("valid", "val"), ("test", "test")]:
        x, y = _miulab_split("snips", sp, raw)
        if names is None:
            names = sorted(set(y))
        lut = {n: i for i, n in enumerate(names)}
        splits[our] = {"text": x, "label": np.array([lut[t] for t in y], dtype=np.int64)}
    return Task("snips", "classify", names, splits, "acc")


def load_atis(raw: Path, seed: int = 0, coarse: bool = True) -> Task:
    """ATIS intents. coarse=True keeps the 8 most frequent primary intents (AnySimLite's
    '8 (coarse)' setting; multi-intent labels such as flight#airfare map to their first part and
    utterances outside the 8 classes are dropped)."""
    data = {our: _miulab_split("atis", sp, raw) for sp, our in [("train", "train"), ("valid", "val"), ("test", "test")]}
    prim = {k: [t.split("#")[0] for t in y] for k, (_, y) in data.items()}
    names = list(ATIS_COARSE) if coarse else sorted(set(prim["train"]))
    lut = {n: i for i, n in enumerate(names)}
    splits = {}
    for k, (x, _) in data.items():
        idx = [i for i, p in enumerate(prim[k]) if p in lut]
        splits[k] = {"text": [x[i] for i in idx], "label": np.array([lut[prim[k][i]] for i in idx], dtype=np.int64)}
    return Task("atis", "classify", names, splits, "acc")


# --------------------------------------------------------------------------------------
# SMS Spam Collection (UCI)  -> GitHub mirror of the identical TSV, then UCI zip, then HF
# --------------------------------------------------------------------------------------


def load_sms_spam(raw: Path, seed: int = 0) -> Task:
    d = ensure_dir(raw / "sms_spam")
    rows: list[tuple[str, str]] = []
    try:
        p = download("https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv", d / "sms.tsv")
        for ln in _read_lines(p):
            if "\t" in ln:
                lab, txt = ln.split("\t", 1)
                rows.append((lab.strip(), txt))
    except Exception as e:  # noqa: BLE001
        log.warning(f"sms mirror failed: {e}")
    if not rows:
        try:
            p = download("https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip", d / "uci.zip")
            with zipfile.ZipFile(p) as z:
                name = [n for n in z.namelist() if n.endswith("SMSSpamCollection")][0]
                for ln in z.read(name).decode("utf-8").splitlines():
                    if "\t" in ln:
                        lab, txt = ln.split("\t", 1)
                        rows.append((lab.strip(), txt))
        except Exception as e:  # noqa: BLE001
            log.warning(f"UCI sms failed: {e}")
    if not rows:
        ds = _hf("ucirvine/sms_spam", split="train")
        rows = [("spam" if int(r["label"]) == 1 else "ham", r["sms"]) for r in ds]
    names = ["ham", "spam"]
    y = np.array([names.index(l) for l, _ in rows], dtype=np.int64)
    x = [t for _, t in rows]
    test_idx, rest = stratified_indices(y, 0.10, seed, min_n=100, max_n=100_000)
    rest_y = y[rest]
    val_rel, tr_rel = stratified_indices(rest_y, 0.10, seed + 1, min_n=100, max_n=100_000)
    val_idx, tr_idx = rest[val_rel], rest[tr_rel]
    mk = lambda idx: {"text": [x[i] for i in idx], "label": y[idx]}  # noqa: E731
    return Task("sms_spam", "classify", names, {"train": mk(tr_idx), "val": mk(val_idx), "test": mk(test_idx)}, "f1")


# --------------------------------------------------------------------------------------
# AG News  (HF fancyzhx/ag_news, else the CharCnn_Keras GitHub mirror CSV)
# --------------------------------------------------------------------------------------

AG_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


def load_ag_news(raw: Path, seed: int = 0) -> Task:
    d = ensure_dir(raw / "ag_news")
    train = test = None
    try:
        ds = _hf("fancyzhx/ag_news")
        train = {"text": list(ds["train"]["text"]), "label": np.array(ds["train"]["label"], dtype=np.int64)}
        test = {"text": list(ds["test"]["text"]), "label": np.array(ds["test"]["label"], dtype=np.int64)}
    except Exception as e:  # noqa: BLE001
        log.warning(f"HF ag_news failed ({e}); trying GitHub mirror")
    if train is None:
        base = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv"

        def read(p):
            df = pd.read_csv(p, header=None, names=["cls", "title", "desc"], quoting=csv.QUOTE_ALL)
            txt = (df["title"].fillna("") + " " + df["desc"].fillna("")).str.replace("\\", " ", regex=False)
            return {"text": txt.tolist(), "label": (df["cls"].astype(int) - 1).to_numpy(dtype=np.int64)}

        train = read(download(f"{base}/train.csv", d / "train.csv"))
        test = read(download(f"{base}/test.csv", d / "test.csv"))
    train, val = _carve_val(train, seed)
    return Task("ag_news", "classify", AG_NAMES, {"train": train, "val": val, "test": test}, "acc")


# --------------------------------------------------------------------------------------
# IMDB  (HF stanfordnlp/imdb, else the Stanford tarball)
# --------------------------------------------------------------------------------------


def load_imdb(raw: Path, seed: int = 0) -> Task:
    d = ensure_dir(raw / "imdb")
    train = test = None
    try:
        ds = _hf("stanfordnlp/imdb")
        train = {"text": list(ds["train"]["text"]), "label": np.array(ds["train"]["label"], dtype=np.int64)}
        test = {"text": list(ds["test"]["text"]), "label": np.array(ds["test"]["label"], dtype=np.int64)}
    except Exception as e:  # noqa: BLE001
        log.warning(f"HF imdb failed ({e}); trying Stanford tarball")
    if train is None:
        p = download("https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz", d / "aclImdb_v1.tar.gz")
        buckets = {"train": ([], []), "test": ([], [])}
        with tarfile.open(p, "r|gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                parts = m.name.split("/")
                if len(parts) == 4 and parts[1] in buckets and parts[2] in ("pos", "neg"):
                    f = tf.extractfile(m)
                    txt = f.read().decode("utf-8", errors="replace").replace("<br />", " ")
                    buckets[parts[1]][0].append(txt)
                    buckets[parts[1]][1].append(1 if parts[2] == "pos" else 0)
        train = {"text": buckets["train"][0], "label": np.array(buckets["train"][1], dtype=np.int64)}
        test = {"text": buckets["test"][0], "label": np.array(buckets["test"][1], dtype=np.int64)}
    train["text"] = [t.replace("<br />", " ") for t in train["text"]]
    test["text"] = [t.replace("<br />", " ") for t in test["text"]]
    train, val = _carve_val(train, seed)
    return Task("imdb", "classify", ["neg", "pos"], {"train": train, "val": val, "test": test}, "acc")


# --------------------------------------------------------------------------------------
# Sentiment-140  (Stanford zip, else HF)
# --------------------------------------------------------------------------------------


def load_sentiment140(raw: Path, seed: int = 0, n_test: int = 20_000, n_val: int = 5_000) -> Task:
    d = ensure_dir(raw / "sentiment140")
    texts = labels = None
    off_x = off_y = None
    try:
        p = download("https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip", d / "trainingandtestdata.zip")
        with zipfile.ZipFile(p) as z:
            tr_name = [n for n in z.namelist() if "training" in n][0]
            te_name = [n for n in z.namelist() if "testdata" in n][0]
            df = pd.read_csv(io.BytesIO(z.read(tr_name)), header=None, encoding="latin-1",
                             names=["pol", "id", "date", "flag", "user", "text"])
            dte = pd.read_csv(io.BytesIO(z.read(te_name)), header=None, encoding="latin-1",
                              names=["pol", "id", "date", "flag", "user", "text"])
        texts, labels = df["text"].astype(str).tolist(), (df["pol"].to_numpy() == 4).astype(np.int64)
        dte = dte[dte["pol"] != 2]
        off_x, off_y = dte["text"].astype(str).tolist(), (dte["pol"].to_numpy() == 4).astype(np.int64)
    except Exception as e:  # noqa: BLE001
        log.warning(f"Stanford sentiment140 zip failed ({e}); trying HF")
    if texts is None:
        try:  # parquet conversion branch (works without dataset scripts, datasets>=2.x)
            ds = _hf("stanfordnlp/sentiment140", revision="refs/convert/parquet")
        except Exception as e:  # noqa: BLE001
            log.warning(f"HF parquet branch failed ({e}); trying the dataset script")
            ds = _hf("stanfordnlp/sentiment140", trust_remote_code=True)
        tr = ds["train"]
        texts = list(tr["text"])
        labels = (np.array(tr["sentiment"]) == 4).astype(np.int64)
        te = ds["test"]
        sent = np.array(te["sentiment"])
        keep = sent != 2
        off_x = [t for t, k in zip(te["text"], keep) if k]
        off_y = (sent[keep] == 4).astype(np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(texts))
    te_idx, va_idx, tr_idx = perm[:n_test], perm[n_test:n_test + n_val], perm[n_test + n_val:]
    mk = lambda idx: {"text": [texts[i] for i in idx], "label": labels[idx]}  # noqa: E731
    splits = {"train": mk(tr_idx), "val": mk(va_idx), "test": mk(te_idx),
              "test_official": {"text": off_x, "label": off_y}}
    return Task("sentiment140", "classify", ["negative", "positive"], splits, "acc")


# --------------------------------------------------------------------------------------
# Jigsaw Toxic Comment (multilabel, 6 labels).  Kaggle CSV in raw/jigsaw_raw/ if you have it,
# else Hugging Face mirrors.
# --------------------------------------------------------------------------------------

JIGSAW_LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def _jigsaw_frame_to_split(df: pd.DataFrame) -> dict | None:
    """Kaggle/HF frames come in two shapes: one row per comment with text + 6 labels, or (HF mirrors
    that concatenate test.csv and test_labels.csv) text rows with NaN labels and label rows with
    NaN text sharing an `id`.  Both are handled; rows with label -1 (unscored) are dropped."""
    tcol = next((c for c in ["comment_text", "text", "comment"] if c in df.columns), None)
    if tcol is None or not all(c in df.columns for c in JIGSAW_LABELS):
        return None
    df = df.copy()
    has_text = df[tcol].notna() & (df[tcol].astype(str).str.strip() != "")
    has_lab = df[JIGSAW_LABELS].notna().all(axis=1)
    if "id" in df.columns and (has_text & ~has_lab).any() and (has_lab & ~has_text).any():
        texts = df.loc[has_text & ~has_lab, ["id", tcol]].drop_duplicates("id")
        labs = df.loc[has_lab & ~has_text, ["id"] + JIGSAW_LABELS].drop_duplicates("id")
        df = texts.merge(labs, on="id", how="inner")
        has_text = df[tcol].notna()
        has_lab = df[JIGSAW_LABELS].notna().all(axis=1)
    df = df.loc[has_text & has_lab]
    lab = df[JIGSAW_LABELS].to_numpy().astype(np.float64)
    keep = (lab >= 0).all(axis=1)
    if keep.sum() == 0:
        return None
    return {"text": df.loc[keep, tcol].astype(str).tolist(), "label": lab[keep].astype(np.int64)}


def _check_split(name: str, split: str, data: dict) -> None:
    """Guard against silently broken splits (e.g. every text == 'nan')."""
    texts = data.get("text") if "text" in data else data.get("text_a")
    if texts is None or len(texts) == 0:
        raise RuntimeError(f"{name}/{split}: empty split")
    sample = texts[:2000]
    bad = sum(1 for t in sample if not str(t).strip() or str(t).strip().lower() in ("nan", "none"))
    if bad > 0.5 * len(sample) or len(set(map(str, sample))) < 2:
        raise RuntimeError(f"{name}/{split}: texts look broken ({bad}/{len(sample)} empty or 'nan', "
                           f"{len(set(map(str, sample)))} distinct) — check the loader / source")


def load_jigsaw(raw: Path, seed: int = 0) -> Task:
    d = raw / "jigsaw_raw"
    train = test = None
    if (d / "train.csv").exists():
        train = _jigsaw_frame_to_split(pd.read_csv(d / "train.csv"))
        if (d / "test.csv").exists() and (d / "test_labels.csv").exists():
            te = pd.read_csv(d / "test.csv").merge(pd.read_csv(d / "test_labels.csv"), on="id")
            test = _jigsaw_frame_to_split(te)
    if train is None:
        for repo in ["thesofakillers/jigsaw-toxic-comment-classification-challenge",
                     "Arsive/toxicity_classification_jigsaw", "google/jigsaw_toxicity_pred"]:
            try:
                ds = _hf(repo)
                sp = {k: _jigsaw_frame_to_split(ds[k].to_pandas()) for k in ds.keys()}
                sp = {k: v for k, v in sp.items() if v is not None}
                if "train" in sp:
                    train = sp["train"]
                    test = sp.get("test")
                    log.info(f"jigsaw loaded from HF {repo}: {list(sp)}")
                    break
            except Exception as e:  # noqa: BLE001
                log.warning(f"HF {repo} failed: {e}")
    if train is None:
        raise RuntimeError("Jigsaw unavailable: put Kaggle train.csv (+test.csv/test_labels.csv) in "
                           f"{d} or make sure a Hugging Face mirror is reachable.")
    if test is None:  # carve a 10% test from train
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train["label"]))
        k = int(0.1 * len(perm))
        test, train = _take(train, np.sort(perm[:k])), _take(train, np.sort(perm[k:]))
    train, val = _carve_val(train, seed, stratify=False)
    return Task("jigsaw", "multilabel", JIGSAW_LABELS, {"train": train, "val": val, "test": test}, "auc")


# --------------------------------------------------------------------------------------
# Quora Question Pairs (GLUE/QQP; validation used as test because test labels are hidden)
# --------------------------------------------------------------------------------------


def load_qqp(raw: Path, seed: int = 0) -> Task:
    ds = _hf("nyu-mll/glue", "qqp")
    mk = lambda s: {"text_a": list(s["question1"]), "text_b": list(s["question2"]),  # noqa: E731
                    "label": np.array(s["label"], dtype=np.int64)}
    train, test = mk(ds["train"]), mk(ds["validation"])
    train, val = _carve_val(train, seed)
    return Task("qqp", "pair", ["not_duplicate", "duplicate"], {"train": train, "val": val, "test": test}, "pair")


# --------------------------------------------------------------------------------------
# SLURP (text + metadata from GitHub; audio via Zenodo handled in cnm/asr.py)
# --------------------------------------------------------------------------------------

SLURP_RAW = "https://raw.githubusercontent.com/pswietojanski/slurp/master/dataset/slurp"


def load_slurp(raw: Path, seed: int = 0) -> Task:
    d = ensure_dir(raw / "slurp")
    splits = {}
    intents: list[str] | None = None
    for sp, our in [("train", "train"), ("devel", "val"), ("test", "test")]:
        p = download(f"{SLURP_RAW}/{sp}.jsonl", d / f"{sp}.jsonl")
        recs = [json.loads(ln) for ln in _read_lines(p) if ln.strip()]
        if intents is None:
            intents = sorted({r["intent"] for r in recs})
        lut = {n: i for i, n in enumerate(intents)}
        recs = [r for r in recs if r["intent"] in lut]
        splits[our] = {
            "text": [r["sentence"] for r in recs],
            "label": np.array([lut[r["intent"]] for r in recs], dtype=np.int64),
            "scenario": [r["scenario"] for r in recs],
            "action": [r["action"] for r in recs],
            "slurp_id": [int(r["slurp_id"]) for r in recs],
            "recordings": [[rc["file"] for rc in r.get("recordings", [])] for r in recs],
        }
    return Task("slurp", "classify", list(intents), splits, "acc")


# --------------------------------------------------------------------------------------
# Synthetic "Event Title Similarity" (stand-in for the private TitleSimCurated; Eq. 1 labels)
# --------------------------------------------------------------------------------------

TITLE_TEMPLATES = {
    "birthday": ["{a}'s birthday party", "birthday party for {a}", "bday celebration {a}", "{a} birthday dinner"],
    "anniversary": ["anniversary dinner with {a}", "{a} anniversary celebration", "wedding anniversary {a}"],
    "wedding": ["{a}'s wedding", "wedding ceremony of {a}", "wedding reception {a}"],
    "accommodation": ["hotel check-in {a}", "airbnb stay with {a}", "check in at hotel with {a}"],
    "travel": ["flight to see {a}", "trip with {a}", "road trip {a}", "train journey with {a}"],
    "appointment": ["doctor appointment for {a}", "dentist appointment {a}", "{a} appointment"],
    "business": ["meeting with {a}", "sync with {a}", "1:1 with {a}", "call with {a}"],
    "restaurant": ["dinner with {a}", "lunch with {a}", "brunch {a}", "restaurant reservation {a}"],
    "social": ["coffee with {a}", "catch up with {a}", "hang out with {a}"],
    "activities": ["hiking with {a}", "movie night with {a}", "yoga class {a}"],
    "party": ["house party at {a}'s", "party with {a}", "{a}'s party"],
    "sports": ["football match with {a}", "tennis with {a}", "gym session with {a}"],
    "graduation": ["{a}'s graduation", "graduation ceremony {a}", "convocation of {a}"],
    "transportation": ["pick up {a} from airport", "drive {a} to station", "cab for {a}"],
}
NAMES = ["john", "sarah", "amit", "priya", "wei", "maria", "ahmed", "yuki", "olga", "liam", "noah", "emma",
         "sofia", "arjun", "fatima", "chen", "diego", "hana", "lucas", "zara"]


def load_titlesim(raw: Path, seed: int = 0, n_train: int = 8000, n_val: int = 1000, n_test: int = 2000) -> Task:
    rng = np.random.default_rng(seed)
    cats = list(TITLE_TEMPLATES)

    def title(cat, name):
        return rng.choice(TITLE_TEMPLATES[cat]).format(a=name)

    def gen(n, names):
        A, B, Y = [], [], []
        for k in range(n):
            c1, n1 = rng.choice(cats), rng.choice(names)
            r = rng.random()
            if r < 0.5:  # similar: same event category AND same named entity
                c2, n2, y = c1, n1, 1
            elif r < 0.7:  # same category, different person (hard)
                c2, n2, y = c1, rng.choice([x for x in names if x != n1]), 0
            elif r < 0.9:  # different category, same person (hard)
                c2, n2, y = rng.choice([x for x in cats if x != c1]), n1, 0
            else:
                c2, n2, y = rng.choice([x for x in cats if x != c1]), rng.choice([x for x in names if x != n1]), 0
            A.append(title(c1, n1)); B.append(title(c2, n2)); Y.append(y)
        return {"text_a": A, "text_b": B, "label": np.array(Y, dtype=np.int64)}

    # test uses names never seen in training -> OOV named entities (the char channel's job)
    tr_names, te_names = NAMES[:14], NAMES[14:]
    splits = {"train": gen(n_train, tr_names), "val": gen(n_val, tr_names), "test": gen(n_test, te_names)}
    return Task("titlesim", "pair", ["dissimilar", "similar"], splits, "pair")


# --------------------------------------------------------------------------------------
# registry + caching
# --------------------------------------------------------------------------------------

REGISTRY: dict[str, Callable[..., Task]] = {
    "snips": load_snips, "atis": load_atis, "sms_spam": load_sms_spam, "ag_news": load_ag_news,
    "imdb": load_imdb, "sentiment140": load_sentiment140, "jigsaw": load_jigsaw, "qqp": load_qqp,
    "slurp": load_slurp, "titlesim": load_titlesim,
}
TEXT_TASKS_PAPER = ["snips", "atis", "sms_spam", "ag_news", "imdb", "sentiment140", "jigsaw", "qqp"]


def _write_cache(task: Task, d: Path) -> None:
    ensure_dir(d)
    for sp, data in task.splits.items():
        with open(d / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            n = len(data["label"])
            for i in range(n):
                rec = {k: (v[i].tolist() if isinstance(v, np.ndarray) else v[i]) for k, v in data.items()}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    save_json({"name": task.name, "kind": task.kind, "label_names": task.label_names, "metric": task.metric,
               "splits": list(task.splits)}, d / "meta.json")


def _read_cache(d: Path) -> Task:
    meta = load_json(d / "meta.json")
    splits = {}
    for sp in meta["splits"]:
        cols: dict[str, list] = {}
        with open(d / f"{sp}.jsonl", encoding="utf-8") as f:
            for ln in f:
                rec = json.loads(ln)
                for k, v in rec.items():
                    cols.setdefault(k, []).append(v)
        cols["label"] = np.array(cols.get("label", []), dtype=np.int64)
        splits[sp] = cols
    return Task(meta["name"], meta["kind"], meta["label_names"], splits, meta["metric"])


def subsample_split(data: dict, n: int, seed: int, stratify: bool = True) -> dict:
    y = data["label"]
    if len(y) <= n:
        return data
    if stratify and y.ndim == 1:
        keep, _ = stratified_indices(y, n / len(y), seed, min_n=1, max_n=n)
    else:
        keep = np.sort(np.random.default_rng(seed).permutation(len(y))[:n])
    return _take(data, keep)


def load_task(name: str, cache_dir: str | Path, max_train: int | None = None, seed: int = 0,
              force: bool = False, **kw) -> Task:
    cache_dir = Path(cache_dir)
    d = cache_dir / name
    task = None
    if (d / "meta.json").exists() and not force:
        task = _read_cache(d)
        try:
            for sp, data in task.splits.items():  # a cache written by an older loader version may be broken
                _check_split(name, sp, data)
        except RuntimeError as e:
            log.warning(f"cached {name} is broken ({e}); rebuilding from source")
            shutil.rmtree(d, ignore_errors=True)
            task = None
    if task is None:
        task = REGISTRY[name](ensure_dir(cache_dir / "_raw"), seed=seed, **kw)
        for sp, data in task.splits.items():
            _check_split(name, sp, data)
        _write_cache(task, d)
    if max_train is not None and len(task.splits["train"]["label"]) > max_train:
        task.splits["train"] = subsample_split(task.splits["train"], max_train, seed)
    log.info(task.summary())
    return task


def load_tasks(names: list[str], cache_dir, max_train=None, seed=0, skip_failures=True) -> list[Task]:
    out = []
    for n in names:
        try:
            out.append(load_task(n, cache_dir, max_train=max_train, seed=seed))
        except Exception as e:  # noqa: BLE001
            if not skip_failures:
                raise
            log.warning(f"skipping task {n}: {e}")
    return out
