"""Synthetic tasks for smoke tests (no network needed).  Each task has a clear lexical
signal so a tiny model trained for ~100 steps must beat chance by a wide margin."""
from __future__ import annotations

import numpy as np

from .data import Task

_POS = ["great", "wonderful", "loved", "excellent", "amazing", "delightful", "fantastic", "superb"]
_NEG = ["terrible", "awful", "hated", "boring", "dreadful", "poor", "disappointing", "horrible"]
_FILL = ["the", "movie", "was", "and", "it", "really", "quite", "a", "bit", "film", "story", "acting", "plot",
         "today", "i", "think", "that", "this", "one", "of", "them", "we", "saw", "yesterday"]
_TOPICS = {
    "sports": ["match", "goal", "league", "coach", "season", "tournament", "player", "score"],
    "finance": ["stocks", "market", "shares", "investor", "bank", "profit", "quarter", "earnings"],
    "science": ["researchers", "study", "space", "cells", "experiment", "telescope", "genome", "physics"],
    "politics": ["election", "minister", "parliament", "vote", "policy", "senate", "campaign", "governor"],
}
_INTENTS = {
    "play_music": ["play {x} by {y}", "put on some {x}", "i want to hear {x}", "start playing {y}"],
    "weather": ["what is the weather in {x}", "will it rain in {x} tomorrow", "forecast for {x}", "is it cold in {x}"],
    "alarm": ["set an alarm for {x}", "wake me up at {x}", "alarm at {x} please", "cancel my {x} alarm"],
    "restaurant": ["book a table at {x}", "reserve {x} for {y} people", "find a restaurant near {x}", "table for {y} at {x}"],
    "email": ["send an email to {x}", "read my latest email from {x}", "reply to {x}", "any new emails from {x}"],
}
_ARGS = ["jazz", "paris", "seven", "tokyo", "mom", "six am", "rock", "berlin", "the corner cafe", "alice", "bob",
         "noon", "delhi", "blues", "the pizza place", "nine", "eight thirty", "sydney", "carlos", "pop"]


def _sent(rng, words, n_fill=6):
    toks = rng.choice(_FILL, size=n_fill).tolist() + words
    rng.shuffle(toks)
    return " ".join(toks)


def synth_sentiment(rng, n) -> tuple[list[str], np.ndarray]:
    X, Y = [], []
    for _ in range(n):
        y = int(rng.integers(2))
        pool = _POS if y else _NEG
        X.append(_sent(rng, rng.choice(pool, size=2).tolist()))
        Y.append(y)
    return X, np.array(Y)


def synth_topic(rng, n) -> tuple[list[str], np.ndarray]:
    names = list(_TOPICS)
    X, Y = [], []
    for _ in range(n):
        y = int(rng.integers(len(names)))
        X.append(_sent(rng, rng.choice(_TOPICS[names[y]], size=3).tolist()))
        Y.append(y)
    return X, np.array(Y)


def synth_intent(rng, n) -> tuple[list[str], np.ndarray]:
    names = list(_INTENTS)
    X, Y = [], []
    for _ in range(n):
        y = int(rng.integers(len(names)))
        t = rng.choice(_INTENTS[names[y]])
        X.append(t.format(x=rng.choice(_ARGS), y=rng.choice(_ARGS)))
        Y.append(y)
    return X, np.array(Y)


def synth_multilabel(rng, n) -> tuple[list[str], np.ndarray]:
    """3 binary labels: contains a positive word / contains a sports word / contains a number word."""
    nums = ["one", "two", "three", "seven", "ten"]
    X, Y = [], []
    for _ in range(n):
        y = rng.integers(2, size=3)
        words = []
        if y[0]:
            words += rng.choice(_POS, size=1).tolist()
        if y[1]:
            words += rng.choice(_TOPICS["sports"], size=1).tolist()
        if y[2]:
            words += rng.choice(nums, size=1).tolist()
        X.append(_sent(rng, words))
        Y.append(y)
    return X, np.array(Y, dtype=np.int64)


def synth_pairs(rng, n) -> dict:
    """Pair task: two intent utterances are 'similar' iff same intent."""
    names = list(_INTENTS)
    A, B, Y = [], [], []
    for _ in range(n):
        y = int(rng.integers(2))
        i = int(rng.integers(len(names)))
        j = i if y else int((i + 1 + rng.integers(len(names) - 1)) % len(names))
        A.append(rng.choice(_INTENTS[names[i]]).format(x=rng.choice(_ARGS), y=rng.choice(_ARGS)))
        B.append(rng.choice(_INTENTS[names[j]]).format(x=rng.choice(_ARGS), y=rng.choice(_ARGS)))
        Y.append(y)
    return {"text_a": A, "text_b": B, "label": np.array(Y, dtype=np.int64)}


def make_synthetic_tasks(seed: int = 0, n_train: int = 800, n_val: int = 150, n_test: int = 300) -> list[Task]:
    rng = np.random.default_rng(seed)

    def cls(name, fn, labels, metric="acc", kind="classify"):
        sp = {}
        for s, n in [("train", n_train), ("val", n_val), ("test", n_test)]:
            x, y = fn(rng, n)
            sp[s] = {"text": x, "label": y}
        return Task(name, kind, labels, sp, metric)

    tasks = [
        cls("syn_sentiment", synth_sentiment, ["neg", "pos"], "f1"),
        cls("syn_topic", synth_topic, list(_TOPICS)),
        cls("syn_intent", synth_intent, list(_INTENTS)),
        cls("syn_multilabel", synth_multilabel, ["positive", "sports", "number"], "auc", kind="multilabel"),
        Task("syn_pairs", "pair", ["dissimilar", "similar"],
             {"train": synth_pairs(rng, n_train), "val": synth_pairs(rng, n_val), "test": synth_pairs(rng, n_test)}, "pair"),
    ]
    return tasks
