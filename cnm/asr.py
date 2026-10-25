"""Speech-adjacent evaluation: real ASR transcripts (SLURP audio -> faster-whisper) and a clearly
labelled *synthetic* ASR-noise stand-in for text-only datasets.

Pipeline for real speech (Colab, GPU):
    download_slurp_audio(...)        # Zenodo slurp_real.tar.gz, extracts only the recordings you need
    transcribe(...)                  # faster-whisper tiny/base/small -> JSONL {file, hyp}
    build_asr_pairs(...)             # (gold sentence, hypothesis) pairs + per-utterance WER
    accuracy_vs_wer(...)             # accuracy on gold vs ASR, binned by WER
"""
from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path

import numpy as np

from .data import Task
from .utils import download, ensure_dir, log

SLURP_AUDIO_URL = "https://zenodo.org/records/4274930/files/slurp_real.tar.gz?download=1"

# ------------------------------------------------------------------------------------------
# normalisation + WER
# ------------------------------------------------------------------------------------------

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s']")
_ENGLISH_NORMALIZER = None


def _whisper_normalizer():
    global _ENGLISH_NORMALIZER
    if _ENGLISH_NORMALIZER is None:
        try:
            from whisper_normalizer.english import EnglishTextNormalizer  # pip install whisper-normalizer

            _ENGLISH_NORMALIZER = EnglishTextNormalizer()
        except Exception:  # noqa: BLE001
            _ENGLISH_NORMALIZER = False
    return _ENGLISH_NORMALIZER or None


def normalize_text(text: str, use_whisper_normalizer: bool = True) -> str:
    """Lowercase, strip punctuation, collapse spaces (Whisper's English normaliser first if installed —
    it is applied to BOTH reference and hypothesis, so WER stays fair)."""
    t = text
    if use_whisper_normalizer:
        norm = _whisper_normalizer()
        if norm is not None:
            t = norm(t)
    t = t.lower().replace("-", " ")
    t = _PUNCT.sub(" ", t)
    return _WS.sub(" ", t).strip()


def wer(ref: str, hyp: str) -> float:
    import jiwer

    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return 0.0 if not h else 1.0
    if not h:
        return 1.0
    return float(jiwer.wer(r, h))


def corpus_wer(refs: list[str], hyps: list[str]) -> float:
    import jiwer

    r = [normalize_text(x) or "<empty>" for x in refs]
    h = [normalize_text(x) for x in hyps]
    return float(jiwer.wer(r, h))


# ------------------------------------------------------------------------------------------
# synthetic ASR noise (stand-in; NOT a substitute for real speech results)
# ------------------------------------------------------------------------------------------

_CONFUSIONS = {
    "to": ["two", "too"], "two": ["to", "too"], "for": ["four", "fore"], "four": ["for"], "there": ["their", "they're"],
    "their": ["there"], "your": ["you're", "you"], "you're": ["your"], "its": ["it's"], "it's": ["its"], "no": ["know"],
    "know": ["no"], "right": ["write"], "write": ["right"], "here": ["hear"], "hear": ["here"], "one": ["won"],
    "won": ["one"], "our": ["hour", "are"], "hour": ["our"], "are": ["our", "r"], "be": ["bee", "b"], "see": ["sea", "c"],
    "by": ["buy", "bye"], "buy": ["by"], "new": ["knew"], "knew": ["new"], "weather": ["whether"], "whether": ["weather"],
    "then": ["than"], "than": ["then"], "and": ["an", "in"], "an": ["and", "a"], "in": ["and", "inn"], "the": ["a", "ah"],
    "a": ["the", "uh"], "of": ["off", "have"], "have": ["of"], "i": ["hi", "eye"], "you": ["u", "ya"], "at": ["that", "it"],
    "on": ["own", "an"], "is": ["his", "as"], "was": ["what", "were"], "this": ["these", "that"], "that": ["this", "the"],
}
_FILLERS = ["uh", "um", "the", "a", "and", "so", "like"]


def _perturb_word(w: str, rng: np.random.Generator) -> str:
    if w in _CONFUSIONS and rng.random() < 0.7:
        return str(rng.choice(_CONFUSIONS[w]))
    if len(w) <= 2:
        return w + "s" if rng.random() < 0.5 else w[0]
    ops = ["drop", "swap", "dup", "vowel", "tail"]
    op = rng.choice(ops)
    i = int(rng.integers(1, len(w) - 1))
    if op == "drop":
        return w[:i] + w[i + 1:]
    if op == "swap":
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if op == "dup":
        return w[:i] + w[i] + w[i:]
    if op == "vowel":
        vowels = "aeiou"
        pos = [k for k, ch in enumerate(w) if ch in vowels]
        if pos:
            k = int(rng.choice(pos))
            return w[:k] + str(rng.choice(list(vowels.replace(w[k], "")))) + w[k + 1:]
        return w[:i] + w[i + 1:]
    return w[:-1] + str(rng.choice(["s", "d", "n", "t"]))


def synth_asr_noise(text: str, target_wer: float, rng: np.random.Generator) -> str:
    """Corrupt a transcript so that the expected WER ≈ target_wer (substitutions, deletions,
    insertions, word merges/splits).  Deterministic given rng."""
    words = normalize_text(text, use_whisper_normalizer=False).split()
    if not words:
        return text
    out = []
    i = 0
    while i < len(words):
        w = words[i]
        if rng.random() < target_wer:
            r = rng.random()
            if r < 0.6:
                out.append(_perturb_word(w, rng))
            elif r < 0.8:
                pass  # deletion
            elif r < 0.9:
                out.append(w)
                out.append(str(rng.choice(_FILLERS)))
            else:  # merge with next word (2 errors) or split (1 error)
                if i + 1 < len(words) and rng.random() < 0.5:
                    out.append(w + words[i + 1])
                    i += 1
                elif len(w) > 4:
                    k = int(rng.integers(2, len(w) - 1))
                    out.extend([w[:k], w[k:]])
                else:
                    out.append(_perturb_word(w, rng))
        else:
            out.append(w)
        i += 1
    return " ".join(out) if out else words[0]


def synth_noise_split(texts: list[str], target_wer: float, seed: int = 0, compute_wer: bool = True) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    hyps = [synth_asr_noise(t, target_wer, rng) for t in texts]
    wers = np.array([wer(t, h) for t, h in zip(texts, hyps)]) if compute_wer else np.full(len(texts), np.nan)
    return hyps, wers


# ------------------------------------------------------------------------------------------
# SLURP audio + faster-whisper
# ------------------------------------------------------------------------------------------


def slurp_needed_files(task: Task, split: str = "test", headset_only: bool = False) -> list[str]:
    files = []
    for recs in task.splits[split]["recordings"]:
        for f in recs:
            if headset_only and "headset" not in f:
                continue
            files.append(f)
    return sorted(set(files))


def download_slurp_audio(audio_dir: str | Path, needed: list[str] | None = None, tar_path: str | Path | None = None,
                         url: str = SLURP_AUDIO_URL) -> Path:
    """Download slurp_real.tar.gz (≈4 GB) and extract only `needed` flac files into audio_dir."""
    audio_dir = ensure_dir(audio_dir)
    if needed is not None and all((audio_dir / f).exists() for f in needed):
        return audio_dir
    tar_path = Path(tar_path) if tar_path else audio_dir.parent / "slurp_real.tar.gz"
    if not tar_path.exists():
        log.info(f"downloading SLURP audio from {url} (large; be patient)")
        download(url, tar_path, retries=2, timeout=600)
    need = set(needed) if needed is not None else None
    n = 0
    with tarfile.open(tar_path, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            base = Path(m.name).name
            if need is not None and base not in need:
                continue
            dest = audio_dir / base
            if dest.exists():
                continue
            f = tf.extractfile(m)
            with open(dest, "wb") as out:
                out.write(f.read())
            n += 1
    log.info(f"extracted {n} audio files to {audio_dir}")
    return audio_dir


def transcribe(audio_dir: str | Path, files: list[str], out_jsonl: str | Path, model_size: str = "tiny.en",
               device: str | None = None, beam_size: int = 1, max_files: int | None = None) -> dict[str, str]:
    """faster-whisper transcription with resume support. Returns {file: hypothesis}."""
    import torch
    from faster_whisper import WhisperModel  # pip install faster-whisper

    audio_dir, out_jsonl = Path(audio_dir), Path(out_jsonl)
    ensure_dir(out_jsonl.parent)
    done: dict[str, str] = {}
    if out_jsonl.exists():
        for ln in open(out_jsonl, encoding="utf-8"):
            r = json.loads(ln)
            done[r["file"]] = r["hyp"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = WhisperModel(model_size, device=device, compute_type="float16" if device == "cuda" else "int8")
    todo = [f for f in files if f not in done and (audio_dir / f).exists()]
    if max_files is not None:
        todo = todo[:max_files]
    log.info(f"transcribing {len(todo)} files with whisper-{model_size} on {device} ({len(done)} cached)")
    with open(out_jsonl, "a", encoding="utf-8") as out:
        for k, f in enumerate(todo):
            segments, _ = model.transcribe(str(audio_dir / f), beam_size=beam_size, language="en",
                                           vad_filter=False, condition_on_previous_text=False)
            hyp = " ".join(s.text.strip() for s in segments)
            done[f] = hyp
            out.write(json.dumps({"file": f, "hyp": hyp}) + "\n")
            if (k + 1) % 500 == 0:
                out.flush()
                log.info(f"  {k + 1}/{len(todo)}")
    return done


def load_transcripts(path: str | Path) -> dict[str, str]:
    d = {}
    for ln in open(path, encoding="utf-8"):
        r = json.loads(ln)
        d[r["file"]] = r["hyp"]
    return d


def build_asr_pairs(task: Task, transcripts: dict[str, str], split: str = "train") -> dict:
    """Align hypotheses with gold sentences. Returns dict with gold, hyp, label, utt_index, wer arrays."""
    sp = task.splits[split]
    gold, hyp, lab, utt, wers = [], [], [], [], []
    for i, recs in enumerate(sp["recordings"]):
        for f in recs:
            if f in transcripts:
                # light normalisation only (lowercase / punctuation) so the encoder sees what ASR produced;
                # the Whisper English normaliser is applied inside wer() to both sides for fair scoring
                h = normalize_text(transcripts[f], use_whisper_normalizer=False)
                gold.append(sp["text"][i]); hyp.append(h); lab.append(int(sp["label"][i])); utt.append(i)
                wers.append(wer(sp["text"][i], h))
    return {"gold": gold, "hyp": hyp, "label": np.array(lab, dtype=np.int64), "utt": np.array(utt),
            "wer": np.array(wers, dtype=np.float32)}


WER_BINS = [(0.0, 0.0), (0.0, 0.2), (0.2, 0.5), (0.5, 10.0)]


def accuracy_vs_wer(pred: np.ndarray, label: np.ndarray, wers: np.ndarray) -> dict:
    out = {"overall_acc": float((pred == label).mean()), "corpus_mean_wer": float(wers.mean()), "bins": {}}
    for lo, hi in WER_BINS:
        m = (wers == 0) if (lo == 0 and hi == 0) else (wers > lo) & (wers <= hi)
        name = "wer=0" if hi == 0 else f"{lo:.1f}<wer<={hi:.1f}" if hi < 10 else f"wer>{lo:.1f}"
        out["bins"][name] = {"n": int(m.sum()), "acc": float((pred[m] == label[m]).mean()) if m.any() else None}
    return out
