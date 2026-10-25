"""Result tables (Markdown + LaTeX) from the JSON files written by the run scripts."""
from __future__ import annotations

from pathlib import Path

from .utils import load_json

# AnySimLite Table 2 (arXiv:2606.26452): reported score(s) and #params (M).  Metric per row.
PAPER = {
    "titlesim": {"metric": "acc", "score": 88.73, "params_m": 0.1, "note": "private TitleSimCurated; ours is a synthetic stand-in"},
    "qqp": {"metric": "f1/acc", "score": "82.96 / 82.77", "params_m": 2.6},
    "sentiment140": {"metric": "f1/acc", "score": "80.17 / 80.22", "params_m": 1.3},
    "imdb": {"metric": "f1/acc", "score": "88.68 / 88.68", "params_m": 1.1},
    "snips": {"metric": "acc", "score": 98.21, "params_m": 0.35},
    "atis": {"metric": "acc", "score": 97.62, "params_m": 0.12},
    "sms_spam": {"metric": "f1/acc", "score": "97.50 / 99.28", "params_m": 0.47},
    "ag_news": {"metric": "acc", "score": 91.12, "params_m": 1.3},
    "jigsaw": {"metric": "roc-auc", "score": 94.20, "params_m": 3.6},
}
# Cheap published baselines that several AnySimLite numbers fall below (see README for sources)
CHEAP_BASELINES = {
    "ag_news": "n-gram TF-IDF 92.4 / fastText 92.5 (Zhang et al. 2015; Joulin et al. 2017)",
    "imdb": "NBSVM-bigram 91.22 (Wang & Manning 2012)",
}


def _fmt(x, nd=2):
    if x is None:
        return "–"
    if isinstance(x, str):
        return x
    return f"{100 * x:.{nd}f}" if abs(x) <= 1.0 else f"{x:.{nd}f}"


def _score(r: dict | None) -> str:
    if not r:
        return "–"
    if "auc" in r:
        s = _fmt(r["auc"])
        return s + (f" ± {100 * r['auc_std']:.2f}" if r.get("auc_std") is not None else "")
    if "acc" in r:
        s = _fmt(r["acc"])
        if r.get("acc_std") is not None:
            s += f" ± {100 * r['acc_std']:.2f}"
        if "f1" in r and r["f1"] is not None:
            s = f"{_fmt(r['f1'])} / " + s
        return s
    return "–"


def _kb(b) -> str:
    if b is None:
        return "–"
    return f"{b} B" if b < 2048 else f"{b / 1024:.1f} KB" if b < 100 * 1024 else f"{b / 1024:.0f} KB"


def _md(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def md_to_latex(md: str, caption: str = "", label: str = "") -> str:
    lines = [ln for ln in md.strip().splitlines() if not set(ln.replace("|", "").strip()) <= {"-", " "}]
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    ncol = len(rows[0])
    body = [" & ".join(c.replace("%", "\\%").replace("±", "$\\pm$").replace("_", "\\_") for c in r) + " \\\\" for r in rows]
    tex = ["\\begin{table}[t]", "\\centering", "\\small", f"\\begin{{tabular}}{{l{'c' * (ncol - 1)}}}", "\\toprule",
           body[0], "\\midrule", *body[1:], "\\bottomrule", "\\end{tabular}"]
    if caption:
        tex.append(f"\\caption{{{caption}}}")
    if label:
        tex.append(f"\\label{{{label}}}")
    tex.append("\\end{table}")
    return "\n".join(tex)


def table_regime1(res: dict) -> str:
    """Per-task full-data protocol: paper number, our AnySimLite reimplementation, CNM shared encoder,
    cheap baselines, footprint."""
    header = ["Task", "Metric", "AnySimLite (paper)", "AnySimLite (ours, per-task)", "CNM shared (20-shot protos)",
              "CNM shared (full-train protos)", "TF-IDF+LR", "NB-SVM", "Per-task bytes: ASL / CNM"]
    rows = []
    fp_c = res.get("footprint", {}).get("cnm", {}).get("per_task_bytes", {})
    fp_a = res.get("footprint", {}).get("anysimlite", {}).get("per_task_bytes", {})
    for t in res["tasks"]:
        p = PAPER.get(t, {})
        c = res["cnm"].get(t)
        full = c.get("acc_fulltrain_prototypes") if c else None
        if c and "acc_fulltrain_threshold" in c:  # pair task: threshold from val pairs if available, else from all train pairs
            full = c.get("acc_val_threshold", c["acc_fulltrain_threshold"])
        b = res.get("baselines", {}).get(t, {})
        rows.append([t, p.get("metric", res["cnm"].get(t, {}).get("metric", "")), str(p.get("score", "–")),
                     _score(res["anysimlite"].get(t)), _score(c), _fmt(full), _score(b.get("tfidf_lr")),
                     _score(b.get("nbsvm")), f"{_kb(fp_a.get(t))} / {_kb(fp_c.get(t))}"])
    fp = res.get("footprint", {})
    tot = ""
    if fp and fp.get("anysimlite", {}).get("n_tasks"):
        tot = (f"\n\n**Total on-device footprint for J={fp['cnm']['n_tasks']} tasks (int8):** "
               f"AnySimLite per-task models = {_kb(fp['anysimlite']['total_bytes'])}; "
               f"CNM = {_kb(fp['cnm']['encoder_bytes'])} shared encoder + {_kb(sum(fp['cnm']['per_task_bytes'].values()))} "
               f"task metrics/prototypes = **{_kb(fp['cnm']['total_bytes'])}**.")
    notes = "\n\nCheap-baseline anchors from the literature: " + "; ".join(f"{k}: {v}" for k, v in CHEAP_BASELINES.items())
    return _md(header, rows) + tot + notes


def table_regime2(res: dict) -> str:
    """Leave-one-task-out, 20 shots/class, closed-form metric vs baselines."""
    header = ["Held-out task", "CNM closed-form (whiten_pca)", "CNM identity (raw protos)", "CNM lda", "CNM whiten",
              "CNM + LR on shots", "TF-IDF+LR @shots", "AnySimLite trained on shots only", "SetFit @shots", "potion+LR @shots"]
    rows = []
    for t, r in res["holdout"].items():
        rows.append([t, _score(r.get("cnm_whiten_pca")), _score(r.get("cnm_identity")), _score(r.get("cnm_lda")),
                     _score(r.get("cnm_whiten")), _score(r.get("cnm_lr")), _score(r.get("tfidf_shots")),
                     _score(r.get("anysimlite_shots")), _score(r.get("setfit")), _score(r.get("potion_shots"))])
    return _md(header, rows)


def table_regime3(res: dict) -> str:
    """Accuracy on gold vs ASR transcripts, binned by WER, for each model variant."""
    header = ["Dataset", "ASR", "Model", "corpus WER", "acc (gold)", "acc (ASR)", "Δ", "wer=0", "0<wer≤.2", ".2<wer≤.5", "wer>.5"]
    rows = []
    for ds, per_asr in res["results"].items():
        for asr_name, per_model in per_asr.items():
            for model_name, r in per_model.items():
                bins = r["asr"]["bins"]

                def b(k):
                    v = bins.get(k, {}).get("acc")
                    n = bins.get(k, {}).get("n", 0)
                    return f"{_fmt(v)} (n={n})" if v is not None else "–"

                rows.append([ds, asr_name, model_name, f"{100 * r['asr']['corpus_mean_wer']:.1f}%", _fmt(r["gold_acc"]),
                             _fmt(r["asr"]["overall_acc"]), f"{100 * (r['asr']['overall_acc'] - r['gold_acc']):+.2f}",
                             b("wer=0"), b("0.0<wer<=0.2"), b("0.2<wer<=0.5"), b("wer>0.5")])
    return _md(header, rows)


def write_all_tables(results_dir: str | Path, out_dir: str | Path | None = None) -> dict[str, str]:
    results_dir = Path(results_dir)
    out_dir = Path(out_dir) if out_dir else results_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    made = {}
    for name, fn, cap in [("regime1", table_regime1, "Full-data per-task protocol (20 exemplars/class at inference)."),
                          ("regime2", table_regime2, "Leave-one-task-out few-shot (20 shots/class, closed-form metric)."),
                          ("regime3", table_regime3, "Speech-adjacent robustness: accuracy vs WER.")]:
        p = results_dir / f"{name}.json"
        if p.exists():
            md = fn(load_json(p))
            (out_dir / f"{name}.md").write_text(md, encoding="utf-8")
            (out_dir / f"{name}.tex").write_text(md_to_latex(md.split("\n\n")[0], cap, f"tab:{name}"), encoding="utf-8")
            made[name] = md
    return made
