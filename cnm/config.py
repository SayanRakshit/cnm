from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace


@dataclass
class FeatConfig:
    """Vocabulary-free hashed featurizer (shared across tasks)."""

    n_buckets: int = 2 ** 15        # rows of the hashed embedding table (row 0 = padding).  v7 default 32k: holds the 40k-word
                                    # distilled vocabulary (fit cosine ~0.87 vs ~0.63 at 16k); --n_buckets 16384 = the 0.57 MB variant
    n_hashes: int = 2               # hash-embedding trick: each feature hits n_hashes rows
    use_bigrams: bool = True        # word bigram features
    subword_ngram: int = 3          # 3 = also hash char-3-grams of each word (default since v6: best regime-1 ablation,
                                    # +0.6 mean, and shares statistics between seen and unseen words); 0 = off
    max_subgrams: int = 4
    max_tokens: int = 256           # IMDB reviews are long; short utterances are unaffected (padding is per batch)
    max_chars: int = 1000
    truncation: str = "head_tail"   # head_tail keeps the start and the end of long texts; "head" = first tokens only


@dataclass
class ModelConfig:
    word_dim: int = 32
    lstm_hidden: int = 48           # per direction
    char_dim: int = 16
    char_kernels: tuple = (3, 5, 7)  # odd widths -> exact 'same' padding
    char_filters: int = 32
    embed_dim: int = 64             # shared embedding size d
    proj_rank: int = 16             # per-task metric rank r
    dropout: float = 0.1
    static_path: bool = True        # CNM only (v7): concat the mean hashed word vector (potion-style static path)


@dataclass
class TrainConfig:
    steps: int = 6000
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-4
    temperature: float = 0.07       # SupCon temperature
    hard_ratio: float = 0.8         # fraction of each batch drawn cluster-wise ("hard" negatives), AnySimLite uses 8:2
    task_sampling_alpha: float = 0.5
    kd_weight: float = 2.0          # distillation weight (MiniLM teacher in Colab; TF-IDF-SVD fallback)
    kd_mode: str = "feature"        # feature: cosine loss between a linear map of z and the teacher embedding (strong,
                                    # keeps the shared space general); relational: MSE of in-batch cosine matrices (weak)
    asr_weight: float = 0.0         # ASR-invariance InfoNCE weight
    asr_every: int = 1
    aug_prob: float = 0.0           # prob. of replacing a SLURP item by one of its ASR hypotheses in SupCon batches
    grad_clip: float = 1.0
    eval_every: int = 1000
    amp: bool = True
    seed: int = 0
    log_every: int = 100


@dataclass
class FewShotConfig:
    shots: int = 20                 # exemplars per class (AnySimLite protocol)
    n_draws: int = 5
    method: str = "whiten_pca"      # identity | whiten | lda | whiten_pca  (closed-form projector for unseen tasks)
    rank: int = 16
    aggregation: str = "prototype"  # prototype | mean | max | topk
    topk: int = 3


@dataclass
class GeneralConfig:
    """General-English distillation corpus (words + phrases + sentences; see cnm/corpus.py).  A hashed
    encoder only knows words it has seen, so without this an unseen-topic task cannot be added from a
    few shots.  weight = 0 (or enabled = False) turns it off (the v1-v5 behaviour)."""

    enabled: bool = True
    network: bool = True            # False = build the corpus from the training texts only (smoke test / offline)
    closed_form_init: bool = True   # v7: least-squares init of the hashed word table from the teacher's word embeddings
    weight: float = 2.0             # feature-KD weight on general texts (same head as the task-text KD)
    batch_size: int = 128           # general texts per step, drawn evenly from words / phrases / sentences
    every: int = 1                  # apply every k-th step
    n_words: int = 40_000
    n_phrases: int = 120_000
    n_sentences: int = 120_000
    min_words: int = 4              # sentence length limits (words)
    max_words: int = 40


@dataclass
class ExperimentConfig:
    feat: FeatConfig = field(default_factory=FeatConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    fewshot: FewShotConfig = field(default_factory=FewShotConfig)
    general: GeneralConfig = field(default_factory=GeneralConfig)
    teacher: str = "auto"           # auto | minilm | tfidf_svd  (embeddings used for hard-negative clustering / KD)
    max_train_per_task: int | None = 200_000

    def to_dict(self):
        return asdict(self)


def smoke_config() -> ExperimentConfig:
    """Tiny settings so the whole pipeline runs in a few minutes on CPU."""
    return ExperimentConfig(
        feat=FeatConfig(n_buckets=2 ** 12, max_tokens=48, max_chars=160),
        model=ModelConfig(word_dim=16, lstm_hidden=24, char_filters=16, embed_dim=32, proj_rank=8),
        train=TrainConfig(steps=120, batch_size=48, eval_every=60, log_every=30, amp=False, kd_weight=2.0),
        fewshot=FewShotConfig(shots=10, n_draws=2, rank=8),
        general=GeneralConfig(network=False, batch_size=32, n_words=600, n_phrases=400, n_sentences=400, min_words=3, max_words=30),
        teacher="tfidf_svd",
        max_train_per_task=2000,
    )


def full_config() -> ExperimentConfig:
    return ExperimentConfig()


def with_overrides(cfg: ExperimentConfig, **kw) -> ExperimentConfig:
    """with_overrides(cfg, train=dict(steps=100), model=dict(embed_dim=32))"""
    out = cfg
    for k, v in kw.items():
        sub = getattr(out, k)
        if isinstance(v, dict):
            out = replace(out, **{k: replace(sub, **v)})
        else:
            out = replace(out, **{k: v})
    return out
