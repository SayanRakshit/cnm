"""Encoders and per-task metric heads.

``Encoder`` is the AnySimLite word+char design (word embedding -> BiLSTM -> attention ||
char embedding -> Conv1D -> global max pool -> concat -> dense -> L2 norm).  Given a hashed
featurizer it becomes the *shared* CNM encoder; given a per-task vocabulary featurizer it
is the AnySimLite reimplementation.  The CNM encoder adds a *static path* (v7): the mean of the
hashed word vectors is concatenated before the dense layer, so the vocabulary knowledge distilled
into the table (cnm/init.py, cnm/corpus.py) reaches the output directly, as in Model2Vec/potion.

``ProjectorBank`` holds one low-rank metric W_t (d x r) per task.  Similarity under task t
is cos(W_t^T z, W_t^T z').  ``CosineHead`` is the pairwise similarity head used for
AnySimLite-style pair training (logit = a * cos + b).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .config import ModelConfig
from .features import CHAR_VOCAB

NEG = -1e4  # mask value that is safe in fp16


class WordChannel(nn.Module):
    def __init__(self, n_rows: int, cfg: ModelConfig):
        super().__init__()
        self.embedding = nn.Embedding(n_rows, cfg.word_dim, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.1)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.lstm = nn.LSTM(cfg.word_dim, cfg.lstm_hidden, batch_first=True, bidirectional=True)
        h2 = 2 * cfg.lstm_hidden
        self.attn = nn.Sequential(nn.Linear(h2, h2), nn.Tanh(), nn.Linear(h2, 1))
        self.dropout = nn.Dropout(cfg.dropout)
        self.out_dim = h2

    def forward(self, word: torch.Tensor, wmask: torch.Tensor, return_static: bool = False):
        # word: [B, T, K] (K hashed rows per token, summed) ; wmask: [B, T]
        e = self.embedding(word).sum(dim=2)  # [B, T, D]
        e = self.dropout(e)
        lengths = wmask.sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=word.shape[1])  # [B, T, 2H]
        scores = self.attn(h).squeeze(-1).masked_fill(~wmask, NEG)
        a = torch.softmax(scores.float(), dim=1).to(h.dtype)
        ctx = (a.unsqueeze(-1) * h).sum(dim=1)
        if not return_static:
            return ctx
        m = wmask.unsqueeze(-1).to(e.dtype)
        static = (e * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)  # mean of the token vectors (potion-style static path)
        return ctx, static


class CharChannel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embedding = nn.Embedding(CHAR_VOCAB, cfg.char_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(cfg.char_dim, cfg.char_filters, k, padding="same") for k in cfg.char_kernels]
        )
        self.out_dim = cfg.char_filters * len(cfg.char_kernels)

    def forward(self, char: torch.Tensor, cmask: torch.Tensor) -> torch.Tensor:
        e = self.embedding(char).transpose(1, 2)  # [B, D, C]
        m = (~cmask).unsqueeze(1)  # [B, 1, C]
        outs = []
        for conv in self.convs:
            y = F.relu(conv(e)).masked_fill(m, NEG)
            outs.append(y.max(dim=2).values)
        return torch.cat(outs, dim=1)


class Encoder(nn.Module):
    """Word+char document encoder producing an L2-normalised d-dim embedding."""

    def __init__(self, n_word_rows: int, cfg: ModelConfig, static_path: bool | None = None):
        super().__init__()
        self.cfg = cfg
        self.static_path = cfg.static_path if static_path is None else static_path
        self.word = WordChannel(n_word_rows, cfg)
        self.char = CharChannel(cfg)
        in_dim = self.word.out_dim + self.char.out_dim + (cfg.word_dim if self.static_path else 0)
        self.proj = nn.Linear(in_dim, cfg.embed_dim)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        c = self.char(batch["char"], batch["cmask"])
        if self.static_path:  # contextual (BiLSTM-attention) || static mean of hashed word vectors || char CNN
            w, s = self.word(batch["word"], batch["wmask"], return_static=True)
            feats = torch.cat([w, s, c], dim=1)
        else:
            feats = torch.cat([self.word(batch["word"], batch["wmask"]), c], dim=1)
        z = self.proj(self.dropout(feats))
        return F.normalize(z.float(), dim=1)


class ProjectorBank(nn.Module):
    """One low-rank metric per task: u_t = normalize(W_t^T z)."""

    def __init__(self, embed_dim: int, rank: int):
        super().__init__()
        self.embed_dim, self.rank = embed_dim, rank
        self.W = nn.ParameterDict()

    def add_task(self, name: str) -> None:
        if name in self.W:
            return
        w = torch.empty(self.embed_dim, self.rank)
        nn.init.orthogonal_(w)
        self.W[name] = nn.Parameter(w)

    def has(self, name: str) -> bool:
        return name in self.W

    def forward(self, z: torch.Tensor, task: str) -> torch.Tensor:
        return F.normalize(z @ self.W[task], dim=1)


class CosineHead(nn.Module):
    """Pairwise similarity logit = scale * cos + bias (AnySimLite 'distance layer')."""

    def __init__(self, init_scale: float = 10.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(init_scale))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, cos: torch.Tensor) -> torch.Tensor:
        return self.scale * cos + self.bias


class CNM(nn.Module):
    """Shared encoder + per-task projectors (+ a cosine head for pair-type tasks)."""

    def __init__(self, n_word_rows: int, cfg: ModelConfig, teacher_dim: int | None = None):
        super().__init__()
        self.encoder = Encoder(n_word_rows, cfg)
        self.projectors = ProjectorBank(cfg.embed_dim, cfg.proj_rank)
        self.pair_heads = nn.ModuleDict()
        # training-only head for feature-level distillation (never shipped; footprint counts encoder + projectors)
        self.kd_head = nn.Linear(cfg.embed_dim, teacher_dim) if teacher_dim else None

    def add_task(self, name: str, kind: str = "classify") -> None:
        self.projectors.add_task(name)
        if kind == "pair" and name not in self.pair_heads:
            self.pair_heads[name] = CosineHead()

    def embed(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(batch)

    def task_embed(self, batch: dict[str, torch.Tensor], task: str) -> torch.Tensor:
        return self.projectors(self.encoder(batch), task)

    def project(self, z: torch.Tensor, task: str) -> torch.Tensor:
        return self.projectors(z, task)


class AnySimLiteModel(nn.Module):
    """Per-task AnySimLite: encoder with task vocabulary + cosine head, trained on labelled pairs."""

    def __init__(self, n_word_rows: int, cfg: ModelConfig):
        super().__init__()
        self.encoder = Encoder(n_word_rows, cfg, static_path=False)  # the original design: no static path
        self.head = CosineHead()

    def embed(self, batch):
        return self.encoder(batch)
