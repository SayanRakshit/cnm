from __future__ import annotations

import torch
import torch.nn.functional as F


def _fp32(t: torch.Tensor):
    """Autocast-disabled context on the tensor's device (losses are computed in fp32)."""
    return torch.autocast(device_type=t.device.type, enabled=False)


def supcon_loss(u: torch.Tensor, y: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al. 2020) on L2-normalised u [B, r], labels y [B].
    Anchors without any positive in the batch are ignored.  Computed in fp32 (autocast off)."""
    with _fp32(u):
        u = u.float()
        B = u.shape[0]
        sim = u @ u.t() / temperature
        self_mask = torch.eye(B, dtype=torch.bool, device=u.device)
        sim = sim.masked_fill(self_mask, torch.finfo(sim.dtype).min)
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        pos = (y.view(-1, 1) == y.view(1, -1)) & ~self_mask
        n_pos = pos.sum(1)
        valid = n_pos > 0
        if valid.sum() == 0:
            return u.sum() * 0.0
        loss = -(log_prob * pos).sum(1)[valid] / n_pos[valid]
        return loss.mean()


def cosine_bce_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    with _fp32(logits):
        return F.binary_cross_entropy_with_logits(logits.float(), y.float())


def relational_kd_loss(z_student: torch.Tensor, e_teacher: torch.Tensor) -> torch.Tensor:
    """Match the in-batch cosine-similarity structure of the teacher (off-diagonal MSE)."""
    with _fp32(z_student):
        zs = F.normalize(z_student.float(), dim=1)
        et = F.normalize(e_teacher.float(), dim=1)
        Ss, St = zs @ zs.t(), et @ et.t()
        B = zs.shape[0]
        off = ~torch.eye(B, dtype=torch.bool, device=zs.device)
        return F.mse_loss(Ss[off], St[off])


def infonce_pair_loss(za: torch.Tensor, zb: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Symmetric InfoNCE between two views (gold transcript vs ASR hypothesis)."""
    with _fp32(za):
        za = F.normalize(za.float(), dim=1)
        zb = F.normalize(zb.float(), dim=1)
        logits = za @ zb.t() / temperature
        target = torch.arange(za.shape[0], device=za.device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def feature_kd_loss(z_student: torch.Tensor, kd_head: torch.nn.Module, e_teacher: torch.Tensor) -> torch.Tensor:
    """Feature-level distillation: a linear map of the student embedding must point in the direction of
    the teacher embedding (1 - cosine).  Unlike matching cosine matrices, this keeps the shared space a
    faithful low-dimensional copy of the teacher's semantics, which is what unseen tasks need."""
    with _fp32(z_student):
        pred = F.normalize(kd_head(z_student.float()), dim=1)
        et = F.normalize(e_teacher.float(), dim=1)
        return (1.0 - (pred * et).sum(1)).mean()
