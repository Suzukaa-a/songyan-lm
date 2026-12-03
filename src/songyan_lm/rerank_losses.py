"""Reranking losses for SongyanLM Stage 2 / v9 (ListNet, Pairwise Margin, Prior-Aware Hybrid).

Designed to match inference-time fusion in `songyan_lm_rime.cc`:
    fused_score_i = lm_score_i + sp * (poet_w_i - max_poet_w) - rp * rank_i

Supports:
  - Graded ListNet (KL between relevance-derived target distribution and predicted softmax)
  - Smooth Pairwise Margin (softplus margin with hardness weighting for OOF negatives that beat gold)
  - Hybrid ListNet + Pairwise Margin
  - Standard Cross-Entropy (backwards-compatible default)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def char_match_ratio(cand: str, gold: str) -> float:
    """Fast length-aligned character similarity in [0, 1] for graded ListNet targets."""
    if cand == gold:
        return 1.0
    if not gold:
        return 0.0
    if len(cand) == len(gold):
        return sum(a == b for a, b in zip(cand, gold)) / len(gold)
    # Fallback to LCS-free prefix+suffix overlap bounded by max length
    n = max(len(cand), len(gold))
    m = min(len(cand), len(gold))
    matches = sum(a == b for a, b in zip(cand[:m], gold[:m]))
    return matches / max(1, n)


def apply_decoder_prior(
    lm_scores: torch.Tensor,
    poet_weights: torch.Tensor | None = None,
    poet_ranks: torch.Tensor | None = None,
    sentence_prior_weight: float = 0.0,
    rank_prior_weight: float = 0.0,
) -> torch.Tensor:
    """Add fixed decoder prior matching `songyan_lm_rime.cc` when training prior-aware rerankers.

    Args:
        lm_scores: [K] differentiable SongyanLM candidate log-scores.
        poet_weights: optional [K] Poet sentence weights from out-of-fold decoding.
        poet_ranks: optional [K] 0-based Poet ranks.
        sentence_prior_weight: weight on `(poet_w_i - max_poet_w)`.
        rank_prior_weight: penalty per rank step.
    """
    scores = lm_scores
    if poet_weights is not None and sentence_prior_weight != 0.0:
        rel_w = poet_weights - poet_weights.max()
        scores = scores + sentence_prior_weight * rel_w
    if poet_ranks is not None and rank_prior_weight != 0.0:
        scores = scores - rank_prior_weight * poet_ranks
    return scores


def listnet_loss(
    scores: torch.Tensor,
    relevances: torch.Tensor,
    tau_pred: float = 1.0,
    tau_target: float = 0.25,
    gold_boost: float = 0.35,
) -> torch.Tensor:
    """Graded ListNet loss: KL(softmax((rel + boost*1[gold]) / tau_target) || softmax(scores / tau_pred)).

    Expects index 0 to be the exact gold candidate (rel[0] == 1.0).
    Adding `gold_boost` guarantees strict separation between exact match (1.0) and
    1-character near-misses (e.g. 0.92), while still ranking near-misses above garbled candidates.
    """
    rel = relevances.to(dtype=torch.float32, device=scores.device).clone()
    rel[0] = rel[0] + gold_boost
    target_probs = F.softmax(rel / max(1e-4, tau_target), dim=-1)
    log_pred_probs = F.log_softmax(scores.float() / max(1e-4, tau_pred), dim=-1)
    return F.kl_div(log_pred_probs, target_probs, reduction="sum")


def pairwise_margin_loss(
    scores: torch.Tensor,
    relevances: torch.Tensor | None = None,
    margin: float = 1.0,
    beta: float = 2.0,
    poet_beat_gold_mask: torch.Tensor | None = None,
    hard_neg_weight: float = 2.0,
) -> torch.Tensor:
    """Smooth pairwise margin loss between gold (index 0) and negatives (indices 1..K-1).

    For each negative j >= 1:
        m_j = margin * (0.5 + 0.5 * (1 - rel_j))   if relevances given else margin
        loss_j = softplus(beta * (m_j - (s_0 - s_j))) / beta
    Negatives that Poet ranked ABOVE gold (`poet_beat_gold_mask[j] == True`) get upweighted
    by `hard_neg_weight` so capacity focuses on real out-of-fold decoding errors.
    """
    if scores.numel() < 2:
        return scores.new_zeros(())
    s_gold = scores[0].float()
    s_negs = scores[1:].float()
    if relevances is not None:
        rel_negs = relevances[1:].to(dtype=torch.float32, device=scores.device).clamp(0.0, 1.0)
        eff_margin = margin * (0.5 + 0.5 * (1.0 - rel_negs))
    else:
        eff_margin = torch.full_like(s_negs, margin)

    raw_pair = F.softplus(beta * (eff_margin - (s_gold - s_negs))) / max(1e-4, beta)
    if poet_beat_gold_mask is not None:
        mask = poet_beat_gold_mask[1:].to(dtype=torch.float32, device=scores.device)
        weights = 1.0 + (hard_neg_weight - 1.0) * mask
        return (raw_pair * weights).sum() / weights.sum().clamp_min(1.0)
    return raw_pair.mean()


def teacher_candidate_kl_loss(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    tau: float = 1.0,
) -> torch.Tensor:
    """Candidate-level distillation KL(softmax(teacher/tau) || softmax(student/tau)) * tau^2."""
    t = max(1e-4, float(tau))
    t_probs = F.softmax(teacher_scores.float().to(student_scores.device) / t, dim=-1)
    s_log_probs = F.log_softmax(student_scores.float() / t, dim=-1)
    return F.kl_div(s_log_probs, t_probs, reduction="sum") * (t * t)


def compute_rerank_loss(
    lm_scores: torch.Tensor,
    loss_type: str = "hybrid",
    relevances: torch.Tensor | None = None,
    poet_weights: torch.Tensor | None = None,
    poet_ranks: torch.Tensor | None = None,
    sentence_prior_weight: float = 0.0,
    rank_prior_weight: float = 0.0,
    margin: float = 1.0,
    margin_beta: float = 2.0,
    listnet_tau_target: float = 0.25,
    listnet_weight: float = 0.5,
    margin_weight: float = 0.5,
    hard_neg_weight: float = 2.0,
    teacher_scores: torch.Tensor | None = None,
    teacher_kl_weight: float = 0.0,
    teacher_tau: float = 1.0,
) -> torch.Tensor:
    """Unified entry point for Stage 2 / v9 candidate reranking loss.

    Index 0 in `lm_scores` MUST be the gold target candidate.
    """
    scores = apply_decoder_prior(
        lm_scores,
        poet_weights=poet_weights,
        poet_ranks=poet_ranks,
        sentence_prior_weight=sentence_prior_weight,
        rank_prior_weight=rank_prior_weight,
    )
    if loss_type == "ce":
        base_loss = F.cross_entropy(scores.float().unsqueeze(0), scores.new_zeros((1,), dtype=torch.long))
    else:
        if relevances is None:
            relevances = torch.zeros_like(scores, dtype=torch.float32)
            relevances[0] = 1.0

        beat_mask = None
        if poet_weights is not None and poet_weights.numel() == scores.numel():
            pw = poet_weights.to(dtype=torch.float32, device=scores.device)
            beat_mask = pw >= pw[0]

        if loss_type == "listnet":
            base_loss = listnet_loss(scores, relevances, tau_target=listnet_tau_target)
        elif loss_type == "margin":
            base_loss = pairwise_margin_loss(
                scores,
                relevances=relevances,
                margin=margin,
                beta=margin_beta,
                poet_beat_gold_mask=beat_mask,
                hard_neg_weight=hard_neg_weight,
            )
        elif loss_type == "hybrid":
            l_ln = listnet_loss(scores, relevances, tau_target=listnet_tau_target)
            l_pm = pairwise_margin_loss(
                scores,
                relevances=relevances,
                margin=margin,
                beta=margin_beta,
                poet_beat_gold_mask=beat_mask,
                hard_neg_weight=hard_neg_weight,
            )
            base_loss = listnet_weight * l_ln + margin_weight * l_pm
        else:
            raise ValueError(f"Unknown rerank loss_type: {loss_type!r}")

    if teacher_scores is not None and teacher_kl_weight > 0.0:
        t_fused = apply_decoder_prior(
            teacher_scores.to(device=scores.device, dtype=torch.float32),
            poet_weights=poet_weights,
            poet_ranks=poet_ranks,
            sentence_prior_weight=sentence_prior_weight,
            rank_prior_weight=rank_prior_weight,
        )
        base_loss = base_loss + teacher_kl_weight * teacher_candidate_kl_loss(scores, t_fused, tau=teacher_tau)
    return base_loss
