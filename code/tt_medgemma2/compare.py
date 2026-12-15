"""Gate metrics against the fp32 goldens. Host only (torch)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class StageMetric:
    stage: str
    pcc: float
    nrmse: float  # ||got - golden|| / ||golden||
    max_abs: float
    golden_absmax: float

    def row(self) -> dict:
        return asdict(self)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson over the flattened tensors; nan for a constant side, so a constant output never passes a gate."""
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return float((a @ b) / den) if den > 0 else float("nan")


def metric(stage: str, got: torch.Tensor, golden: torch.Tensor) -> StageMetric:
    got, golden = got.float().reshape(golden.shape), golden.float()
    diff = got - golden
    return StageMetric(stage, pcc(got, golden), float(diff.norm() / golden.norm()), float(diff.abs().max()),
                       float(golden.abs().max()))


def router_agreement(dense: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> dict:
    """Device dense routing [S, E] (zeros off the chosen experts) against the golden top-k ids and weights [S, K]."""
    dense = dense.float().reshape(top_k_index.shape[0], -1)
    k = top_k_index.shape[-1]
    got = dense.topk(k, dim=-1).indices
    hits = torch.tensor([len(set(g.tolist()) & set(w.tolist())) for g, w in zip(got, top_k_index)], dtype=torch.float)
    golden_dense = torch.zeros_like(dense).scatter(1, top_k_index.long(), top_k_weights.float())
    return {"overlap": float(hits.mean() / k), "tokens_all_match": float((hits == k).float().mean()),
            "weights_pcc": pcc(dense, golden_dense), "tokens": int(top_k_index.shape[0])}


def top1_agreement(got: torch.Tensor, golden: torch.Tensor) -> float:
    """Share of rows ([..., vocab]) whose argmax matches."""
    return float((got.float().argmax(-1) == golden.float().argmax(-1)).float().mean())


NEAR_TIE = 0.5  # logits


def near_tie_agreement(got: torch.Tensor, golden: torch.Tensor, tie: float = NEAR_TIE) -> float:
    """Share of rows where the device argmax is the golden argmax, or a token the golden logits put within `tie` of
    their maximum (the fp32 reference itself is then a near-tie between the two)."""
    golden = golden.float()
    pick = got.float().argmax(-1, keepdim=True)
    gap = golden.max(-1).values - golden.gather(-1, pick).squeeze(-1)
    return float((gap <= tie).float().mean())
