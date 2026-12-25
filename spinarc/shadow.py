"""Zero-label Cross-Space Shadow Residualization for heterogeneous dense & lexical representations.

Allows plugging any external embedding model, secondary `.spnx` view, or sparse retriever/BM25 score
matrix into Spinarc without a single labeled validation example or learned fusion weight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence


def _require_numpy():
    try:
        import numpy as np
        return np
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "spinarc.shadow matrix utilities require NumPy (`pip install numpy`). "
            "Native C++17 `Router.enable_lexical_shadow()` and `Router.enable_table_shadow()` "
            "run with zero Python dependencies."
        ) from exc


def unit_rows(x, eps: float = 1e-12):
    """Row-wise L2 normalization on float64 arrays."""
    np = _require_numpy()
    arr = np.asarray(x, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), eps)
    return arr / norms


def score_dispersion(scores, eps: float = 1e-10):
    """Standardize per-query candidate scores in centered Aitchison logit space and return `(z, std)`."""
    np = _require_numpy()
    s = np.asarray(scores, dtype=np.float64)
    centered = s - s.mean(axis=1, keepdims=True)
    sd = np.maximum(np.sqrt((centered * centered).mean(axis=1, keepdims=True)), eps)
    return centered / sd, sd


def row_standardize(scores, eps: float = 1e-10):
    """Standardize candidate scores per query to zero mean and unit RMS dispersion."""
    z, _ = score_dispersion(scores, eps=eps)
    return z


def center_with_ref_scale(scores, ref_std):
    """Center per-query candidate scores and scale by a reference dispersion `ref_std`."""
    np = _require_numpy()
    s = np.asarray(scores, dtype=np.float64)
    return (s - s.mean(axis=1, keepdims=True)) / np.maximum(ref_std, 1e-10)


def sharpen_votes(votes, num_classes: int, scale: float = 20.0):
    """Log-ratio sharpening and Aitchison standardization of non-negative lexical/exemplar votes."""
    np = _require_numpy()
    v = np.asarray(votes, dtype=np.float64)
    total = np.maximum(v.sum(axis=1, keepdims=True), 1e-20)
    z = row_standardize(np.log1p(np.maximum(0.0, scale * float(num_classes) * v / total)))
    return np.where(v.sum(axis=1, keepdims=True) > 1e-20, z, 0.0)


@dataclass
class ShadowBridge:
    """Zero-label Nadaraya-Watson cross-representation orthogonalizer over unlabeled anchors `U`.

    Given primary anchor embeddings `U_A` (e.g., from `router.encode_batch(anchor_texts, as_numpy=True)[0]`),
    projects any query's primary neighborhood distribution `p^A(q)` into an auxiliary dense or lexical space `B`
    to subtract redundant collinear expectations `q_hat^B = p^A(q) @ U_B` before score fusion.
    """

    primary_anchors: object
    beta: float = 16.0
    top_k: int | None = 64
    scale_by_sqrt_views: bool = False

    def __post_init__(self) -> None:
        np = _require_numpy()
        if isinstance(self.primary_anchors, (list, tuple)):
            views = [np.asarray(v, dtype=np.float64) for v in self.primary_anchors]
            self.num_views = len(views)
            self._anc_a = np.hstack(views) / np.sqrt(self.num_views)
        else:
            self.num_views = 1
            self._anc_a = np.asarray(self.primary_anchors, dtype=np.float64)
        self._eff_beta = float(self.beta) * (np.sqrt(self.num_views) if self.scale_by_sqrt_views else 1.0)

    def _pack_queries(self, queries_a):
        np = _require_numpy()
        if isinstance(queries_a, (list, tuple)):
            if len(queries_a) != self.num_views:
                raise ValueError(f"Expected {self.num_views} primary views, got {len(queries_a)}")
            return np.hstack([np.asarray(q, dtype=np.float64) for q in queries_a]) / np.sqrt(self.num_views)
        return np.asarray(queries_a, dtype=np.float64)

    def weights(self, queries_a, block: int = 2048):
        """Returns row-stochastic anchor neighborhood weights `p^A(q)` of shape `(Q, M)`."""
        np = _require_numpy()
        qa = self._pack_queries(queries_a)
        m = len(self._anc_a)
        out = np.zeros((len(qa), m), dtype=np.float64)
        for start in range(0, len(qa), block):
            sl = slice(start, start + block)
            logits = (qa[sl] @ self._anc_a.T) * self._eff_beta
            if self.top_k is not None and 0 < self.top_k < m:
                k = int(self.top_k)
                idx = np.argpartition(logits, -k, axis=1)[:, -k:]
                sub = np.take_along_axis(logits, idx, axis=1)
                sub -= sub.max(axis=1, keepdims=True)
                np.exp(sub, out=sub)
                sub /= sub.sum(axis=1, keepdims=True)
                rows = np.arange(len(sub))[:, None]
                out[sl][rows, idx] = sub
            else:
                logits -= logits.max(axis=1, keepdims=True)
                np.exp(logits, out=logits)
                logits /= logits.sum(axis=1, keepdims=True)
                out[sl] = logits
        return out

    def project(self, queries_a, anchors_b, *, spherical: bool = False):
        """Projects primary neighborhood weights `p^A(q)` onto auxiliary anchor representations `anchors_b`."""
        np = _require_numpy()
        sh = self.weights(queries_a) @ np.asarray(anchors_b, dtype=np.float64)
        return unit_rows(sh) if spherical else sh

    def linear_innovation(self, queries_a, queries_b, anchors_b, scorer_b: Callable):
        """Returns standardized auxiliary score innovation `Z(F_B(q^B)) - Z(F_B(q_hat^B))`."""
        np = _require_numpy()
        shadow_b = self.project(queries_a, anchors_b, spherical=False)
        z_act, ref_sd = score_dispersion(scorer_b(np.asarray(queries_b, dtype=np.float64)))
        z_hat = center_with_ref_scale(scorer_b(shadow_b), ref_sd)
        return z_act - z_hat

    def vote_innovation(
        self,
        queries_a,
        actual_votes,
        anchor_class_votes,
        *,
        kappa: float = 2.0,
        query_mass=None,
        positive_only: bool = True,
    ):
        """Mass-gated lexical/ballot shadow innovation; returns exact 0 when a query has zero vote mass.

        By default (`positive_only=True`), uses bounded L2-normalized vote cosines and one-sided positive
        residual `max(0, cos_act - cos_hat)` so paraphrases without literal support words are never penalized
        and single-class hits never blow up by `sqrt(K)`.
        """
        np = _require_numpy()
        v_act = np.asarray(actual_votes, dtype=np.float64)
        p_star = np.asarray(anchor_class_votes, dtype=np.float64)
        num_classes = p_star.shape[1]
        mass = v_act.sum(axis=1, keepdims=True) if query_mass is None else np.asarray(query_mass, dtype=np.float64).reshape(-1, 1)
        mass = np.where(v_act.max(axis=1, keepdims=True) > 1e-12, mass, 0.0)
        gate = mass / (mass + max(float(kappa), 1e-8))
        if positive_only:
            act_norm = np.maximum(np.linalg.norm(v_act, axis=1, keepdims=True), 1e-12)
            anc_norm = np.maximum(np.linalg.norm(p_star, axis=1, keepdims=True), 1e-12)
            c_act = np.where(v_act.max(axis=1, keepdims=True) > 1e-12, v_act / act_norm, 0.0)
            c_anc = np.where(p_star.max(axis=1, keepdims=True) > 1e-12, p_star / anc_norm, 0.0)
            c_hat = self.weights(queries_a) @ c_anc
            return gate * np.maximum(0.0, c_act - c_hat)
        v_hat = self.weights(queries_a) @ p_star
        return gate * (sharpen_votes(v_act, num_classes) - sharpen_votes(v_hat, num_classes))


def sequential_shadow_ensemble(
    view_anchors: Sequence[object],
    view_queries: Sequence[object],
    view_scorers: Sequence[Callable],
    *,
    beta: float = 16.0,
    top_k: int | None = 64,
):
    """Zero-parameter sequential bias-corrected Shadow Residualization across `R >= 2` dense views.

    Properties:
    - Finite-anchor isometric invariance: an auxiliary view `B = Q A` adds zero perturbation.
    - Manifold-coherence noise abstention: `rho_r -> 0` automatically when an auxiliary view is noisy.
    """
    np = _require_numpy()
    r_total = len(view_anchors)
    if r_total == 0:
        raise ValueError("At least one view is required")

    z_list = []
    sd_list = []
    for q_v, fn_v in zip(view_queries, view_scorers):
        zv, sdv = score_dispersion(fn_v(q_v))
        z_list.append(zv)
        sd_list.append(sdv)
    if r_total == 1:
        return z_list[0]

    self_norms_sq = []
    for u_v, q_v in zip(view_anchors, view_queries):
        p_self = ShadowBridge(u_v, beta=beta, top_k=top_k).weights(q_v)
        h_self = p_self @ np.asarray(u_v, dtype=np.float64)
        self_norms_sq.append((h_self * h_self).sum(axis=1, keepdims=True))

    s_running = z_list[0].copy()
    for r in range(1, r_total):
        bridge = ShadowBridge(list(view_anchors[:r]), beta=beta, top_k=top_k, scale_by_sqrt_views=True)
        p_prim = bridge.weights(list(view_queries[:r]))
        hat_prim = [p_prim @ np.asarray(view_anchors[j], dtype=np.float64) for j in range(r)]
        norm_prim_sq = sum((h * h).sum(axis=1, keepdims=True) for h in hat_prim) / float(r)
        rho_r = np.minimum(1.0, self_norms_sq[r] / np.maximum(norm_prim_sq, 1e-12))

        hat_b = p_prim @ np.asarray(view_anchors[r], dtype=np.float64)
        z_hat_b = center_with_ref_scale(view_scorers[r](hat_b), sd_list[r])
        z_hat_a = sum(center_with_ref_scale(view_scorers[j](hat_prim[j]), sd_list[j]) for j in range(r)) / float(r)
        s_running = s_running + rho_r * (z_list[r] + (z_hat_a - z_hat_b))

    return s_running


def logit_shadow_distill_targets(
    primary_logits,
    aux_logits,
    primary_anchors,
    primary_queries,
    aux_anchor_logits,
    *,
    gamma: float = 0.5,
    beta: float = 16.0,
    top_k: int | None = 64,
):
    """Multi-teacher Knowledge Distillation target builder via Logit Shadow Residualization.

    Constructs `z* = z_A + gamma * sigma_A * (Z_B(q) - Z_B_hat(p^A(q)))`, removing shared length
    and template bias predicted by primary teacher A while injecting strictly orthogonal dark-knowledge
    innovations from auxiliary teacher B into a single student classifier/router.
    """
    np = _require_numpy()
    za = np.asarray(primary_logits, dtype=np.float64)
    _, sd_a = score_dispersion(za)
    zb_std, sd_b = score_dispersion(np.asarray(aux_logits, dtype=np.float64))

    bridge = ShadowBridge(primary_anchors, beta=beta, top_k=top_k)
    p_a = bridge.weights(primary_queries)
    hat_logits_b = p_a @ np.asarray(aux_anchor_logits, dtype=np.float64)
    zb_hat_std = center_with_ref_scale(hat_logits_b, sd_b)

    return za + float(gamma) * sd_a * (zb_std - zb_hat_std)

