"""Pure-CPU sparse spatial interaction models (zero dense N x N matrix allocation).

Implements:
- ``SpatialInteractionSuite``: All 4 Wilson gravity models (unconstrained, production-constrained,
  attraction-constrained, doubly-constrained) via sparse IPF/Furness and PPML.
- ``NegativeBinomialGravity``: Overdispersed NB2 gravity model recovering decay and dispersion.
- ``RadiationModel``: Parameter-free Simini et al. (2012) Radiation model with ``cKDTree``
  intervening-opportunity counting and analytical finite-system origin-outflow conservation.
- ``CompetingDestinationsModel``: Fotheringham (1983) competing destinations gravity model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import optimize, special
from scipy.spatial import cKDTree

from duckod.builder import SparseODTable
from duckod.diagnostics import DiagnosticsReport, FlowDiagnostics

ModelType = Literal[
    "unconstrained",
    "production_constrained",
    "attraction_constrained",
    "doubly_constrained",
]
CalibrationMethod = Literal["ipf", "furness", "ppml"]
CostFunc = Literal["exp", "power"]


@dataclass
class ModelFitResult:
    """Result container for calibrated sparse spatial interaction models."""

    model_name: str
    predicted_flows: np.ndarray
    params: dict[str, float]
    converged: bool
    n_iter: int
    log_likelihood: float
    deviance: float
    origin_factors: np.ndarray | None = None
    dest_factors: np.ndarray | None = None
    diagnostics: DiagnosticsReport | None = None
    extra: dict[str, object] = field(default_factory=dict)


def _cost_feature(costs: np.ndarray, cost_func: CostFunc) -> np.ndarray:
    c = np.asarray(costs, dtype=np.float64)
    if cost_func == "exp":
        return c
    if cost_func == "power":
        return np.log(np.maximum(c, 1e-12))
    raise ValueError(f"Unsupported cost_func {cost_func!r}; expected 'exp' or 'power'.")


def _poisson_deviance(obs: np.ndarray, pred: np.ndarray) -> float:
    mu = np.maximum(pred, 1e-15)
    term = np.where(obs > 0, obs * np.log(np.maximum(obs, 1e-15) / mu), 0.0)
    return float(2.0 * np.sum(term - (obs - mu)))


def _poisson_loglik(obs: np.ndarray, pred: np.ndarray) -> float:
    mu = np.maximum(pred, 1e-15)
    return float(np.sum(obs * np.log(mu) - mu - special.gammaln(obs + 1.0)))


def _sparse_ipf_doubly(
    o_idx: np.ndarray,
    d_idx: np.ndarray,
    o_tot: np.ndarray,
    d_tot: np.ndarray,
    log_kernel: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 2000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
    """Sparse IPF / Furness balancing for doubly-constrained Wilson gravity (O(E) per iter)."""
    n_o = len(o_tot)
    n_d = len(d_tot)
    shift = float(np.max(log_kernel))
    kernel = np.exp(np.clip(log_kernel - shift, -700.0, 0.0))

    a = np.ones(n_o, dtype=np.float64)
    b = np.ones(n_d, dtype=np.float64)
    scale = max(1.0, float(np.max(o_tot)), float(np.max(d_tot)))
    converged = False
    n_iter = 0

    for it in range(1, max_iter + 1):
        n_iter = it
        denom_o = np.bincount(o_idx, weights=b[d_idx] * kernel, minlength=n_o)
        a = np.where(denom_o > 0.0, o_tot / denom_o, 0.0)

        denom_d = np.bincount(d_idx, weights=a[o_idx] * kernel, minlength=n_d)
        b = np.where(denom_d > 0.0, d_tot / denom_d, 0.0)

        if it % 5 == 0 or it == max_iter:
            pred = a[o_idx] * b[d_idx] * kernel
            o_pred = np.bincount(o_idx, weights=pred, minlength=n_o)
            d_pred = np.bincount(d_idx, weights=pred, minlength=n_d)
            max_err = max(
                float(np.max(np.abs(o_pred - o_tot))),
                float(np.max(np.abs(d_pred - d_tot))),
            )
            if max_err / scale < tol:
                converged = True
                break

    pred = a[o_idx] * b[d_idx] * kernel
    return pred, a, b, converged, n_iter


def _ppml_irls_linear(
    X: np.ndarray,
    y: np.ndarray,
    tol: float = 1e-11,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Exact sparse-edge Newton-Raphson / IRLS for Poisson Pseudo-Maximum Likelihood (PPML)."""
    p = X.shape[1]
    beta = np.zeros(p, dtype=np.float64)
    mean_y = max(float(np.mean(y)), 1e-6)
    beta[0] = np.log(mean_y)

    converged = False
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = np.exp(eta)
        grad = X.T @ (y - mu)
        hess = (X * mu[:, None]).T @ X + 1e-12 * np.eye(p)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(hess, grad, rcond=None)

        # Backtracking line search to guarantee monotone Poisson log-likelihood increase
        ll_curr = float(np.sum(y * eta - mu))
        alpha_ls = 1.0
        for _ in range(25):
            cand = beta + alpha_ls * step
            eta_cand = np.clip(X @ cand, -30.0, 30.0)
            mu_cand = np.exp(eta_cand)
            ll_cand = float(np.sum(y * eta_cand - mu_cand))
            if ll_cand >= ll_curr - 1e-12:
                beta = cand
                break
            alpha_ls *= 0.5
        else:
            beta = beta + alpha_ls * step

        if float(np.max(np.abs(alpha_ls * step))) < tol:
            converged = True
            break

    mu = np.exp(np.clip(X @ beta, -30.0, 30.0))
    return beta, mu, converged, n_iter


class SpatialInteractionSuite:
    """Sparse COO/CSR calibration suite for all 4 Wilson spatial interaction models.

    Supports both sparse IPF/Furness balancing and Poisson Pseudo-Maximum Likelihood (PPML).
    Never allocates a dense ``N x N`` matrix.
    """

    @staticmethod
    def fit(
        od: SparseODTable,
        *,
        model_type: ModelType = "doubly_constrained",
        method: CalibrationMethod = "ipf",
        cost_func: CostFunc = "exp",
        beta: float | None = None,
        origin_mass: np.ndarray | None = None,
        dest_mass: np.ndarray | None = None,
        tol: float = 1e-12,
        max_iter: int = 2000,
    ) -> ModelFitResult:
        """Fit one of the four Wilson gravity models on a ``SparseODTable``.

        Parameters
        ----------
        od:
            Sparse OD table containing active edges.
        model_type:
            One of ``"unconstrained"``, ``"production_constrained"``,
            ``"attraction_constrained"``, or ``"doubly_constrained"``.
        method:
            ``"ipf"`` / ``"furness"`` or ``"ppml"``.
        cost_func:
            ``"exp"`` for ``exp(-gamma * cost)`` or ``"power"`` for ``cost ** (-gamma)``.
        beta:
            Optional fixed distance-decay parameter ``gamma``. When ``None``, ``gamma`` is
            estimated via maximum likelihood.
        origin_mass, dest_mass:
            Optional positive mass vectors aligned with ``od.unique_origins`` and
            ``od.unique_dests``. Defaults to observed origin outflows / destination inflows.
        tol:
            Convergence tolerance for IPF/Furness marginal conservation or PPML step norm.
        max_iter:
            Maximum iterations for iterative solvers.
        """
        obs = od.flows
        o_idx = od.origin_codes
        d_idx = od.dest_codes
        x_c = _cost_feature(od.costs, cost_func)

        o_tot = od.origin_totals()
        d_tot = od.dest_totals()
        o_mass = np.asarray(origin_mass, dtype=np.float64) if origin_mass is not None else o_tot
        d_mass = np.asarray(dest_mass, dtype=np.float64) if dest_mass is not None else d_tot
        log_o = np.log(np.maximum(o_mass[o_idx], 1e-12))
        log_d = np.log(np.maximum(d_mass[d_idx], 1e-12))

        if method == "furness":
            method_norm: Literal["ipf", "ppml"] = "ipf"
        elif method in ("ipf", "ppml"):
            method_norm = method
        else:
            raise ValueError(f"Unsupported calibration method: {method!r}")

        if model_type == "unconstrained":
            if method_norm == "ppml" and beta is None:
                X = np.column_stack([np.ones(len(obs)), log_o, log_d, -x_c])
                coef, pred, conv, n_it = _ppml_irls_linear(X, obs, tol=tol, max_iter=max_iter)
                params = {
                    "intercept": float(coef[0]),
                    "alpha": float(coef[1]),
                    "beta_dest": float(coef[2]),
                    "gamma": float(coef[3]),
                }
            else:
                def _unconstrained_pred(gamma_val: float) -> tuple[np.ndarray, float]:
                    log_k = log_o + log_d - gamma_val * x_c
                    shift = float(np.max(log_k))
                    raw = np.exp(np.clip(log_k - shift, -700.0, 0.0))
                    scale_k = float(obs.sum() / max(raw.sum(), 1e-15))
                    return scale_k * raw, float(np.log(max(scale_k, 1e-15)) - shift)

                if beta is None:
                    res = optimize.minimize_scalar(
                        lambda g: -_poisson_loglik(obs, _unconstrained_pred(g)[0]),
                        bounds=(1e-6, 20.0),
                        method="bounded",
                    )
                    gamma_hat = float(res.x)
                    conv = bool(res.success)
                    n_it = int(getattr(res, "nit", 0))
                else:
                    gamma_hat = float(beta)
                    conv = True
                    n_it = 1
                pred, log_k_hat = _unconstrained_pred(gamma_hat)
                params = {
                    "intercept": log_k_hat,
                    "alpha": 1.0,
                    "beta_dest": 1.0,
                    "gamma": gamma_hat,
                }
            o_fac, d_fac = None, None

        elif model_type == "production_constrained":
            n_o = od.n_origins

            def _prod_pred(b_dest: float, gamma_val: float) -> tuple[np.ndarray, np.ndarray]:
                eta = b_dest * log_d - gamma_val * x_c
                # Per-origin max shift for numerical stability
                max_per_o = np.full(n_o, -np.inf, dtype=np.float64)
                np.maximum.at(max_per_o, o_idx, eta)
                w = np.exp(np.clip(eta - max_per_o[o_idx], -700.0, 0.0))
                denom = np.bincount(o_idx, weights=w, minlength=n_o)
                a_fac = np.where(denom > 0.0, o_tot / denom, 0.0)
                return a_fac[o_idx] * w, a_fac

            if method_norm == "ppml" and beta is None:
                def _nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
                    b_d, g_v = float(theta[0]), float(theta[1])
                    mu, _ = _prod_pred(b_d, g_v)
                    nll = -float(np.sum(obs * np.log(np.maximum(mu, 1e-15)) - mu))
                    diff = mu - obs
                    grad = np.array(
                        [float(np.sum(diff * log_d)), float(-np.sum(diff * x_c))],
                        dtype=np.float64,
                    )
                    return nll, grad

                opt = optimize.minimize(
                    _nll_and_grad,
                    x0=np.array([1.0, 0.1], dtype=np.float64),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=[(-10.0, 10.0), (-20.0, 20.0)],
                    options={"ftol": tol, "gtol": tol, "maxiter": max_iter},
                )
                b_hat, g_hat = float(opt.x[0]), float(opt.x[1])
                pred, o_fac = _prod_pred(b_hat, g_hat)
                conv, n_it = bool(opt.success), int(opt.nit)
                params = {"beta_dest": b_hat, "gamma": g_hat}
            else:
                if beta is None:
                    res = optimize.minimize_scalar(
                        lambda g: -_poisson_loglik(obs, _prod_pred(1.0, g)[0]),
                        bounds=(1e-6, 20.0),
                        method="bounded",
                    )
                    g_hat = float(res.x)
                    conv = bool(res.success)
                    n_it = int(getattr(res, "nit", 0))
                else:
                    g_hat = float(beta)
                    conv, n_it = True, 1
                pred, o_fac = _prod_pred(1.0, g_hat)
                params = {"beta_dest": 1.0, "gamma": g_hat}
            d_fac = None

        elif model_type == "attraction_constrained":
            n_d = od.n_dests

            def _attr_pred(a_orig: float, gamma_val: float) -> tuple[np.ndarray, np.ndarray]:
                eta = a_orig * log_o - gamma_val * x_c
                max_per_d = np.full(n_d, -np.inf, dtype=np.float64)
                np.maximum.at(max_per_d, d_idx, eta)
                w = np.exp(np.clip(eta - max_per_d[d_idx], -700.0, 0.0))
                denom = np.bincount(d_idx, weights=w, minlength=n_d)
                b_fac = np.where(denom > 0.0, d_tot / denom, 0.0)
                return b_fac[d_idx] * w, b_fac

            if method_norm == "ppml" and beta is None:
                def _nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
                    a_o, g_v = float(theta[0]), float(theta[1])
                    mu, _ = _attr_pred(a_o, g_v)
                    nll = -float(np.sum(obs * np.log(np.maximum(mu, 1e-15)) - mu))
                    diff = mu - obs
                    grad = np.array(
                        [float(np.sum(diff * log_o)), float(-np.sum(diff * x_c))],
                        dtype=np.float64,
                    )
                    return nll, grad

                opt = optimize.minimize(
                    _nll_and_grad,
                    x0=np.array([1.0, 0.1], dtype=np.float64),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=[(-10.0, 10.0), (-20.0, 20.0)],
                    options={"ftol": tol, "gtol": tol, "maxiter": max_iter},
                )
                a_hat, g_hat = float(opt.x[0]), float(opt.x[1])
                pred, d_fac = _attr_pred(a_hat, g_hat)
                conv, n_it = bool(opt.success), int(opt.nit)
                params = {"alpha": a_hat, "gamma": g_hat}
            else:
                if beta is None:
                    res = optimize.minimize_scalar(
                        lambda g: -_poisson_loglik(obs, _attr_pred(1.0, g)[0]),
                        bounds=(1e-6, 20.0),
                        method="bounded",
                    )
                    g_hat = float(res.x)
                    conv = bool(res.success)
                    n_it = int(getattr(res, "nit", 0))
                else:
                    g_hat = float(beta)
                    conv, n_it = True, 1
                pred, d_fac = _attr_pred(1.0, g_hat)
                params = {"alpha": 1.0, "gamma": g_hat}
            o_fac = None

        elif model_type == "doubly_constrained":
            if beta is None:
                # Profile out origin/dest fixed effects via sparse IPF; strictly convex in gamma
                def _obj(g_val: float) -> float:
                    p_try, _, _, _, _ = _sparse_ipf_doubly(
                        o_idx, d_idx, o_tot, d_tot, -g_val * x_c, tol=max(tol, 1e-9), max_iter=500
                    )
                    return -_poisson_loglik(obs, p_try)

                res = optimize.minimize_scalar(_obj, bounds=(1e-6, 20.0), method="bounded")
                g_hat = float(res.x)
            else:
                g_hat = float(beta)

            pred, o_fac, d_fac, conv, n_it = _sparse_ipf_doubly(
                o_idx, d_idx, o_tot, d_tot, -g_hat * x_c, tol=tol, max_iter=max_iter
            )
            params = {"gamma": g_hat}

        else:
            raise ValueError(f"Unsupported model_type: {model_type!r}")

        diag = FlowDiagnostics.evaluate(obs, pred, costs=od.costs)
        return ModelFitResult(
            model_name=f"wilson_{model_type}_{method_norm}",
            predicted_flows=pred,
            params=params,
            converged=conv,
            n_iter=n_it,
            log_likelihood=_poisson_loglik(obs, pred),
            deviance=_poisson_deviance(obs, pred),
            origin_factors=o_fac,
            dest_factors=d_fac,
            diagnostics=diag,
        )


class NegativeBinomialGravity:
    """Overdispersed Negative Binomial (NB2) gravity model.

    Models ``Var(T_ij) = mu_ij + alpha * mu_ij^2`` with log-link
    ``log(mu_ij) = intercept + alpha_o * log(O_i) + beta_d * log(D_j) - gamma * f(c_ij)``,
    jointly estimating distance decay ``gamma`` and overdispersion ``alpha`` via MLE.
    """

    @staticmethod
    def fit(
        od: SparseODTable,
        *,
        cost_func: CostFunc = "exp",
        origin_mass: np.ndarray | None = None,
        dest_mass: np.ndarray | None = None,
        max_iter: int = 500,
    ) -> ModelFitResult:
        obs = od.flows
        o_idx = od.origin_codes
        d_idx = od.dest_codes
        x_c = _cost_feature(od.costs, cost_func)

        o_mass = (
            np.asarray(origin_mass, dtype=np.float64)
            if origin_mass is not None
            else od.origin_totals()
        )
        d_mass = (
            np.asarray(dest_mass, dtype=np.float64)
            if dest_mass is not None
            else od.dest_totals()
        )
        X = np.column_stack(
            [
                np.ones(len(obs), dtype=np.float64),
                np.log(np.maximum(o_mass[o_idx], 1e-12)),
                np.log(np.maximum(d_mass[d_idx], 1e-12)),
                -x_c,
            ]
        )

        # Warm-start from PPML unconstrained fit
        beta_init, mu_init, _, _ = _ppml_irls_linear(X, obs, tol=1e-9, max_iter=50)
        mom_alpha = float(np.mean(((obs - mu_init) ** 2 - mu_init) / np.maximum(mu_init**2, 1e-6)))
        alpha_init = float(np.clip(mom_alpha, 1e-3, 10.0))

        def _nll_and_grad(params_vec: np.ndarray) -> tuple[float, np.ndarray]:
            beta = params_vec[:4]
            log_alpha = float(np.clip(params_vec[4], -12.0, 6.0))
            alpha = np.exp(log_alpha)
            r = 1.0 / alpha

            eta = np.clip(X @ beta, -25.0, 25.0)
            mu = np.exp(eta)
            rp_mu = r + mu

            ll = (
                special.gammaln(obs + r)
                - special.gammaln(r)
                - special.gammaln(obs + 1.0)
                + r * (np.log(r) - np.log(rp_mu))
                + obs * (np.log(np.maximum(mu, 1e-15)) - np.log(rp_mu))
            )
            nll = -float(np.sum(ll))

            # Analytical gradient wrt beta
            d_nll_d_eta = -(r * (obs - mu)) / rp_mu
            grad_beta = X.T @ d_nll_d_eta

            # Analytical gradient wrt log_alpha (dr/d(log_alpha) = -r)
            d_ll_dr = (
                special.digamma(obs + r)
                - special.digamma(r)
                + np.log(r / rp_mu)
                + 1.0
                - (obs + r) / rp_mu
            )
            grad_log_alpha = float(r * np.sum(d_ll_dr))

            return nll, np.concatenate([grad_beta, [grad_log_alpha]])

        x0 = np.concatenate([beta_init, [np.log(alpha_init)]])
        bounds = [(-30.0, 30.0), (-10.0, 10.0), (-10.0, 10.0), (-20.0, 20.0), (-12.0, 6.0)]
        opt = optimize.minimize(
            _nll_and_grad,
            x0=x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-8},
        )

        beta_hat = opt.x[:4]
        alpha_hat = float(np.exp(np.clip(opt.x[4], -12.0, 6.0)))
        pred = np.exp(np.clip(X @ beta_hat, -25.0, 25.0))
        nll_final, _ = _nll_and_grad(opt.x)
        diag = FlowDiagnostics.evaluate(obs, pred, costs=od.costs)

        return ModelFitResult(
            model_name="negative_binomial_gravity",
            predicted_flows=pred,
            params={
                "intercept": float(beta_hat[0]),
                "alpha_origin": float(beta_hat[1]),
                "beta_dest": float(beta_hat[2]),
                "gamma": float(beta_hat[3]),
                "alpha": alpha_hat,
            },
            converged=bool(opt.success),
            n_iter=int(opt.nit),
            log_likelihood=-float(nll_final),
            deviance=_poisson_deviance(obs, pred),
            diagnostics=diag,
        )


class RadiationModel:
    """Parameter-free Simini et al. (2012) Radiation model with ``cKDTree`` sparse counting.

    Computes exact intervening opportunities ``s_ij`` (total mass of zones strictly closer to
    origin ``i`` than destination ``j``, excluding ``i`` and ``j``) via ``scipy.spatial.cKDTree``
    without allocating any dense ``N x N`` matrix, and applies finite-system analytical
    origin-outflow conservation ``1 / (1 - m_i / M)``.
    """

    def __init__(
        self,
        zone_coords: np.ndarray,
        zone_masses: np.ndarray,
        zone_ids: np.ndarray | None = None,
    ) -> None:
        coords = np.asarray(zone_coords, dtype=np.float64)
        masses = np.asarray(zone_masses, dtype=np.float64).ravel()
        if coords.ndim != 2 or coords.shape[0] != len(masses):
            raise ValueError("zone_coords must have shape (N, D) matching len(zone_masses).")
        if np.any(masses <= 0.0):
            raise ValueError("All zone_masses must be strictly positive.")

        self._coords = coords
        self._masses = masses
        self._total_mass = float(masses.sum())
        self._zone_ids = (
            np.asarray(zone_ids) if zone_ids is not None else np.arange(len(masses), dtype=np.int64)
        )
        self._id_to_pos = {zid: idx for idx, zid in enumerate(self._zone_ids)}
        self._tree = cKDTree(self._coords)

    def intervening_opportunities(
        self,
        origin_pos: np.ndarray,
        dest_pos: np.ndarray,
    ) -> np.ndarray:
        """Compute exact intervening opportunity mass ``s_ij`` for sparse edge arrays."""
        o_pos = np.asarray(origin_pos, dtype=np.int64)
        d_pos = np.asarray(dest_pos, dtype=np.int64)
        s_ij = np.zeros(len(o_pos), dtype=np.float64)

        # Group edge indices by origin to issue one cKDTree ball query per active origin
        order = np.argsort(o_pos, kind="mergesort")
        sorted_o = o_pos[order]
        unique_o, start_idx = np.unique(sorted_o, return_index=True)
        end_idx = np.append(start_idx[1:], len(sorted_o))

        for u_idx, s_i, e_i in zip(unique_o, start_idx, end_idx):
            edge_slice = order[s_i:e_i]
            dests = d_pos[edge_slice]
            o_coord = self._coords[u_idx]
            dists = np.linalg.norm(self._coords[dests] - o_coord, axis=1)
            max_r = float(np.max(dists)) * (1.0 + 1e-12)

            nbrs = np.asarray(self._tree.query_ball_point(o_coord, r=max_r), dtype=np.int64)
            nbrs = nbrs[nbrs != u_idx]
            if nbrs.size == 0:
                continue

            nbr_dists = np.linalg.norm(self._coords[nbrs] - o_coord, axis=1)
            nbr_order = np.argsort(nbr_dists, kind="mergesort")
            nbr_dists_sorted = nbr_dists[nbr_order]
            nbr_masses_sorted = self._masses[nbrs[nbr_order]]
            prefix = np.concatenate([[0.0], np.cumsum(nbr_masses_sorted)])

            # Count strictly closer zones (d < r_ij); automatically excludes destination j itself
            insert_pos = np.searchsorted(nbr_dists_sorted, dists - 1e-12, side="left")
            s_ij[edge_slice] = prefix[insert_pos]

        return s_ij

    def predict(
        self,
        origin_ids: np.ndarray,
        dest_ids: np.ndarray,
        origin_outflows: dict[object, float] | np.ndarray,
        *,
        normalize: Literal["analytical", "empirical"] = "analytical",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict sparse OD flows and return ``(predicted_flows, s_ij)``.

        Parameters
        ----------
        origin_ids, dest_ids:
            1D arrays of zone IDs defining the sparse candidate OD pairs (``origin != dest``).
        origin_outflows:
            Either a dict mapping ``zone_id -> O_i`` or a 1D array aligned with ``zone_ids``.
        normalize:
            ``"analytical"`` applies the exact finite-system factor ``1 / (1 - m_i / M)``
            (Masucci et al., 2013), yielding exact origin-outflow conservation across all
            ``j != i``. ``"empirical"`` normalizes per-origin over the provided candidate edges.
        """
        o_pos = np.fromiter((self._id_to_pos[z] for z in origin_ids), dtype=np.int64, count=len(origin_ids))
        d_pos = np.fromiter((self._id_to_pos[z] for z in dest_ids), dtype=np.int64, count=len(dest_ids))

        if isinstance(origin_outflows, dict):
            outflow_arr = np.array([float(origin_outflows.get(z, 0.0)) for z in self._zone_ids], dtype=np.float64)
        else:
            outflow_arr = np.asarray(origin_outflows, dtype=np.float64).ravel()

        s_ij = self.intervening_opportunities(o_pos, d_pos)
        m_i = self._masses[o_pos]
        m_j = self._masses[d_pos]

        # Classic Simini et al. (2012) unnormalized radiation probability
        raw_p = np.where(
            o_pos != d_pos,
            (m_i * m_j) / ((m_i + s_ij) * (m_i + m_j + s_ij)),
            0.0,
        )

        if normalize == "analytical":
            finite_norm = 1.0 - (m_i / self._total_mass)
            probs = np.where(finite_norm > 0.0, raw_p / finite_norm, 0.0)
        elif normalize == "empirical":
            denom_per_o = np.bincount(o_pos, weights=raw_p, minlength=len(self._masses))
            probs = np.where(denom_per_o[o_pos] > 0.0, raw_p / denom_per_o[o_pos], 0.0)
        else:
            raise ValueError(f"Unsupported normalize mode: {normalize!r}")

        pred = outflow_arr[o_pos] * probs
        return pred, s_ij

    def fit_predict_table(
        self,
        od: SparseODTable,
        *,
        normalize: Literal["analytical", "empirical"] = "analytical",
    ) -> ModelFitResult:
        """Predict flows on a ``SparseODTable`` using observed origin outflows."""
        o_totals_map = dict(zip(od.unique_origins, od.origin_totals()))
        pred, s_ij = self.predict(
            od.df["origin_id"].to_numpy(),
            od.df["dest_id"].to_numpy(),
            o_totals_map,
            normalize=normalize,
        )
        obs = od.flows
        diag = FlowDiagnostics.evaluate(obs, pred, costs=od.costs)
        return ModelFitResult(
            model_name=f"radiation_{normalize}",
            predicted_flows=pred,
            params={"total_mass": self._total_mass},
            converged=True,
            n_iter=1,
            log_likelihood=_poisson_loglik(obs, pred),
            deviance=_poisson_deviance(obs, pred),
            diagnostics=diag,
            extra={"s_ij": s_ij},
        )


class CompetingDestinationsModel:
    """Fotheringham (1983) Competing Destinations spatial interaction model.

    Computes sparse destination accessibility ``A_{j(i)} = sum_{k != i, j} m_k * d_{jk}^sigma``
    via ``cKDTree`` (zero dense ``N x N`` allocation) and fits
    ``T_ij = k * O_i^alpha * D_j^beta * f(c_ij; gamma) * A_{j(i)}^delta`` via PPML.
    Negative ``delta`` captures competition; positive ``delta`` captures agglomeration.
    """

    @staticmethod
    def compute_accessibility(
        zone_coords: np.ndarray,
        zone_masses: np.ndarray,
        origin_pos: np.ndarray,
        dest_pos: np.ndarray,
        *,
        sigma: float = -1.0,
        k_neighbors: int | None = None,
        min_dist: float = 1e-6,
    ) -> np.ndarray:
        """Compute exact ``A_{j(i)} = sum_{k != i, j} m_k * d_{jk}^sigma`` sparsely."""
        coords = np.asarray(zone_coords, dtype=np.float64)
        masses = np.asarray(zone_masses, dtype=np.float64).ravel()
        n_zones = len(masses)
        k_eff = n_zones if k_neighbors is None else min(int(k_neighbors) + 1, n_zones)

        tree = cKDTree(coords)
        # Compute total accessibility A_j = sum_{k != j} m_k * d_{jk}^sigma without N x N matrix
        a_total = np.zeros(n_zones, dtype=np.float64)
        chunk_size = 256
        for start in range(0, n_zones, chunk_size):
            end = min(start + chunk_size, n_zones)
            dists, idxs = tree.query(coords[start:end], k=k_eff)
            if k_eff == 1:
                dists = dists[:, None]
                idxs = idxs[:, None]
            for local_row, j in enumerate(range(start, end)):
                nbr_idx = idxs[local_row]
                nbr_d = dists[local_row]
                mask = nbr_idx != j
                d_safe = np.maximum(nbr_d[mask], min_dist)
                a_total[j] = float(np.sum(masses[nbr_idx[mask]] * (d_safe**sigma)))

        # Exclude origin i from destination j's accessibility in O(1) per edge
        o_pos = np.asarray(origin_pos, dtype=np.int64)
        d_pos = np.asarray(dest_pos, dtype=np.int64)
        d_ij = np.linalg.norm(coords[d_pos] - coords[o_pos], axis=1)
        contrib_i = np.where(
            o_pos != d_pos,
            masses[o_pos] * (np.maximum(d_ij, min_dist) ** sigma),
            0.0,
        )
        a_edge = np.maximum(a_total[d_pos] - contrib_i, 1e-12)
        return a_edge

    @classmethod
    def fit(
        cls,
        od: SparseODTable,
        zone_coords: np.ndarray,
        zone_masses: np.ndarray,
        *,
        zone_ids: np.ndarray | None = None,
        cost_func: CostFunc = "exp",
        sigma: float = -1.0,
        k_neighbors: int | None = None,
        tol: float = 1e-11,
        max_iter: int = 100,
    ) -> ModelFitResult:
        """Calibrate Fotheringham's Competing Destinations model via sparse PPML."""
        z_ids = (
            np.asarray(zone_ids)
            if zone_ids is not None
            else np.arange(len(zone_masses), dtype=np.int64)
        )
        id_to_pos = {zid: idx for idx, zid in enumerate(z_ids)}
        o_pos = np.array([id_to_pos[z] for z in od.df["origin_id"]], dtype=np.int64)
        d_pos = np.array([id_to_pos[z] for z in od.df["dest_id"]], dtype=np.int64)

        a_edge = cls.compute_accessibility(
            zone_coords,
            zone_masses,
            o_pos,
            d_pos,
            sigma=sigma,
            k_neighbors=k_neighbors,
        )

        obs = od.flows
        x_c = _cost_feature(od.costs, cost_func)
        masses = np.asarray(zone_masses, dtype=np.float64)
        log_o = np.log(np.maximum(masses[o_pos], 1e-12))
        log_d = np.log(np.maximum(masses[d_pos], 1e-12))
        log_a = np.log(a_edge)

        X = np.column_stack([np.ones(len(obs)), log_o, log_d, -x_c, log_a])
        coef, pred, conv, n_it = _ppml_irls_linear(X, obs, tol=tol, max_iter=max_iter)
        diag = FlowDiagnostics.evaluate(obs, pred, costs=od.costs)

        return ModelFitResult(
            model_name="competing_destinations",
            predicted_flows=pred,
            params={
                "intercept": float(coef[0]),
                "alpha": float(coef[1]),
                "beta_dest": float(coef[2]),
                "gamma": float(coef[3]),
                "delta": float(coef[4]),
                "sigma": float(sigma),
            },
            converged=conv,
            n_iter=n_it,
            log_likelihood=_poisson_loglik(obs, pred),
            deviance=_poisson_deviance(obs, pred),
            diagnostics=diag,
            extra={"accessibility": a_edge},
        )
