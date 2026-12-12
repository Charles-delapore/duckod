"""Validation diagnostics for Origin-Destination spatial interaction models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DiagnosticsReport:
    """Comprehensive goodness-of-fit summary for predicted vs observed OD flows."""

    cpc: float
    srmse: float
    sorensen_index: float
    jsd: float
    pearson_r: float
    total_observed: float
    total_predicted: float
    distance_decay: pd.DataFrame | None = None


class FlowDiagnostics:
    """Standard mobility and spatial interaction goodness-of-fit diagnostics."""

    @staticmethod
    def _validate_pair(
        observed: np.ndarray, predicted: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        obs = np.asarray(observed, dtype=np.float64).ravel()
        pred = np.asarray(predicted, dtype=np.float64).ravel()
        if obs.shape != pred.shape:
            raise ValueError(f"Shape mismatch: observed {obs.shape} vs predicted {pred.shape}")
        if obs.size == 0:
            raise ValueError("Input flow arrays must be non-empty.")
        if np.any(obs < 0) or np.any(pred < 0):
            raise ValueError("Observed and predicted flows must be non-negative.")
        return obs, pred

    @classmethod
    def cpc(cls, observed: np.ndarray, predicted: np.ndarray) -> float:
        """Common Part of Commuters (CPC), bounded in [0, 1]; 1.0 for identical flows."""
        obs, pred = cls._validate_pair(observed, predicted)
        denom = float(obs.sum() + pred.sum())
        if denom == 0.0:
            return 1.0
        return float(2.0 * np.minimum(obs, pred).sum() / denom)

    @classmethod
    def sorensen_index(cls, observed: np.ndarray, predicted: np.ndarray) -> float:
        """Quantitative Sørensen similarity index (equivalent to CPC on non-negative flows)."""
        return cls.cpc(observed, predicted)

    @classmethod
    def srmse(cls, observed: np.ndarray, predicted: np.ndarray) -> float:
        """Standardized Root Mean Squared Error (SRMSE); 0.0 for identical flows."""
        obs, pred = cls._validate_pair(observed, predicted)
        mean_obs = float(obs.mean())
        if mean_obs == 0.0:
            return 0.0 if float(np.max(np.abs(pred - obs))) == 0.0 else float("inf")
        rmse = float(np.sqrt(np.mean((obs - pred) ** 2)))
        return rmse / mean_obs

    @classmethod
    def jsd(
        cls, observed: np.ndarray, predicted: np.ndarray, base: float = 2.0
    ) -> float:
        """Jensen-Shannon Divergence (JSD) between normalized flow distributions; 0.0 if identical."""
        obs, pred = cls._validate_pair(observed, predicted)
        sum_obs = float(obs.sum())
        sum_pred = float(pred.sum())
        if sum_obs == 0.0 and sum_pred == 0.0:
            return 0.0
        if sum_obs == 0.0 or sum_pred == 0.0:
            return 1.0

        p = obs / sum_obs
        q = pred / sum_pred
        m = 0.5 * (p + q)

        log_base = np.log(base)
        kl_pm = np.where(p > 0, p * (np.log(np.where(p > 0, p, 1.0)) - np.log(np.where(m > 0, m, 1.0))), 0.0)
        kl_qm = np.where(q > 0, q * (np.log(np.where(q > 0, q, 1.0)) - np.log(np.where(m > 0, m, 1.0))), 0.0)
        val = float(0.5 * (kl_pm.sum() + kl_qm.sum()) / log_base)
        return max(0.0, val)

    @staticmethod
    def distance_decay_summary(
        flows: np.ndarray,
        costs: np.ndarray,
        predicted: np.ndarray | None = None,
        n_bins: int = 10,
    ) -> pd.DataFrame:
        """Summarize observed (and optionally predicted) flow distribution across cost bins."""
        obs = np.asarray(flows, dtype=np.float64).ravel()
        c = np.asarray(costs, dtype=np.float64).ravel()
        if obs.shape != c.shape:
            raise ValueError("flows and costs must have identical length.")

        n_bins_eff = max(1, min(int(n_bins), len(np.unique(c))))
        quantiles = np.linspace(0.0, 1.0, n_bins_eff + 1)
        edges = np.unique(np.quantile(c, quantiles))
        if len(edges) < 2:
            edges = np.array([c.min() - 1e-9, c.max() + 1e-9])
        else:
            edges[0] -= 1e-9
            edges[-1] += 1e-9

        bin_idx = np.digitize(c, edges) - 1
        bin_idx = np.clip(bin_idx, 0, len(edges) - 2)

        total_obs = float(obs.sum())
        pred = np.asarray(predicted, dtype=np.float64).ravel() if predicted is not None else None
        total_pred = float(pred.sum()) if pred is not None else 0.0

        rows: list[dict[str, float | int]] = []
        cum_obs = 0.0
        for b in range(len(edges) - 1):
            mask = bin_idx == b
            if not np.any(mask):
                continue
            b_obs = float(obs[mask].sum())
            share = b_obs / total_obs if total_obs > 0 else 0.0
            cum_obs += share
            row: dict[str, float | int] = {
                "bin": b,
                "cost_min": float(c[mask].min()),
                "cost_max": float(c[mask].max()),
                "mean_cost": float(c[mask].mean()),
                "n_edges": int(mask.sum()),
                "observed_flow": b_obs,
                "observed_share": share,
                "cumulative_share": cum_obs,
            }
            if pred is not None:
                b_pred = float(pred[mask].sum())
                row["predicted_flow"] = b_pred
                row["predicted_share"] = b_pred / total_pred if total_pred > 0 else 0.0
            rows.append(row)

        return pd.DataFrame(rows)

    @classmethod
    def evaluate(
        cls,
        observed: np.ndarray,
        predicted: np.ndarray,
        costs: np.ndarray | None = None,
        n_bins: int = 10,
    ) -> DiagnosticsReport:
        """Compute all flow diagnostics in a single pass."""
        obs, pred = cls._validate_pair(observed, predicted)
        if np.std(obs) > 0 and np.std(pred) > 0:
            pearson_r = float(np.corrcoef(obs, pred)[0, 1])
        else:
            pearson_r = 1.0 if np.allclose(obs, pred) else 0.0

        decay_df = (
            cls.distance_decay_summary(obs, costs, predicted=pred, n_bins=n_bins)
            if costs is not None
            else None
        )
        return DiagnosticsReport(
            cpc=cls.cpc(obs, pred),
            srmse=cls.srmse(obs, pred),
            sorensen_index=cls.sorensen_index(obs, pred),
            jsd=cls.jsd(obs, pred),
            pearson_r=pearson_r,
            total_observed=float(obs.sum()),
            total_predicted=float(pred.sum()),
            distance_decay=decay_df,
        )
