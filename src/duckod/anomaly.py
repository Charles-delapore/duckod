"""Dynamic OD anomaly corridor detector with joint-contiguity vector Moran's I."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.spatial import cKDTree

from duckod.builder import SparseODTable


@dataclass
class AnomalyReport:
    """Output of ``ODFlowAnomalyDetector.detect``."""

    edge_anomalies: pd.DataFrame
    node_shifts: pd.DataFrame
    global_moran_i: float
    moran_z_score: float
    moran_p_value: float
    n_anomalous_corridors: int


class ODFlowAnomalyDetector:
    """Detect statistically anomalous OD corridors via residuals and flow-space Moran's I.

    Compares observed OD edge flows against baseline or model-expected flows to compute:
    1. Pearson residuals ``(T - T_hat) / sqrt(T_hat)``
    2. Signed Poisson deviance residuals
    3. Node net-flow structural shift z-scores
    4. Origin-destination joint-contiguity vector Moran's I (global + local) using a
       strictly sparse flow-flow CSR weight matrix (zero dense ``E x E`` allocation).
    """

    def __init__(
        self,
        *,
        deviance_threshold: float = 2.5,
        k_neighbors: int = 4,
        n_permutations: int = 199,
        random_seed: int = 42,
    ) -> None:
        self.deviance_threshold = float(deviance_threshold)
        self.k_neighbors = int(k_neighbors)
        self.n_permutations = int(n_permutations)
        self.random_seed = int(random_seed)

    @staticmethod
    def pearson_residuals(observed: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """Compute Pearson residuals ``(obs - exp) / sqrt(exp)``."""
        obs = np.asarray(observed, dtype=np.float64)
        exp = np.maximum(np.asarray(expected, dtype=np.float64), 1e-12)
        return (obs - exp) / np.sqrt(exp)

    @staticmethod
    def poisson_deviance_residuals(observed: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """Compute signed Poisson deviance residuals."""
        obs = np.asarray(observed, dtype=np.float64)
        exp = np.maximum(np.asarray(expected, dtype=np.float64), 1e-12)
        log_term = np.where(obs > 0.0, obs * np.log(np.maximum(obs, 1e-15) / exp), 0.0)
        dev = np.maximum(2.0 * (log_term - (obs - exp)), 0.0)
        return np.sign(obs - exp) * np.sqrt(dev)

    @staticmethod
    def _build_zone_neighbors(
        zone_coords: np.ndarray,
        k_neighbors: int,
    ) -> list[set[int]]:
        """Build symmetric k-NN spatial adjacency (including self) via ``cKDTree``."""
        n_zones = len(zone_coords)
        k_eff = min(k_neighbors + 1, n_zones)
        tree = cKDTree(zone_coords)
        _, idxs = tree.query(zone_coords, k=k_eff)
        if k_eff == 1:
            idxs = idxs[:, None]

        adj: list[set[int]] = [{i} for i in range(n_zones)]
        for i in range(n_zones):
            for j in idxs[i]:
                jj = int(j)
                adj[i].add(jj)
                adj[jj].add(i)
        return adj

    @staticmethod
    def _build_joint_contiguity_weights(
        o_pos: np.ndarray,
        d_pos: np.ndarray,
        zone_neighbors: list[set[int]],
    ) -> sparse.csr_matrix:
        """Construct row-standardized sparse OD joint-contiguity weight matrix ``W_F``.

        Two distinct edges ``e1 = (o1, d1)`` and ``e2 = (o2, d2)`` are flow-contiguous iff
        ``o2 in N(o1)`` (including ``o2 == o1``) AND ``d2 in N(d1)`` (including ``d2 == d1``).
        Built via edge hash-lookup in sparse CSR format with zero dense ``E x E`` allocation.
        """
        n_edges = len(o_pos)
        pair_to_edges: dict[tuple[int, int], list[int]] = {}
        for idx in range(n_edges):
            key = (int(o_pos[idx]), int(d_pos[idx]))
            pair_to_edges.setdefault(key, []).append(idx)

        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []

        for e_idx in range(n_edges):
            o_nbrs = zone_neighbors[int(o_pos[e_idx])]
            d_nbrs = zone_neighbors[int(d_pos[e_idx])]
            found: list[int] = []
            for on in o_nbrs:
                for dn in d_nbrs:
                    matches = pair_to_edges.get((on, dn))
                    if matches:
                        for m_idx in matches:
                            if m_idx != e_idx:
                                found.append(m_idx)
            if found:
                w = 1.0 / len(found)
                rows.extend([e_idx] * len(found))
                cols.extend(found)
                data.extend([w] * len(found))

        return sparse.csr_matrix(
            (np.asarray(data, dtype=np.float64), (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
            shape=(n_edges, n_edges),
        )

    def detect(
        self,
        observed_od: SparseODTable,
        expected_flows: np.ndarray | SparseODTable,
        *,
        zone_coords: np.ndarray | None = None,
        zone_ids: np.ndarray | None = None,
        zone_neighbors: dict[object, set[object]] | None = None,
    ) -> AnomalyReport:
        """Identify anomalous OD corridors and node net-flow structural shifts."""
        obs = observed_od.flows
        if isinstance(expected_flows, SparseODTable):
            exp_df = expected_flows.df[["origin_id", "dest_id", "flow"]].rename(
                columns={"flow": "_exp_flow"}
            )
            merged = observed_od.df[["origin_id", "dest_id"]].merge(
                exp_df, on=["origin_id", "dest_id"], how="left"
            )
            exp = merged["_exp_flow"].fillna(1e-6).to_numpy(dtype=np.float64)
        else:
            exp = np.asarray(expected_flows, dtype=np.float64).ravel()
            if len(exp) != len(obs):
                raise ValueError("expected_flows length must match observed_od.n_edges.")

        pearson = self.pearson_residuals(obs, exp)
        deviance = self.poisson_deviance_residuals(obs, exp)

        # Node net-flow structural shift z-scores
        all_nodes = observed_od.all_nodes
        node_to_idx = {n: i for i, n in enumerate(all_nodes)}
        o_node = np.array([node_to_idx[z] for z in observed_od.df["origin_id"]], dtype=np.int64)
        d_node = np.array([node_to_idx[z] for z in observed_od.df["dest_id"]], dtype=np.int64)
        n_nodes = len(all_nodes)

        obs_out = np.bincount(o_node, weights=obs, minlength=n_nodes)
        obs_in = np.bincount(d_node, weights=obs, minlength=n_nodes)
        exp_out = np.bincount(o_node, weights=exp, minlength=n_nodes)
        exp_in = np.bincount(d_node, weights=exp, minlength=n_nodes)

        obs_net = obs_in - obs_out
        exp_net = exp_in - exp_out
        net_diff = obs_net - exp_net
        # Under independent Poisson inflows & outflows, Var(I_u - O_u) = E[I_u] + E[O_u]
        poisson_se = np.sqrt(np.maximum(exp_in + exp_out, 1e-12))
        net_shift_z = net_diff / poisson_se

        node_shifts = pd.DataFrame(
            {
                "node_id": all_nodes,
                "observed_net_flow": obs_net,
                "expected_net_flow": exp_net,
                "net_flow_shift": net_diff,
                "net_shift_z": net_shift_z,
            }
        )

        # Origin-destination joint-contiguity vector Moran's I on deviance residuals
        global_i = 0.0
        moran_z = 0.0
        moran_p = 1.0
        local_i = np.zeros(len(obs), dtype=np.float64)
        spatial_lag = np.zeros(len(obs), dtype=np.float64)

        if zone_neighbors is not None or zone_coords is not None:
            if zone_neighbors is not None:
                z_ids = all_nodes if zone_ids is None else np.asarray(zone_ids)
                z_map = {zid: i for i, zid in enumerate(z_ids)}
                adj_list: list[set[int]] = [{i} for i in range(len(z_ids))]
                for u_id, nbr_set in zone_neighbors.items():
                    if u_id not in z_map:
                        continue
                    ui = z_map[u_id]
                    for v_id in nbr_set:
                        if v_id in z_map:
                            vi = z_map[v_id]
                            adj_list[ui].add(vi)
                            adj_list[vi].add(ui)
            else:
                assert zone_coords is not None
                coords = np.asarray(zone_coords, dtype=np.float64)
                z_ids = (
                    np.asarray(zone_ids)
                    if zone_ids is not None
                    else np.arange(len(coords), dtype=np.int64)
                )
                z_map = {zid: i for i, zid in enumerate(z_ids)}
                adj_list = self._build_zone_neighbors(coords, self.k_neighbors)

            o_pos = np.array([z_map[z] for z in observed_od.df["origin_id"]], dtype=np.int64)
            d_pos = np.array([z_map[z] for z in observed_od.df["dest_id"]], dtype=np.int64)
            W = self._build_joint_contiguity_weights(o_pos, d_pos, adj_list)
            s0 = float(W.sum())

            z_centered = deviance - float(np.mean(deviance))
            denom = float(np.dot(z_centered, z_centered))
            if s0 > 0.0 and denom > 1e-15:
                Wz = W @ z_centered
                n_e = len(obs)
                global_i = float((n_e / s0) * (np.dot(z_centered, Wz) / denom))
                std_dev = float(np.std(deviance))
                z_std = z_centered / max(std_dev, 1e-12)
                spatial_lag = W @ z_std
                local_i = z_std * spatial_lag

                # Conditional permutation test for pseudo-p-value and z-score
                rng = np.random.default_rng(self.random_seed)
                perm_i = np.empty(self.n_permutations, dtype=np.float64)
                for p_idx in range(self.n_permutations):
                    zp = rng.permutation(z_centered)
                    perm_i[p_idx] = (n_e / s0) * (np.dot(zp, W @ zp) / denom)
                perm_std = float(np.std(perm_i))
                perm_mean = float(np.mean(perm_i))
                if perm_std > 1e-12:
                    moran_z = float((global_i - perm_mean) / perm_std)
                    moran_p = float(2.0 * stats.norm.sf(abs(moran_z)))
                else:
                    moran_z = 0.0
                    moran_p = 1.0

        is_anomalous = np.abs(deviance) >= self.deviance_threshold
        corridor_type = np.where(
            is_anomalous & (deviance > 0.0),
            "surge",
            np.where(is_anomalous & (deviance < 0.0), "drop", "normal"),
        )

        edge_df = observed_od.df[["origin_id", "dest_id", "time_bin", "flow", "cost"]].copy()
        edge_df["expected_flow"] = exp
        edge_df["pearson_residual"] = pearson
        edge_df["deviance_residual"] = deviance
        edge_df["abs_deviance"] = np.abs(deviance)
        edge_df["local_moran_i"] = local_i
        edge_df["spatial_lag"] = spatial_lag
        edge_df["is_anomalous"] = is_anomalous
        edge_df["corridor_type"] = corridor_type

        return AnomalyReport(
            edge_anomalies=edge_df,
            node_shifts=node_shifts,
            global_moran_i=global_i,
            moran_z_score=moran_z,
            moran_p_value=moran_p,
            n_anomalous_corridors=int(np.sum(is_anomalous)),
        )
