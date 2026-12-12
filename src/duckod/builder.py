"""Sparse Origin-Destination (OD) table builder and DuckDB 2.0 / GeoParquet 2.0 SQL compiler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy import sparse
from shapely.geometry import LineString


@dataclass(frozen=True)
class CollectiveMobilityMetrics:
    """Summary of system-wide collective mobility structure on a sparse OD graph."""

    total_flow: float
    n_edges: int
    n_origins: int
    n_dests: int
    shannon_entropy: float
    normalized_entropy: float
    spatial_gini: float
    directional_asymmetry: float
    mean_cost: float


def _quote_ident(name: str) -> str:
    """Safely double-quote a SQL identifier for DuckDB."""
    return '"' + name.replace('"', '""') + '"'


def _quote_literal(value: str) -> str:
    """Safely single-quote a SQL string literal for DuckDB."""
    return "'" + value.replace("'", "''") + "'"


class SparseODTable:
    """Memory-efficient sparse OD edge table backed by Pandas / PyArrow and COO/CSR indices.

    Stores only active edges ``(origin_id, dest_id, time_bin, flow, cost)`` without ever
    materializing a dense ``N x N`` matrix.
    """

    REQUIRED_COLS = ("origin_id", "dest_id", "flow", "cost")

    def __init__(self, edges: pd.DataFrame | pa.Table) -> None:
        if isinstance(edges, pa.Table):
            df = edges.to_pandas()
        elif isinstance(edges, pd.DataFrame):
            df = edges.copy()
        else:
            raise TypeError(f"Expected pandas.DataFrame or pyarrow.Table, got {type(edges)!r}")

        missing = [c for c in self.REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required OD columns: {missing}")

        if "time_bin" not in df.columns:
            df["time_bin"] = "all"

        df["flow"] = df["flow"].astype(np.float64)
        df["cost"] = df["cost"].astype(np.float64)

        if np.any(df["flow"].to_numpy() < 0):
            raise ValueError("OD flows must be non-negative.")

        ordered = ["origin_id", "dest_id", "time_bin", "flow", "cost"]
        extra = [c for c in df.columns if c not in ordered]
        self._df = df[ordered + extra].reset_index(drop=True)

        # Build compact integer indices for origins and destinations separately
        orig_cat = pd.Categorical(self._df["origin_id"])
        dest_cat = pd.Categorical(self._df["dest_id"])
        self._origin_codes: np.ndarray = orig_cat.codes.astype(np.int64)
        self._dest_codes: np.ndarray = dest_cat.codes.astype(np.int64)
        self._unique_origins: np.ndarray = np.asarray(orig_cat.categories)
        self._unique_dests: np.ndarray = np.asarray(dest_cat.categories)

        # Unified node vocabulary for square sparse operators (node balance, asymmetry)
        all_nodes = pd.Index(self._unique_origins).union(pd.Index(self._unique_dests))
        self._all_nodes: np.ndarray = all_nodes.to_numpy()
        node_to_idx = pd.Series(np.arange(len(all_nodes), dtype=np.int64), index=all_nodes)
        self._node_origin_codes: np.ndarray = node_to_idx.loc[self._df["origin_id"]].to_numpy()
        self._node_dest_codes: np.ndarray = node_to_idx.loc[self._df["dest_id"]].to_numpy()

    @property
    def df(self) -> pd.DataFrame:
        """Underlying edge DataFrame."""
        return self._df

    @property
    def n_edges(self) -> int:
        return len(self._df)

    @property
    def n_origins(self) -> int:
        return len(self._unique_origins)

    @property
    def n_dests(self) -> int:
        return len(self._unique_dests)

    @property
    def n_nodes(self) -> int:
        return len(self._all_nodes)

    @property
    def origin_codes(self) -> np.ndarray:
        return self._origin_codes

    @property
    def dest_codes(self) -> np.ndarray:
        return self._dest_codes

    @property
    def unique_origins(self) -> np.ndarray:
        return self._unique_origins

    @property
    def unique_dests(self) -> np.ndarray:
        return self._unique_dests

    @property
    def all_nodes(self) -> np.ndarray:
        return self._all_nodes

    @property
    def flows(self) -> np.ndarray:
        return self._df["flow"].to_numpy(dtype=np.float64, copy=False)

    @property
    def costs(self) -> np.ndarray:
        return self._df["cost"].to_numpy(dtype=np.float64, copy=False)

    def origin_totals(self) -> np.ndarray:
        """Total outflow per unique origin (aligned with ``unique_origins``)."""
        return np.bincount(self._origin_codes, weights=self.flows, minlength=self.n_origins)

    def dest_totals(self) -> np.ndarray:
        """Total inflow per unique destination (aligned with ``unique_dests``)."""
        return np.bincount(self._dest_codes, weights=self.flows, minlength=self.n_dests)

    def to_arrow(self) -> pa.Table:
        """Zero-copy-friendly conversion to a PyArrow Table."""
        return pa.Table.from_pandas(self._df, preserve_index=False)

    def to_coo(self, value_col: str = "flow", square: bool = False) -> sparse.coo_matrix:
        """Return a SciPy sparse COO matrix without dense allocation."""
        vals = self._df[value_col].to_numpy(dtype=np.float64)
        if square:
            return sparse.coo_matrix(
                (vals, (self._node_origin_codes, self._node_dest_codes)),
                shape=(self.n_nodes, self.n_nodes),
            )
        return sparse.coo_matrix(
            (vals, (self._origin_codes, self._dest_codes)),
            shape=(self.n_origins, self.n_dests),
        )

    def to_csr(self, value_col: str = "flow", square: bool = False) -> sparse.csr_matrix:
        """Return a SciPy sparse CSR matrix without dense allocation."""
        return self.to_coo(value_col=value_col, square=square).tocsr()

    def node_balance(self) -> pd.DataFrame:
        """Compute per-node outflow, inflow, net flow (inflow - outflow), and balance ratio."""
        outflow = np.bincount(self._node_origin_codes, weights=self.flows, minlength=self.n_nodes)
        inflow = np.bincount(self._node_dest_codes, weights=self.flows, minlength=self.n_nodes)
        total = inflow + outflow
        net = inflow - outflow
        with np.errstate(divide="ignore", invalid="ignore"):
            net_ratio = np.where(total > 0, net / total, 0.0)
        return pd.DataFrame(
            {
                "node_id": self._all_nodes,
                "outflow": outflow,
                "inflow": inflow,
                "net_flow": net,
                "total_flow": total,
                "net_ratio": net_ratio,
            }
        )

    def collective_metrics(self) -> CollectiveMobilityMetrics:
        """Compute Shannon flow entropy, spatial Gini, directional asymmetry, and mean cost."""
        flows = self.flows
        total_flow = float(flows.sum())
        n_edges = self.n_edges

        if total_flow <= 0.0 or n_edges == 0:
            return CollectiveMobilityMetrics(
                total_flow=0.0,
                n_edges=n_edges,
                n_origins=self.n_origins,
                n_dests=self.n_dests,
                shannon_entropy=0.0,
                normalized_entropy=0.0,
                spatial_gini=0.0,
                directional_asymmetry=0.0,
                mean_cost=0.0,
            )

        # Shannon entropy over active positive flows
        pos = flows[flows > 0.0]
        probs = pos / total_flow
        shannon_entropy = float(-np.sum(probs * np.log(probs)))
        max_entropy = float(np.log(len(pos))) if len(pos) > 1 else 1.0
        normalized_entropy = float(shannon_entropy / max_entropy) if len(pos) > 1 else 0.0

        # Spatial Gini across active edges: G = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n + 1) / n
        sorted_flows = np.sort(flows)
        idx = np.arange(1, n_edges + 1, dtype=np.float64)
        spatial_gini = float(
            (2.0 * np.sum(idx * sorted_flows)) / (n_edges * total_flow)
            - (n_edges + 1.0) / n_edges
        )
        spatial_gini = max(0.0, min(1.0, spatial_gini))

        # Directional asymmetry using sparse CSR difference |T - T^T| on off-diagonal entries
        mat = self.to_csr(value_col="flow", square=True)
        mat_off = mat.copy()
        mat_off.setdiag(0.0)
        mat_off.eliminate_zeros()
        off_total = float(mat_off.sum())
        if off_total > 0.0:
            diff = mat_off - mat_off.T
            # Each unordered pair {i, j} appears twice in |T - T^T|, so divide by 2 * off_total
            directional_asymmetry = float(0.5 * np.abs(diff.data).sum() / off_total)
        else:
            directional_asymmetry = 0.0

        mean_cost = float(np.sum(flows * self.costs) / total_flow)

        return CollectiveMobilityMetrics(
            total_flow=total_flow,
            n_edges=n_edges,
            n_origins=self.n_origins,
            n_dests=self.n_dests,
            shannon_entropy=shannon_entropy,
            normalized_entropy=normalized_entropy,
            spatial_gini=spatial_gini,
            directional_asymmetry=directional_asymmetry,
            mean_cost=mean_cost,
        )

    def to_desire_lines(
        self,
        zones_gdf: gpd.GeoDataFrame,
        id_col: str = "zone_id",
        min_flow: float = 0.0,
        as_arrow: bool = False,
    ) -> gpd.GeoDataFrame | pa.Table:
        """Lazily build desire-line geometries and lon/lat endpoints for ``lonboard`` ArcLayer.

        Parameters
        ----------
        zones_gdf:
            GeoDataFrame of zone polygons or points containing ``id_col``.
        id_col:
            Column in ``zones_gdf`` matching ``origin_id`` and ``dest_id``.
        min_flow:
            Filter out edges with ``flow < min_flow`` before constructing geometries.
        as_arrow:
            If True, return a PyArrow Table with WKB geometry and endpoint coordinates ready
            for zero-copy export to ``lonboard.ArcLayer`` / GeoArrow consumers.
        """
        if id_col not in zones_gdf.columns:
            raise ValueError(f"Zone identifier column {id_col!r} not found in zones_gdf.")

        sub = self._df
        if min_flow > 0.0:
            sub = sub[sub["flow"] >= min_flow].copy()
        else:
            sub = sub.copy()

        # Compute centroids once per zone (never per edge); avoid CRS centroid warning for Points
        if len(zones_gdf) > 0 and bool((zones_gdf.geometry.geom_type == 'Point').all()):
            centroids = zones_gdf.geometry
        else:
            centroids = zones_gdf.geometry.centroid
        coords_df = pd.DataFrame(
            {
                id_col: zones_gdf[id_col].to_numpy(),
                "_x": centroids.x.to_numpy(dtype=np.float64),
                "_y": centroids.y.to_numpy(dtype=np.float64),
            }
        ).drop_duplicates(subset=[id_col])

        merged = (
            sub.merge(
                coords_df.rename(columns={id_col: "origin_id", "_x": "origin_lon", "_y": "origin_lat"}),
                on="origin_id",
                how="inner",
            )
            .merge(
                coords_df.rename(columns={id_col: "dest_id", "_x": "dest_lon", "_y": "dest_lat"}),
                on="dest_id",
                how="inner",
            )
            .reset_index(drop=True)
        )

        ox = merged["origin_lon"].to_numpy()
        oy = merged["origin_lat"].to_numpy()
        dx = merged["dest_lon"].to_numpy()
        dy = merged["dest_lat"].to_numpy()

        geoms = [
            LineString([(ox[i], oy[i]), (dx[i], dy[i])])
            for i in range(len(merged))
        ]
        gdf = gpd.GeoDataFrame(merged, geometry=geoms, crs=zones_gdf.crs)

        if as_arrow:
            arrow_df = pd.DataFrame(gdf.drop(columns=["geometry"]))
            arrow_df["geometry_wkb"] = gdf.geometry.to_wkb()
            return pa.Table.from_pandas(arrow_df, preserve_index=False)

        return gdf


class DuckODBuilder:
    """Streaming DuckDB 2.0 / GeoParquet 2.0 SQL compiler and pure-CPU PyArrow/Pandas OD builder."""

    @staticmethod
    def compile_duckdb_od_sql(
        input_parquet: str,
        output_geoparquet: str | None = None,
        *,
        origin_col: str = "origin_id",
        dest_col: str = "dest_id",
        time_col: str | None = "timestamp",
        time_bin: str | None = "1 hour",
        cost_col: str = "distance_km",
        weight_col: str | None = None,
        zones_parquet: str | None = None,
        zones_id_col: str = "zone_id",
        zones_geom_col: str = "geometry",
        min_flow: float = 1.0,
    ) -> str:
        """Compile streaming DuckDB 2.0 SQL to aggregate trip Parquet into sparse OD GeoParquet 2.0.

        Always emits ``LOAD spatial;`` and ``SET geometry_always_xy = true;`` for deterministic
        axis ordering and ``GEOPARQUET_VERSION 'V2'`` when exporting GeoParquet.
        """
        o_col = _quote_ident(origin_col)
        d_col = _quote_ident(dest_col)
        c_col = _quote_ident(cost_col)
        in_lit = _quote_literal(input_parquet)

        if time_col and time_bin:
            t_col = _quote_ident(time_col)
            tb_lit = _quote_literal(time_bin)
            time_expr = f"time_bucket(INTERVAL {tb_lit}, CAST({t_col} AS TIMESTAMP))"
            group_by = "1, 2, 3"
        elif time_col:
            t_col = _quote_ident(time_col)
            time_expr = f"CAST({t_col} AS VARCHAR)"
            group_by = "1, 2, 3"
        else:
            time_expr = "'all'"
            group_by = "1, 2"

        if weight_col:
            w_col = _quote_ident(weight_col)
            flow_expr = f"SUM(CAST({w_col} AS DOUBLE))"
            cost_expr = (
                f"SUM(CAST({c_col} AS DOUBLE) * CAST({w_col} AS DOUBLE)) "
                f"/ NULLIF(SUM(CAST({w_col} AS DOUBLE)), 0)"
            )
        else:
            flow_expr = "CAST(COUNT(*) AS DOUBLE)"
            cost_expr = f"AVG(CAST({c_col} AS DOUBLE))"

        od_cte = (
            "WITH od_edges AS (\n"
            "    SELECT\n"
            f"        {o_col} AS origin_id,\n"
            f"        {d_col} AS dest_id,\n"
            f"        {time_expr} AS time_bin,\n"
            f"        {flow_expr} AS flow,\n"
            f"        {cost_expr} AS cost\n"
            f"    FROM read_parquet({in_lit})\n"
            f"    WHERE {o_col} IS NOT NULL AND {d_col} IS NOT NULL\n"
            f"    GROUP BY {group_by}\n"
            f"    HAVING {flow_expr} >= {float(min_flow)}\n"
            ")"
        )

        if zones_parquet:
            z_lit = _quote_literal(zones_parquet)
            z_id = _quote_ident(zones_id_col)
            z_geom = _quote_ident(zones_geom_col)
            select_sql = (
                f"{od_cte},\n"
                "zone_centroids AS (\n"
                "    SELECT\n"
                f"        {z_id} AS zone_id,\n"
                f"        ST_Centroid({z_geom}) AS centroid\n"
                f"    FROM read_parquet({z_lit})\n"
                ")\n"
                "SELECT\n"
                "    e.origin_id,\n"
                "    e.dest_id,\n"
                "    e.time_bin,\n"
                "    e.flow,\n"
                "    e.cost,\n"
                "    ST_MakeLine(o.centroid, d.centroid) AS geometry\n"
                "FROM od_edges AS e\n"
                "INNER JOIN zone_centroids AS o ON e.origin_id = o.zone_id\n"
                "INNER JOIN zone_centroids AS d ON e.dest_id = d.zone_id"
            )
        else:
            select_sql = f"{od_cte}\nSELECT origin_id, dest_id, time_bin, flow, cost FROM od_edges"

        preamble = "LOAD spatial;\nSET geometry_always_xy = true;\n"
        if output_geoparquet:
            out_lit = _quote_literal(output_geoparquet)
            return (
                f"{preamble}"
                f"COPY (\n{select_sql}\n) TO {out_lit} (\n"
                "    FORMAT PARQUET,\n"
                "    GEOPARQUET_VERSION 'V2',\n"
                "    COMPRESSION ZSTD\n"
                ");"
            )
        return f"{preamble}{select_sql};"

    @staticmethod
    def from_trips(
        trips: pd.DataFrame | pa.Table,
        *,
        origin_col: str = "origin_id",
        dest_col: str = "dest_id",
        time_col: str | None = None,
        time_bin: str | None = None,
        cost_col: str = "distance_km",
        weight_col: str | None = None,
        min_flow: float = 0.0,
    ) -> SparseODTable:
        """Pure-CPU PyArrow/Pandas sparse OD aggregator mathematically equivalent to DuckDB SQL."""
        if isinstance(trips, pa.Table):
            df = trips.to_pandas()
        elif isinstance(trips, pd.DataFrame):
            df = trips
        else:
            raise TypeError(f"Expected pandas.DataFrame or pyarrow.Table, got {type(trips)!r}")

        required = [origin_col, dest_col, cost_col]
        if weight_col:
            required.append(weight_col)
        if time_col:
            required.append(time_col)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required trip columns: {missing}")

        work = pd.DataFrame(
            {
                "origin_id": df[origin_col].to_numpy(),
                "dest_id": df[dest_col].to_numpy(),
                "_cost": df[cost_col].to_numpy(dtype=np.float64),
            }
        )
        valid_mask = work["origin_id"].notna() & work["dest_id"].notna()
        if not bool(valid_mask.all()):
            work = work.loc[valid_mask].copy()

        if time_col is not None:
            t_series = df.loc[work.index, time_col]
            if time_bin is not None:
                work["time_bin"] = pd.to_datetime(t_series).dt.floor(time_bin)
            else:
                work["time_bin"] = t_series.to_numpy()
            group_cols = ["origin_id", "dest_id", "time_bin"]
        else:
            group_cols = ["origin_id", "dest_id"]

        if weight_col is not None:
            w = df.loc[work.index, weight_col].to_numpy(dtype=np.float64)
            work["_flow"] = w
            work["_wcost"] = w * work["_cost"].to_numpy(dtype=np.float64)
            agg = (
                work.groupby(group_cols, sort=False, observed=True)
                .agg(flow=("_flow", "sum"), _wcost=("_wcost", "sum"))
                .reset_index()
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                agg["cost"] = np.where(agg["flow"] > 0, agg["_wcost"] / agg["flow"], 0.0)
            agg = agg.drop(columns=["_wcost"])
        else:
            agg = (
                work.groupby(group_cols, sort=False, observed=True)
                .agg(flow=("_cost", "size"), cost=("_cost", "mean"))
                .reset_index()
            )
            agg["flow"] = agg["flow"].astype(np.float64)

        if time_col is None:
            agg["time_bin"] = "all"

        if min_flow > 0.0:
            agg = agg.loc[agg["flow"] >= min_flow].reset_index(drop=True)

        return SparseODTable(agg)

    @staticmethod
    def execute_duckdb_sql(sql: str, connection: Any = None) -> pd.DataFrame | None:
        """Execute compiled DuckDB 2.0 SQL if ``duckdb`` is installed in the runtime environment."""
        if connection is None:
            try:
                import duckdb  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Optional dependency 'duckdb>=2.0.0' is not installed. "
                    "Use DuckODBuilder.from_trips() for the pure-CPU backend or "
                    "install duckod[duckdb]."
                ) from exc
            con = duckdb.connect()
        else:
            con = connection

        rel = con.sql(sql)
        return rel.df() if rel is not None else None
