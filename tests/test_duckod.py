"""Unit test suite for duckod v0.1.0 (unittest.TestCase, pytest-compatible)."""

from __future__ import annotations

import unittest

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
from shapely.geometry import Point

from duckod import (
    CompetingDestinationsModel,
    DuckODBuilder,
    FlowDiagnostics,
    NegativeBinomialGravity,
    ODFlowAnomalyDetector,
    RadiationModel,
    SparseODTable,
    SpatialInteractionSuite,
    __version__,
)


class TestDuckODBuilderAndMetrics(unittest.TestCase):
    """Test 1: Sparse OD aggregation, collective mobility metrics, and DuckDB 2.0 SQL."""

    def test_version_and_duckdb_sql_compilation(self) -> None:
        self.assertEqual(__version__, "0.1.0")
        sql = DuckODBuilder.compile_duckdb_od_sql(
            input_parquet="trips.parquet",
            output_geoparquet="od_edges.parquet",
            origin_col="o_zone",
            dest_col="d_zone",
            time_col="started_at",
            time_bin="1 hour",
            cost_col="dist_km",
            zones_parquet="zones.parquet",
            min_flow=5,
        )
        self.assertIn("LOAD spatial;", sql)
        self.assertIn("SET geometry_always_xy = true;", sql)
        self.assertIn("GEOPARQUET_VERSION 'V2'", sql)
        self.assertIn("ST_MakeLine", sql)
        self.assertIn("time_bucket(INTERVAL '1 hour'", sql)

    def test_from_trips_and_collective_metrics(self) -> None:
        trips = pd.DataFrame(
            {
                "origin_id": ["A", "A", "A", "B", "B", "C", "A"],
                "dest_id": ["B", "B", "C", "A", "C", "A", "B"],
                "distance_km": [5.0, 7.0, 10.0, 6.0, 4.0, 10.0, 6.0],
            }
        )
        od_pd = DuckODBuilder.from_trips(trips)
        od_pa = DuckODBuilder.from_trips(pa.Table.from_pandas(trips))

        self.assertEqual(od_pd.n_edges, 5)
        self.assertEqual(od_pa.n_edges, 5)
        self.assertAlmostEqual(float(od_pd.flows.sum()), 7.0)

        metrics = od_pd.collective_metrics()
        self.assertAlmostEqual(metrics.total_flow, 7.0)
        self.assertGreater(metrics.shannon_entropy, 0.0)
        self.assertGreaterEqual(metrics.normalized_entropy, 0.0)
        self.assertLessEqual(metrics.normalized_entropy, 1.0)
        self.assertGreaterEqual(metrics.spatial_gini, 0.0)
        self.assertLessEqual(metrics.spatial_gini, 1.0)
        # A->B has 3, B->A has 1, A->C has 1, C->A has 1, B->C has 1, C->B has 0
        # |T_ij - T_ji| over unordered pairs = |3-1| + |1-1| + |1-0| = 3; off-diag total = 7
        self.assertAlmostEqual(metrics.directional_asymmetry, 3.0 / 7.0, places=10)

        balance = od_pd.node_balance().set_index("node_id")
        self.assertAlmostEqual(float(balance.loc["A", "outflow"]), 4.0)
        self.assertAlmostEqual(float(balance.loc["A", "inflow"]), 2.0)
        self.assertAlmostEqual(float(balance.loc["A", "net_flow"]), -2.0)
        self.assertAlmostEqual(float(balance["net_flow"].sum()), 0.0)


class TestWilsonGravityModels(unittest.TestCase):
    """Test 2: Wilson doubly-constrained IPF conservation & PPML parameter recovery."""

    def test_doubly_constrained_ipf_marginal_conservation(self) -> None:
        rng = np.random.default_rng(123)
        n_o, n_d = 40, 35
        rows = []
        o_true = rng.uniform(0.5, 2.5, size=n_o)
        d_true = rng.uniform(0.5, 2.5, size=n_d)
        true_gamma = 0.25
        for i in range(n_o):
            # Keep sparse (~40% density) to verify sparse IPF
            dests = rng.choice(n_d, size=15, replace=False)
            for j in dests:
                cost = float(rng.uniform(1.0, 12.0))
                flow = float(np.exp(o_true[i] + d_true[j] - true_gamma * cost) * 10.0)
                rows.append((f"O{i}", f"D{j}", flow, cost))

        od = SparseODTable(pd.DataFrame(rows, columns=["origin_id", "dest_id", "flow", "cost"]))
        res = SpatialInteractionSuite.fit(
            od,
            model_type="doubly_constrained",
            method="ipf",
            cost_func="exp",
            tol=1e-12,
        )
        self.assertTrue(res.converged)
        self.assertAlmostEqual(res.params["gamma"], true_gamma, places=3)

        o_obs = od.origin_totals()
        d_obs = od.dest_totals()
        o_pred = np.bincount(od.origin_codes, weights=res.predicted_flows, minlength=od.n_origins)
        d_pred = np.bincount(od.dest_codes, weights=res.predicted_flows, minlength=od.n_dests)

        o_rel_err = float(np.max(np.abs(o_pred - o_obs) / np.maximum(o_obs, 1.0)))
        d_rel_err = float(np.max(np.abs(d_pred - d_obs) / np.maximum(d_obs, 1.0)))
        self.assertLess(o_rel_err, 1e-9)
        self.assertLess(d_rel_err, 1e-9)

    def test_ppml_parameter_recovery_all_four_models(self) -> None:
        rng = np.random.default_rng(7)
        n = 25
        o_mass = rng.uniform(100.0, 1000.0, size=n)
        d_mass = rng.uniform(100.0, 1000.0, size=n)

        true_intercept = -3.2
        true_alpha = 0.85
        true_beta = 0.92
        true_gamma = 0.35

        rows = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                cost = float(rng.uniform(1.0, 10.0))
                mu = np.exp(
                    true_intercept
                    + true_alpha * np.log(o_mass[i])
                    + true_beta * np.log(d_mass[j])
                    - true_gamma * cost
                )
                rows.append((i, j, float(mu), cost))

        od = SparseODTable(pd.DataFrame(rows, columns=["origin_id", "dest_id", "flow", "cost"]))

        # Unconstrained PPML exact recovery
        res_u = SpatialInteractionSuite.fit(
            od,
            model_type="unconstrained",
            method="ppml",
            cost_func="exp",
            origin_mass=o_mass,
            dest_mass=d_mass,
        )
        self.assertTrue(res_u.converged)
        self.assertAlmostEqual(res_u.params["intercept"], true_intercept, places=4)
        self.assertAlmostEqual(res_u.params["alpha"], true_alpha, places=4)
        self.assertAlmostEqual(res_u.params["beta_dest"], true_beta, places=4)
        self.assertAlmostEqual(res_u.params["gamma"], true_gamma, places=4)

        # Production-constrained PPML recovery + origin marginal conservation
        res_p = SpatialInteractionSuite.fit(
            od,
            model_type="production_constrained",
            method="ppml",
            cost_func="exp",
            dest_mass=d_mass,
        )
        self.assertTrue(res_p.converged)
        self.assertAlmostEqual(res_p.params["beta_dest"], true_beta, places=3)
        self.assertAlmostEqual(res_p.params["gamma"], true_gamma, places=3)
        o_pred_p = np.bincount(od.origin_codes, weights=res_p.predicted_flows, minlength=od.n_origins)
        self.assertLess(float(np.max(np.abs(o_pred_p - od.origin_totals()))), 1e-8)

        # Attraction-constrained PPML recovery + dest marginal conservation
        res_a = SpatialInteractionSuite.fit(
            od,
            model_type="attraction_constrained",
            method="ppml",
            cost_func="exp",
            origin_mass=o_mass,
        )
        self.assertTrue(res_a.converged)
        self.assertAlmostEqual(res_a.params["alpha"], true_alpha, places=3)
        self.assertAlmostEqual(res_a.params["gamma"], true_gamma, places=3)
        d_pred_a = np.bincount(od.dest_codes, weights=res_a.predicted_flows, minlength=od.n_dests)
        self.assertLess(float(np.max(np.abs(d_pred_a - od.dest_totals()))), 1e-8)


class TestRadiationModel(unittest.TestCase):
    """Test 3: Radiation model analytical origin-outflow conservation & cKDTree s_ij."""

    def test_analytical_conservation_and_intervening_opportunities(self) -> None:
        rng = np.random.default_rng(99)
        n_zones = 30
        # Distinct continuous coordinates ensure unambiguous distance ordering
        coords = rng.uniform(0.0, 100.0, size=(n_zones, 2))
        masses = rng.uniform(500.0, 10000.0, size=n_zones)
        outflows = rng.uniform(200.0, 2000.0, size=n_zones)
        zone_ids = np.array([f"Z{i:02d}" for i in range(n_zones)])

        model = RadiationModel(coords, masses, zone_ids=zone_ids)

        # Build all off-diagonal pairs
        o_list, d_list = [], []
        for i in range(n_zones):
            for j in range(n_zones):
                if i != j:
                    o_list.append(zone_ids[i])
                    d_list.append(zone_ids[j])

        o_arr = np.array(o_list)
        d_arr = np.array(d_list)
        pred, s_ij = model.predict(o_arr, d_arr, outflows, normalize="analytical")

        # Verify exact analytical origin-outflow conservation: rel_err < 1e-10
        pred_by_o = pd.Series(pred).groupby(o_arr).sum().reindex(zone_ids).to_numpy()
        rel_err = float(np.max(np.abs(pred_by_o - outflows) / outflows))
        self.assertLess(rel_err, 1e-10)

        # Spot-check cKDTree s_ij against brute-force Euclidean distance count for origin 0
        d0 = np.linalg.norm(coords - coords[0], axis=1)
        for edge_idx, j in enumerate(range(1, n_zones)):
            expected_s = float(masses[(d0 < d0[j]) & (np.arange(n_zones) != 0)].sum())
            self.assertAlmostEqual(float(s_ij[edge_idx]), expected_s, places=8)


class TestNegativeBinomialAndCompetingDestinations(unittest.TestCase):
    """Test 4: NB2 overdispersion recovery + Competing Destinations accessibility parameter."""

    def test_negative_binomial_overdispersion_recovery(self) -> None:
        rng = np.random.default_rng(2026)
        n = 40
        o_mass = rng.uniform(50.0, 300.0, size=n)
        d_mass = rng.uniform(50.0, 300.0, size=n)

        true_gamma = 0.28
        true_alpha = 0.45
        r_true = 1.0 / true_alpha

        rows = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                cost = float(rng.uniform(1.0, 10.0))
                mu = float(np.exp(-2.5 + 0.7 * np.log(o_mass[i]) + 0.8 * np.log(d_mass[j]) - true_gamma * cost))
                # NB2 draw via Gamma-Poisson mixture
                lam = rng.gamma(shape=r_true, scale=mu / r_true)
                y = float(rng.poisson(lam))
                rows.append((i, j, y, cost))

        od = SparseODTable(pd.DataFrame(rows, columns=["origin_id", "dest_id", "flow", "cost"]))
        res = NegativeBinomialGravity.fit(
            od, cost_func="exp", origin_mass=o_mass, dest_mass=d_mass
        )
        self.assertTrue(res.converged)
        self.assertAlmostEqual(res.params["gamma"], true_gamma, delta=0.04)
        self.assertAlmostEqual(res.params["alpha"], true_alpha, delta=0.10)

    def test_competing_destinations_accessibility_recovery(self) -> None:
        rng = np.random.default_rng(55)
        n = 30
        coords = rng.uniform(0.0, 50.0, size=(n, 2))
        masses = rng.uniform(100.0, 1000.0, size=n)

        o_idx, d_idx, costs = [], [], []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                o_idx.append(i)
                d_idx.append(j)
                costs.append(float(np.linalg.norm(coords[j] - coords[i])))

        o_arr = np.array(o_idx, dtype=np.int64)
        d_arr = np.array(d_idx, dtype=np.int64)
        c_arr = np.array(costs, dtype=np.float64)

        a_true = CompetingDestinationsModel.compute_accessibility(
            coords, masses, o_arr, d_arr, sigma=-1.0
        )
        true_gamma = 0.08
        true_delta = -0.65  # competition effect
        flows = np.exp(
            -1.0
            + 0.8 * np.log(masses[o_arr])
            + 0.9 * np.log(masses[d_arr])
            - true_gamma * c_arr
            + true_delta * np.log(a_true)
        )
        od = SparseODTable(
            pd.DataFrame({"origin_id": o_arr, "dest_id": d_arr, "flow": flows, "cost": c_arr})
        )
        res = CompetingDestinationsModel.fit(od, coords, masses, cost_func="exp", sigma=-1.0)
        self.assertTrue(res.converged)
        self.assertAlmostEqual(res.params["gamma"], true_gamma, places=4)
        self.assertAlmostEqual(res.params["delta"], true_delta, places=4)


class TestODFlowAnomalyDetector(unittest.TestCase):
    """Test 5: Corridor recovery on injected congestion-pricing shock."""

    def test_congestion_pricing_shock_detection_and_moran_i(self) -> None:
        # 5x5 spatial grid (25 zones): outer west (x<=1) -> CBD east (x>=3) experiences pricing drop
        coords = np.array([[x * 2.0, y * 2.0] for x in range(5) for y in range(5)], dtype=np.float64)
        n = len(coords)
        rng = np.random.default_rng(101)

        rows_obs = []
        exp_flows = []
        is_shocked_true = []

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dist = float(np.linalg.norm(coords[j] - coords[i]))
                if dist > 8.5:
                    continue
                base = float(120.0 * np.exp(-0.15 * dist))
                shock = (coords[i, 0] <= 2.0) and (coords[j, 0] >= 6.0)
                if shock:
                    obs = float(max(1.0, base * 0.35 + rng.normal(0.0, 1.5)))
                else:
                    obs = float(max(1.0, base + rng.normal(0.0, 0.5)))
                rows_obs.append((i, j, obs, dist))
                exp_flows.append(base)
                is_shocked_true.append(shock)

        od_obs = SparseODTable(
            pd.DataFrame(rows_obs, columns=["origin_id", "dest_id", "flow", "cost"])
        )
        detector = ODFlowAnomalyDetector(
            deviance_threshold=3.0, k_neighbors=4, n_permutations=99, random_seed=42
        )
        report = detector.detect(od_obs, np.array(exp_flows), zone_coords=coords)

        shock_mask = np.array(is_shocked_true, dtype=bool)
        dev = report.edge_anomalies["deviance_residual"].to_numpy()
        # Shocked corridors should have strongly negative deviance residuals and highest |deviance|
        self.assertLess(float(dev[shock_mask].mean()), -4.0)
        self.assertGreater(float(np.abs(dev[shock_mask]).mean()), float(np.abs(dev[~shock_mask]).mean()) * 5.0)
        self.assertTrue(bool(report.edge_anomalies.loc[shock_mask, "is_anomalous"].all()))
        # Positive spatial autocorrelation across adjacent shocked OD corridors
        self.assertGreater(report.global_moran_i, 0.2)
        self.assertLess(report.moran_p_value, 0.05)


class TestDiagnosticsAndDesireLines(unittest.TestCase):
    """Test 6: FlowDiagnostics identities + lazy desire-line GeoDataFrame & Arrow export."""

    def test_diagnostics_identical_flows(self) -> None:
        obs = np.array([10.0, 25.0, 50.0, 15.0, 100.0])
        costs = np.array([1.2, 2.5, 4.0, 6.5, 9.0])
        rep = FlowDiagnostics.evaluate(obs, obs.copy(), costs=costs, n_bins=3)

        self.assertAlmostEqual(rep.cpc, 1.0, places=12)
        self.assertAlmostEqual(rep.sorensen_index, 1.0, places=12)
        self.assertAlmostEqual(rep.srmse, 0.0, places=12)
        self.assertAlmostEqual(rep.jsd, 0.0, places=12)
        self.assertAlmostEqual(rep.pearson_r, 1.0, places=12)
        self.assertIsNotNone(rep.distance_decay)
        assert rep.distance_decay is not None
        self.assertAlmostEqual(float(rep.distance_decay["observed_share"].sum()), 1.0, places=10)

    def test_lazy_desire_line_export(self) -> None:
        zones = gpd.GeoDataFrame(
            {"zone_id": ["Z1", "Z2", "Z3"]},
            geometry=[Point(-118.25, 34.05), Point(-118.40, 34.07), Point(-118.15, 34.14)],
            crs="EPSG:4326",
        )
        od = SparseODTable(
            pd.DataFrame(
                {
                    "origin_id": ["Z1", "Z2", "Z3"],
                    "dest_id": ["Z2", "Z3", "Z1"],
                    "flow": [50.0, 12.0, 3.0],
                    "cost": [14.0, 24.0, 13.0],
                }
            )
        )
        gdf = od.to_desire_lines(zones, id_col="zone_id", min_flow=10.0)
        self.assertIsInstance(gdf, gpd.GeoDataFrame)
        self.assertEqual(len(gdf), 2)
        self.assertEqual(str(gdf.crs), "EPSG:4326")
        self.assertTrue(all(g.geom_type == "LineString" for g in gdf.geometry))

        tbl = od.to_desire_lines(zones, id_col="zone_id", min_flow=10.0, as_arrow=True)
        self.assertIsInstance(tbl, pa.Table)
        self.assertIn("geometry_wkb", tbl.column_names)
        self.assertIn("origin_lon", tbl.column_names)
        self.assertEqual(tbl.num_rows, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
