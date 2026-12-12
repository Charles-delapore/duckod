"""Pure-CPU micro-benchmark for duckod v0.1.0 (500k trips -> sparse OD -> IPF & Radiation)."""

from __future__ import annotations

import argparse
import time
import tracemalloc

import numpy as np
import pandas as pd

from duckod import DuckODBuilder, RadiationModel, SpatialInteractionSuite


def run_benchmark(n_trips: int = 500_000, n_zones: int = 300, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 100.0, size=(n_zones, 2))
    masses = rng.uniform(500.0, 15_000.0, size=n_zones)
    zone_ids = np.arange(n_zones, dtype=np.int32)

    # Generate 500k synthetic trips with realistic sparse distance-biased OD structure
    t_gen0 = time.perf_counter()
    origins = rng.integers(0, n_zones, size=n_trips, dtype=np.int32)
    # Biased local-neighborhood destination sampling for realistic sparse OD graph
    offsets = rng.integers(1, min(35, n_zones), size=n_trips, dtype=np.int32)
    dests = (origins + offsets) % n_zones
    costs = np.linalg.norm(coords[dests] - coords[origins], axis=1).astype(np.float32)
    trips_df = pd.DataFrame(
        {"origin_id": origins, "dest_id": dests, "distance_km": costs}
    )
    t_gen = time.perf_counter() - t_gen0

    tracemalloc.start()

    # Stage 1: Pure-CPU sparse OD aggregation
    t0 = time.perf_counter()
    od = DuckODBuilder.from_trips(trips_df, origin_col="origin_id", dest_col="dest_id", cost_col="distance_km")
    t_agg = time.perf_counter() - t0
    _, peak_agg = tracemalloc.get_traced_memory()

    # Stage 2: Collective mobility metrics
    t1 = time.perf_counter()
    metrics = od.collective_metrics()
    t_metrics = time.perf_counter() - t1

    # Stage 3: Doubly-constrained Wilson IPF calibration (sparse COO/CSR)
    t2 = time.perf_counter()
    ipf_res = SpatialInteractionSuite.fit(
        od,
        model_type="doubly_constrained",
        method="ipf",
        cost_func="exp",
        beta=0.05,
        tol=1e-10,
    )
    t_ipf = time.perf_counter() - t2
    _, peak_ipf = tracemalloc.get_traced_memory()

    # Stage 4: Parameter-free Radiation model via cKDTree
    t3 = time.perf_counter()
    rad = RadiationModel(coords, masses, zone_ids=zone_ids)
    rad_res = rad.fit_predict_table(od, normalize="empirical")
    t_rad = time.perf_counter() - t3
    _, peak_total = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    o_obs = od.origin_totals()
    o_pred = np.bincount(od.origin_codes, weights=ipf_res.predicted_flows, minlength=od.n_origins)
    ipf_o_err = float(np.max(np.abs(o_pred - o_obs) / np.maximum(o_obs, 1.0)))

    print("=== duckod v0.1.0 Pure-CPU Sparse OD Benchmark ===")
    print(f"Trips generated        : {n_trips:,} rows across {n_zones} zones ({t_gen:.3f} s)")
    print(f"Active sparse OD edges : {od.n_edges:,} (density = {od.n_edges / (n_zones * n_zones):.2%})")
    print(f"1. Sparse aggregation  : {t_agg:.3f} s | peak mem = {peak_agg / (1024**2):.2f} MiB")
    print(
        f"2. Mobility metrics    : {t_metrics:.3f} s | H = {metrics.shannon_entropy:.3f}, "
        f"Gini = {metrics.spatial_gini:.3f}, Asym = {metrics.directional_asymmetry:.3f}"
    )
    print(
        f"3. Doubly-const. IPF   : {t_ipf:.3f} s ({ipf_res.n_iter} iters, conv={ipf_res.converged}, "
        f"max_o_rel_err={ipf_o_err:.2e}) | peak mem = {peak_ipf / (1024**2):.2f} MiB"
    )
    print(
        f"4. Radiation (cKDTree) : {t_rad:.3f} s (CPC={rad_res.diagnostics.cpc:.4f}) "
        f"| overall peak mem = {peak_total / (1024**2):.2f} MiB"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark duckod pure-CPU sparse OD pipeline.")
    parser.add_argument("--n-trips", type=int, default=500_000)
    parser.add_argument("--n-zones", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(n_trips=args.n_trips, n_zones=args.n_zones, seed=args.seed)
