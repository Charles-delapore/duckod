# duckod

**DuckDB 2.0 / GeoParquet 2.0 sparse Origin-Destination (OD) builder, pure-CPU sparse spatial interaction models, and dynamic OD anomaly corridor detector.**

`duckod` fills key spatial-interaction modeling gaps left by dense-matrix tools (such as `spint`) by operating strictly on sparse COO/CSR edge arrays—never allocating an $N \times N$ matrix—while pairing a streaming DuckDB 2.0 / GeoParquet 2.0 SQL compiler with a mathematically identical pure-CPU PyArrow/Pandas/NumPy/SciPy execution backend.

## Scope & Distinction from `city2graph`

`duckod` is intentionally distinct from graph neural network (GNN) preprocessing libraries such as `city2graph`:

- **`city2graph`** focuses on constructing urban heterogeneous/homogeneous graph topologies and PyTorch Geometric / DGL tensors for deep learning on street networks and urban form.
- **`duckod`** focuses on **statistical spatial interaction modeling and dynamic flow-corridor inference**—calibrating Wilson gravity models (IPF/Furness and PPML), overdispersed Negative Binomial gravity, parameter-free Radiation models, Fotheringham Competing Destinations models, and detecting statistically significant OD anomaly corridors via Poisson deviance residuals and origin-destination joint-contiguity vector Moran's $I$.

## Core Modules

1. **`duckod.builder` (`DuckODBuilder`, `SparseODTable`)**
   - `compile_duckdb_od_sql(...)`: compiles streaming DuckDB 2.0 SQL (`LOAD spatial; SET geometry_always_xy = true;`) to aggregate raw trip Parquet records into `(origin_id, dest_id, time_bin, flow, cost)` sparse OD edge tables and export `GEOPARQUET_VERSION 'V2'`.
   - `from_trips(...)`: pure-CPU PyArrow/Pandas sparse aggregator.
   - Collective mobility metrics: Shannon flow entropy, spatial Gini coefficient, directional asymmetry index, and per-node inflow/outflow balance.
   - Lazy desire-line builder `to_desire_lines(zones_gdf, min_flow=..., as_arrow=...)` producing GeoDataFrame or PyArrow WKB tables ready for zero-copy `lonboard` `ArcLayer` visualization.

2. **`duckod.models` (`SpatialInteractionSuite`, `NegativeBinomialGravity`, `RadiationModel`, `CompetingDestinationsModel`)**
   - All 4 Wilson gravity models (`unconstrained`, `production_constrained`, `attraction_constrained`, `doubly_constrained`) via sparse **IPF / Furness** and **PPML** (Poisson Pseudo-Maximum Likelihood).
   - `NegativeBinomialGravity`: overdispersed NB2 gravity model jointly estimating distance decay $\gamma$ and dispersion $\alpha$.
   - `RadiationModel`: parameter-free Simini et al. (2012) Radiation model with `scipy.spatial.cKDTree` sparse intervening-opportunity counting $s_{ij}$ and exact finite-system analytical origin-outflow conservation.
   - `CompetingDestinationsModel`: Fotheringham (1983) competing destinations gravity model computing sparse accessibility $A_{j(i)} = \sum_{k \neq i, j} m_k d_{jk}^{\sigma}$.

3. **`duckod.anomaly` (`ODFlowAnomalyDetector`)**
   - Pearson residuals, signed Poisson deviance residuals, node net-flow structural shift $z$-scores, and sparse origin-destination joint-contiguity vector Moran's $I$ (global + local) to flag statistically anomalous OD corridors (e.g., congestion pricing shocks, transit disruptions, or evacuations).

4. **`duckod.diagnostics` (`FlowDiagnostics`)**
   - Common Part of Commuters (CPC), SRMSE, Sørensen similarity index, Jensen-Shannon Divergence (JSD), and binned distance-decay summaries.

## Installation

```bash
pip install duckod
# Optional DuckDB 2.0 and lonboard extras
pip install "duckod[duckdb,viz]"
```

## Quickstart

```python
from duckod import (
    DuckODBuilder,
    FlowDiagnostics,
    ODFlowAnomalyDetector,
    RadiationModel,
    SpatialInteractionSuite,
)

# 1. Compile streaming DuckDB 2.0 -> GeoParquet 2.0 SQL
sql = DuckODBuilder.compile_duckdb_od_sql(
    input_parquet="trips.parquet",
    output_geoparquet="od_edges.parquet",
    zones_parquet="zones.parquet",
    time_col="started_at",
    time_bin="1 hour",
)

# 2. Or aggregate directly on CPU with PyArrow/Pandas
od = DuckODBuilder.from_trips(trips_df, origin_col="origin_id", dest_col="dest_id", cost_col="distance_km")
metrics = od.collective_metrics()

# 3. Calibrate doubly-constrained Wilson gravity via sparse IPF
fit = SpatialInteractionSuite.fit(od, model_type="doubly_constrained", method="ipf")
print(fit.params, fit.diagnostics.cpc, fit.diagnostics.srmse)
```

## Author & License

Maintained by `@Charles-delapore`. Released under the MIT License.
