"""duckod: Sparse Origin-Destination modeling, DuckDB 2.0 SQL compilation, and anomaly corridors."""

from duckod.anomaly import AnomalyReport, ODFlowAnomalyDetector
from duckod.builder import CollectiveMobilityMetrics, DuckODBuilder, SparseODTable
from duckod.diagnostics import DiagnosticsReport, FlowDiagnostics
from duckod.models import (
    CompetingDestinationsModel,
    ModelFitResult,
    NegativeBinomialGravity,
    RadiationModel,
    SpatialInteractionSuite,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AnomalyReport",
    "CollectiveMobilityMetrics",
    "CompetingDestinationsModel",
    "DiagnosticsReport",
    "DuckODBuilder",
    "FlowDiagnostics",
    "ModelFitResult",
    "NegativeBinomialGravity",
    "ODFlowAnomalyDetector",
    "RadiationModel",
    "SparseODTable",
    "SpatialInteractionSuite",
]
