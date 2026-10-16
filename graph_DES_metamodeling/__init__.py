"""
graph_DES_metamodeling
A framework for building discrete‑event simulations and graph‑based learning pipelines.
"""

# Re‑export key public APIs so users can import them cleanly
from .data.graph_generation_homo import graph_generation_homo

from .simulation.engine import run_simulation

from .models.gnn_homo import HomoGNN

__all__ = [
    "graph_generation_homo",
    "run_simulation",
    "HomoGNN",
]