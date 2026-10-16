# Event Graph Simulation

A reproducible framework for generating discrete-event simulations and training
graph neural networks on the resulting event/state graphs.

## Features
- Heterogeneous and homogeneous graph generation
- SimPy-based event simulation engine
- GNN models (HANConv, HeteroConv, GATConv)
- Config-driven experiments
- Pytest-based test suite
- Reproducible scripts for training and simulation

## Installation
pip install -e

## Running an experiment
python scripts/run_experiment.py --config config/default.yaml

