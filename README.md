# GRAPH REPRESENTATION FOR DISCRETE EVENT SIMULATION METAMODELING
## Winter Simulation Conference 2026

This repository contains the code used to run the experiments shared in the Winter Simulation Conference 2026 paper titled: "GRAPH REPRESENTATION FOR DISCRETE EVENT SIMULATION METAMODELING" which authors are Rebecca Pires dos Santos, Giulia Pedrielli and Yanjie Fu.

## Paper Overview
The paper uses event graphs as the representation for discrete event simulation. The picture below shows an example of an event graph representing a multiple server queue (G/G/n).

<img src="images/Multiple_server_Queue.png" alt="Multiple Server Queue" width="50%">

## Overview

The pipeline has two stages:

1. **Dataset generation** — sweep a grid of simulation configurations (arrival
   and service distributions, number of service stages, resource capacities,
   batch sizes, replications), run each as a SimPy discrete-event simulation,
   and save the resulting graph with its labels.
2. **Model training** — train a `HomoGNN` (edge-conditioned `NNConv`) to predict
   three label types and report metrics on both normalized and original scales.

## Installation

```bash
pip install -e graph_DES_metamodeling
```

Requires Python >= 3.10.

## Usage

Run the full experiment (generate the dataset, then train):

```bash
python scripts/generate_dataset.py && python scripts/run_experiment.py
```

Both scripts read `graph_DES_metamodeling/config/default.yaml`. Edit that file
to change the experiment grid, model architecture, or training settings.

## Outputs

All generated artifacts are written under `graph_DES_metamodeling/results/`:

- `results/graphs/` — saved `homo_graph_*.pt` graphs (plus zeroed-feature
  `homo_graph_dumb_*.pt` ablation variants)
- `results/traces/` — per-event simulation traces (when `save_trace: true`)
- `results/reports/` — `simulation_log.csv` and `training_log.csv`

## Prediction targets

The GNN predicts, for each graph:

- **graph-level** (`y`) — time-averaged state values (queue lengths, utilization)
- **node-level** (`y_node`) — event occurrence rates
- **edge-level** (`y_edge`) — average wait time to satisfy a scheduling condition

Models can be trained on a single target or all three jointly (`mode: all`).

## Package layout

```
graph_DES_metamodeling/
  config/        experiment configuration (default.yaml)
  data/          schema, loaders, graph generation, dataset + padding
  simulation/    SimPy DES engine and runner
  models/        HomoGNN, normalizer, training loop
scripts/
  generate_dataset.py   build the graph dataset from the config grid
  run_experiment.py     train and evaluate the GNN
tests/           pytest suite
```

## Tests

```bash
python -m pytest tests/
```

## Citation

Use the citation below when citing the paper.
```
@inproceedings{PiresdosSantosWSC2026,
  author    = {Pires dos Santos, Rebecca and Pedrielli, Giulia and Fu, Yanjie},
  title     = {GRAPH REPRESENTATION FOR DISCRETE EVENT SIMULATION METAMODELING},
  booktitle = {Proceedings of the 2026 Winter Simulation Conference},
  editor    = {Varun Ramamohan and Armin Djanatliev and Mohammad Fakhimi and Caroline Krejci and Clara Ruiz Martin and Bachar S. Onggo and Navonil Mustafee},
  year      = {2026},
  note       = {Accepted for publication. Will be presented in Glasgow, Scotland on December 6-9}
}
```
