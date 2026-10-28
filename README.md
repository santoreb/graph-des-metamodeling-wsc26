# Graph Representation For Discrete Event Simulation Metamodeling
## Winter Simulation Conference 2026

This repository contains the code used to run the experiments shared in the Winter Simulation Conference 2026 paper titled: "GRAPH REPRESENTATION FOR DISCRETE EVENT SIMULATION METAMODELING" which authors are Rebecca Pires dos Santos, Giulia Pedrielli and Yanjie Fu. A link to the paper will be provided once publicly available after the conference. 

## Paper Overview
The goal of the paper is to create a methodology for developing a surrogate model to discrete event simulation. The results show that the proposed methodology reduces computational time during model inference, enables faster analysis, and maintains predictive accuracy for small systems of up to fifteen multiple server queues in series.
The paper uses event graphs as the representation for discrete event simulation. The picture below shows an example of an event graph representing a multiple server queue (G/G/n).

<img src="images/Multiple_server_Queue.png" alt="Multiple Server Queue" width="25%">

These graphs are comprised of nodes that represent events or state transitions, while edges represent the scheduling or cancellation of another event that will occur after some time delay. The nodes contain state variables as their attributes, which change every time an event occurs. The edges contain time delays and event conditions as their attributes. Time delays can be fixed numbers, but are more commonly represented by statistical distributions. Each variable presented in the picture represents the following:

- **Queue Length (`Q`)**: Represents the number of entities in a queue waiting to be served at any given time. Every time an arrival occurs, $Q$ increases by the arrival quantity. In addition, when a service starts, $Q$ decreases by the batch processing quantity. If the value of $Q$ is greater than the batch processing quantity, then a service can start.

- **Server Count (`S`)**: Represents the number of servers available at any given time. Every time a service starts, $S$ is decreased by the number of servers needed to perform the service, and every time a service ends, $S$ is increased by the number of servers that just got freed up. A service can only start if $S$ is greater than the number of servers needed to perform the service.

- **Interarrival Time (`Tₐ`)**: Represents the time between arrivals.

- **Service Time (`Tₛ`)**: Represents the service processing time.

The event graph is transformed into a knowledge graph encoded with the following parameters

<table>
  <caption>Features and response variables.</caption>
  <thead>
    <tr>
      <th align="center"></th>
      <th align="center">Features (<i>X</i>)</th>
      <th align="center">Responses (<i>y</i>)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>Nodes</b></td>
      <td align="center">States increased/decreased amount</td>
      <td align="center">Occurrences/Time (<i>EO<sub>i</sub></i>)</td>
    </tr>
    <tr>
      <td align="center" rowspan="2"><b>Edges</b></td>
      <td align="center">Processing Time Distribution and Parameters</td>
      <td align="center" rowspan="2">Average time to meet condition/Time (<i>C<sub>i</sub></i>)</td>
    </tr>
    <tr>
      <td align="center">Minimum value to meet condition</td>
    </tr>
    <tr>
      <td align="center"><b>Graph</b></td>
      <td align="center">States Maximum Capacity</td>
      <td align="center">Average states values/Time (<i>SV<sub>i</sub></i>)</td>
    </tr>
    <tr>
      <td align="center" colspan="3">for <i>i</i> &in; {1,2,...,<i>n</i>}</td>
    </tr>
    <tr>
      <td align="center" colspan="3"><i>n</i>: total simulation hours</td>
    </tr>
  </tbody>
</table>

<table>
  <caption>Node features for the single queue multiple servers event graph.</caption>
  <thead>
    <tr>
      <th>Node Name</th>
      <th>Q (X1)</th>
      <th>S (X2)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Arrivals</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <td>Start Service</td>
      <td>-1</td>
      <td>-1</td>
    </tr>
    <tr>
      <td>End Service</td>
      <td>0</td>
      <td>1</td>
    </tr>
  </tbody>
</table>

<table>
  <caption>Edge features for the single queue multiple servers event graph.</caption>
  <thead>
    <tr>
      <th>Edge Name</th>
      <th>Distribution Name (X1)</th>
      <th>Distribution Parameter 1 (X2)</th>
      <th>Distribution Parameter 2 (X3)</th>
      <th>Minimum Q Value (X4)</th>
      <th>Minimum S Value (X5)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Arrival → Arrivals</td>
      <td>Gaussian</td>
      <td>μ</td>
      <td>σ</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <td>Arrival → Start Service</td>
      <td>-1</td>
      <td>-1</td>
      <td>-1</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <td>Start Service → End Service</td>
      <td>Exponential</td>
      <td>λ</td>
      <td>-1</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <td>End Service → Start Service</td>
      <td>-1</td>
      <td>-1</td>
      <td>-1</td>
      <td>1</td>
      <td>0</td>
    </tr>
  </tbody>
</table>

<table>
  <caption>Graph features for the single queue multiple servers event graph.</caption>
  <tr>
    <th>Q Max Capacity (X1)</th>
    <th>S Max Capacity (X2)</th>
  </tr>
  <tr>
    <td>Infinite</td>
    <td>1</td>
  </tr>
</table>

<table>
  <caption>Output responses for the single queue multiple servers event graph.</caption>
  <thead>
    <tr>
      <th align="center">Prediction Head</th>
      <th align="center"><i>y</i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>Nodes</b></td>
      <td align="center"><i>EO<sub>1</sub></i>, ... , <i>EO<sub>n</sub></i></td>
    </tr>
    <tr>
      <td align="center"><b>Edges</b></td>
      <td align="center"><i>C<sub>1</sub></i>, ... , <i>C<sub>n</sub></i></td>
    </tr>
    <tr>
      <td align="center"><b>Graph</b></td>
      <td align="center"><i>SV<sub>1</sub></i>, ... , <i>SV<sub>n</sub></i></td>
    </tr>
    <tr>
      <td align="center" colspan="2">for <i>i</i> &in; {1,2,...,<i>n</i>}</td>
    </tr>
    <tr>
      <td align="center" colspan="2"><i>n</i>: total simulation hours</td>
    </tr>
  </tbody>
</table>

The experiments ran in the paper are detailed in the [default.yaml](graph_DES_metamodeling/config/default.yaml)

## Code Overview

The pipeline has two stages:

1. **Dataset generation** — sweep a grid of simulation configurations (arrival
   and service distributions, number of service stages, resource capacities,
   batch sizes, replications), run each as a SimPy discrete-event simulation,
   and save the resulting graph with its labels.
2. **Model training** — train a `HomoGNN` (edge-conditioned `NNConv`) to predict
   the three label types. For each attribute variant (`with_attributes` and the
   zeroed-feature `without_attributes` ablation) and each prediction mode, the
   model is trained over multiple independent runs and the test metrics are
   aggregated across runs. Metrics can be reported on the normalized scale, the
   original (inverse-normalized) scale, or both — controlled by the
   `reported_results` option in the config.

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
- `results/reports/` — one timestamped folder per experiment

Each run creates its own experiment folder so results are never overwritten:

```
results/reports/experiment_<YYYYMMDD_HHMM>/
  config.yaml            snapshot of the config used for the run
  simulation_log.csv     one row per generated graph with its parameters
  training_log.csv       per-run test metrics (variant x mode x run x prediction)
  training_summary.csv   aggregated metrics (Avg / Std Error / Min / Max) for the
                         original-scale, "all"-mode results
  models/
    <variant>/<mode>/    best-by-MSE/MAE/SMAPE model checkpoints (.pth)
```

`generate_dataset.py` creates the experiment folder and writes the simulation
log and config snapshot; `run_experiment.py` writes the training log, summary,
and trained models into the same folder.

## Prediction targets

The GNN predicts, for each graph:

- **graph-level** (`y`) — time-averaged state values (queue lengths, utilization)
- **node-level** (`y_node`) — event occurrence rates
- **edge-level** (`y_edge`) — average wait time to satisfy a scheduling condition

Each target can be trained on its own (`node`, `edge`, or `graph`) or all three
jointly (`all`), selected via the `prediction_modes` list in the config.

## Package layout

```
graph_DES_metamodeling/
  config/              experiment configuration (default.yaml)
  data/                schema, loaders, graph generation, dataset + padding
  simulation/          SimPy DES engine and runner
  models/              HomoGNN, normalizer, training loop
  utils_experiment.py  timestamped experiment-folder helpers
scripts/
  generate_dataset.py  build the graph dataset from the config grid
  run_experiment.py    train and evaluate the GNN
tests/                 pytest suite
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
