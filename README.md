# GRAPH REPRESENTATION FOR DISCRETE EVENT SIMULATION METAMODELING
## Winter Simulation Conference 2026

This repository contains the code used to run the experiments shared in the Winter Simulation Conference 2026 paper titled: "GRAPH REPRESENTATION FOR DISCRETE EVENT SIMULATION METAMODELING" which authors are Rebecca Pires dos Santos, Giulia Pedrielli and Yanjie Fu. A link to the paper will be provided once publicaly available. 

## Paper Overview
The paper uses event graphs as the representation for discrete event simulation. The picture below shows an example of an event graph representing a multiple server queue (G/G/n).

<img src="images/Multiple_server_Queue.png" alt="Multiple Server Queue" width="40%">

These graphs are comprised of nodes that represent events or state transitions, while edges represent the scheduling or cancellation of another event that will occur after some time delay. The nodes contain state variables as their attributes, which change every time an event occurs. The edges contain time delays and event conditions as their attributes. Time delays can be fixed numbers, but are more commonly represented by statistical distributions. Each variable presented in the picture represents the following:

\begin{itemize}
	\item The Queue length ($Q$) represents the number of entities in a queue waiting to be served at any given time. Every time an arrival occurs, $Q$ increases by the arrival quantity. In addition, when a service starts, $Q$ decreases by the batch processing quantity. If the value of $Q$ is greater than the batch processing quantity, then a service can start.
    \item The Server Count ($S$) represents the number of servers available at any given time. Every time a service starts, $S$ is decreased by the number of servers needed to perform the service, and every time a service ends, $S$ is increased by the number of servers that just got freed up. A service can only start if $S$ is greater than the number of servers needed to perform the service.
    \item The Interarrival time ($Ta$) represents the time between arrivals.
    \item Service Time ($Ts$) represents the service processing time.
\end{itemize}

The event graph is encoded with the following parameters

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


\begin{table}[h!]
\centering
\caption{Node features for the single queue multiple servers event graph.\label{tab: nodes multiple server example}}
\begin{tabular}{|c|c|c|}
\hline
Node Name & $Q$ ($X1$) & $S$ ($X2$) \\ \hline
Arrivals & 1 & 0 \\ \hline
Start Service & -1 & -1 \\ \hline
End Service & 0 & 1 \\ \hline
\end{tabular}
\end{table}

\begin{table}[h!]
\centering
\caption{Edge features for the single queue multiple servers event graph.\label{tab: edges multiple server example}}
\begin{tabular}{|c|c|c|c|c|c|}
\hline
\multirow{3}{*}{Edge Name} & Distribution & Distribution & Distribution & Minimum & Minimum \\
& Name & Parameter 1 & Parameter 2 & $Q$ Value & $S$ Value \\
& ($X1$) & ($X2$) & ($X3$) & ($X4$) & ($X5$) \\ \hline
Arrival -> Arrivals & Gaussian & $\mu$ & $\sigma$ & 0 & 0 \\ \hline
Arrival -> Start Service & -1 & -1 & -1 & 0 & 1 \\ \hline
Start Service -> End Service & Exponential & $\lambda$ & -1 & 0 & 0 \\ \hline
End Service -> Start Service & -1 & -1 & -1 & 1 & 0 \\ \hline
\end{tabular}
\end{table}

\begin{table}[h!]
\centering
\caption{Graph features for the single queue multiple servers event graph.\label{tab: full graph multiple server example}}
\begin{tabular}{|c|c|c|}
\hline
$Q$ Max Capacity ($X1$) & $S$ Max Capacity ($X2$) \\ \hline
Infinite & 1 \\ \hline
\end{tabular}
\end{table}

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
