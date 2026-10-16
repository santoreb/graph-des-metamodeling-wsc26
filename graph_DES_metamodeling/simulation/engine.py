"""
DES simulation engine for homogeneous graph metamodeling.

This module contains everything needed to run a simulation:

    sample_delay()    — sample a delay from a named distribution
    EventGraph        — SimPy-based engine that executes events and records labels
    run_simulation()  — build the environment, run the engine, return averaged labels

Public API
----------
    from graph_DES_metamodeling.simulation.engine import EventGraph, run_simulation
"""

import random as _random

import simpy
import numpy as np
from pandas import DataFrame


# ------------------------------------------------------------------
# Delay sampling
# ------------------------------------------------------------------

def sample_delay(distribution_name: str, p1: float, p2: float, p3: float) -> float:
    """
    Sample a delay from a named distribution.

    Supported distributions and their parameters
    --------------------------------------------
    gauss(mean, std)          — Gaussian / normal distribution.
                                p1 = mean, p2 = std.
    expovariate(rate)         — Exponential distribution parameterised by
                                rate (lambda = 1/mean).  p1 = rate.
    uniform(low, high)        — Uniform distribution.  p1 = low, p2 = high.
    triangular(low, high, mode)— Triangular distribution.
                                p1 = low, p2 = high, p3 = mode.
    normalvariate(mean, std)  — Alias for gauss.
    lognormvariate(mean, std) — Log-normal distribution.
                                p1 = mean of log, p2 = std of log.
    weibullvariate(alpha, beta)— Weibull distribution.
                                p1 = alpha (scale), p2 = beta (shape).

    Parameters
    ----------
    distribution_name : str
    p1, p2, p3 : float
        Distribution parameters.  Unused parameters are ignored.

    Returns
    -------
    float
    """
    if distribution_name == "gauss":
        return _random.gauss(p1, p2)
    elif distribution_name == "expovariate":
        return _random.expovariate(p1)
    elif distribution_name == "uniform":
        return _random.uniform(p1, p2)
    elif distribution_name == "triangular":
        return _random.triangular(p1, p2, p3)
    elif distribution_name == "lognormvariate":
        return _random.lognormvariate(p1, p2)
    elif distribution_name == "weibullvariate":
        return _random.weibullvariate(p1, p2)
    else:
        raise ValueError(
            f"Unknown distribution: {distribution_name!r}. "
            "Supported: 'gauss', 'expovariate', 'uniform', 'triangular', "
            "'normalvariate', 'lognormvariate', 'weibullvariate'."
        )


# ------------------------------------------------------------------
# Helper
# ------------------------------------------------------------------

def _hcat_zeros(t, n_cols: int, dtype) -> "torch.Tensor":
    """Append ``n_cols`` zero columns to tensor ``t`` along dim=1."""
    import torch
    extra = torch.zeros(t.shape[0], n_cols, dtype=dtype)
    return torch.cat([t, extra], dim=1)


# ------------------------------------------------------------------
# DES engine
# ------------------------------------------------------------------

class EventGraph:
    """
    SimPy-based discrete event simulation engine.

    Executes events defined in ``sim_graph`` and records statistics into
    the ``homodata`` torch_geometric Data object:

    - ``homodata.y``        graph-level: time-averaged state values
    - ``homodata.y_node``   node-level:  event occurrence rates
    - ``homodata.y_edge``   edge-level:  average wait times for conditions

    Condition handling is fully event-driven (no polling):
    - Resources use SimPy's built-in ``resource.request()`` blocking.
    - Queues use a per-queue waiter list; arriving entities call
      ``event.succeed()`` to unblock waiting processes immediately.

    Parameters
    ----------
    env : simpy.Environment
    homodata : torch_geometric.data.Data
    sim_graph : pd.DataFrame
    sim_graph_states : pd.DataFrame
    distributions_df : pd.DataFrame
    warmup : float
        Simulation time before statistics collection begins.
    stats_summary : float
        Time-bin width for state recording.  State values are accumulated
        into slots of this width: ``slot = int(env.now // stats_summary)``.
        The final label is the average across all slots.
        Matches the original paper value of 60 (one slot per hour).
    """

    def __init__(
        self,
        env: simpy.Environment,
        homodata,
        sim_graph: DataFrame,
        sim_graph_states: DataFrame,
        distributions_df: DataFrame,
        warmup: float = 0.0,
        stats_summary: float = 60.0,
    ):
        self.env = env
        self.homodata = homodata
        self.warmup = warmup
        self.stats_summary = stats_summary

        # Build lookup table: event_name → row
        self.event_rows = {row.event: row for row in sim_graph.itertuples()}

        # Integer queue counters keyed by state name
        self.queues: dict[str, int] = {
            row.state: 0
            for row in sim_graph_states.itertuples()
            if row.type == "queue"
        }

        # SimPy Resource objects keyed by state name
        self.resources: dict[str, simpy.Resource] = {
            row.state: simpy.Resource(env, capacity=int(row.capacity))
            for row in sim_graph_states.itertuples()
            if row.type == "resource"
        }

        # Per-queue waiter list: each entry is (simpy.Event, needed_count).
        # When a queue is incremented, _notify_queue_waiters() wakes the
        # oldest waiter whose threshold is now met — no polling needed.
        self._queue_waiters: dict[str, list] = {
            name: [] for name in self.queues
        }

        # Capacity reserved for already-woken waiters that have not yet
        # resumed to perform their own decrement.  Prevents the notifier
        # from waking two waiters for the same queued entities.
        self._queue_reserved: dict[str, int] = {
            name: 0 for name in self.queues
        }

        # Acquired resource requests that are still held (waiting for release
        # in a later event, e.g. start_service holds → end_service releases).
        self._pending_requests: dict[str, list] = {
            name: [] for name in self.resources
        }

        # Event trace: one record per event firing (time, event, queue/resource
        # snapshot).  Populated only when tracing is enabled via run_simulation().
        self.trace_enabled: bool = False
        self.trace: list[dict] = []

    # ------------------------------------------------------------------
    # Event executor / dispatcher
    # ------------------------------------------------------------------

    def dispatch(self, event_name: str):
        """
        Execute the named event as a SimPy process generator.

        This is the single entry point for running any event: the first
        event is started from ``run_simulation``, and each event schedules
        its successors by calling ``dispatch`` again.
        """
        row = self.event_rows[event_name]

        # ----------------------------------------------------------
        # 1. Wait for condition (if any) and record wait time
        #
        # The condition belongs to THIS event — it must wait until
        # queue thresholds and resource slots are available before
        # the event can proceed.
        # ----------------------------------------------------------
        wait_start = self.env.now
        if row.schedule_condition is not None:
            yield from self._wait_for_condition(row)

        wait_duration = self.env.now - wait_start

        # Record edge-level label: average wait time per (src → dst) edge
        if row.schedule_condition is not None and self.env.now >= self.warmup:
            src_idx = np.where(self.homodata.events_names == row.event)[0]
            sched = (
                row.schedule_event
                if isinstance(row.schedule_event, list)
                else [row.schedule_event]
            )
            for next_event in sched:
                if next_event is None:
                    continue
                dst_idx = np.where(self.homodata.events_names == next_event)[0]
                if len(src_idx) == 0 or len(dst_idx) == 0:
                    continue
                ei = self.homodata.edge_index
                mask = (ei[0] == src_idx[0]) & (ei[1] == dst_idx[0])
                for ep in mask.nonzero(as_tuple=False).squeeze(-1):
                    self.homodata.y_edge[ep, 0] += wait_duration
                    self.homodata.y_edge_count[ep, 0] += 1

        # ----------------------------------------------------------
        # 2. Apply decreases
        #
        # For conditioned events (e.g. start_service), both the queue
        # decrement AND resource acquisition already happened inside
        # _wait_for_condition, which also recorded the state.  So here we
        # only handle decreases for UN-conditioned events.
        # ----------------------------------------------------------
        if row.decrease is not None and row.schedule_condition is None:
            decreases = row.decrease if isinstance(row.decrease, list) else [row.decrease]
            amounts = row.decrease_by if isinstance(row.decrease_by, list) else [row.decrease_by]
            for state, amount in zip(decreases, amounts):
                if state in self.queues:
                    self.queues[state] -= int(amount)
                    self._record_state(state)

        # ----------------------------------------------------------
        # 3. Apply increases (release resources / grow queues)
        # ----------------------------------------------------------
        if row.increase is not None:
            increases = row.increase if isinstance(row.increase, list) else [row.increase]
            amounts_inc = row.increase_by if isinstance(row.increase_by, list) else [row.increase_by]
            for state, amount in zip(increases, amounts_inc):
                amount = int(amount)
                if state in self.queues:
                    self.queues[state] += amount
                    self._notify_queue_waiters(state)
                    self._record_state(state)
                elif state in self.resources:
                    # Release the oldest held requests for this resource
                    reqs_to_release = self._pending_requests[state][:amount]
                    self._pending_requests[state] = self._pending_requests[state][amount:]
                    for req in reqs_to_release:
                        self.resources[state].release(req)
                    self._record_state(state)

        # ----------------------------------------------------------
        # 4. Record node-level label (event occurrence count)
        # ----------------------------------------------------------
        if self.env.now >= self.warmup:
            event_idx = np.where(self.homodata.events_names == row.event)[0]
            if len(event_idx) > 0:
                self.homodata.y_node[event_idx[0], 0] += 1
                self.homodata.y_node_count[event_idx[0], 0] += 1

        # Record a trace entry for this event firing (if tracing enabled).
        # Captures the simulation time, the event name, whether it is past
        # warmup, and a snapshot of every queue and resource.
        if self.trace_enabled:
            record = {
                "time": float(self.env.now),
                "event": row.event,
                "past_warmup": self.env.now >= self.warmup,
            }
            for q_name, q_val in self.queues.items():
                record[f"queue:{q_name}"] = q_val
            for r_name, r_obj in self.resources.items():
                record[f"resource_in_use:{r_name}"] = r_obj.count
            self.trace.append(record)

        # ----------------------------------------------------------
        # 5. Yield delay (paces when the next events are dispatched)
        # ----------------------------------------------------------
        if row.schedule_delay_distribution is not None:
            dist = row.schedule_delay_distribution
            p1 = row.schedule_delay_param_1
            p2 = row.schedule_delay_param_2
            p3 = row.schedule_delay_param_3
            # If stored as a list, take the first non-None entry
            if isinstance(dist, list):
                dist_resolved = None
                for d, a, b, c in zip(dist, p1, p2, p3):
                    if d is not None:
                        dist_resolved, p1, p2, p3 = d, a, b, c
                        break
                dist = dist_resolved
            if dist is not None:
                delay = max(sample_delay(dist, p1, p2, p3), 0.0)
                yield self.env.timeout(delay)

        # ----------------------------------------------------------
        # 6. Schedule successor events
        # ----------------------------------------------------------
        next_events = (
            row.schedule_event
            if isinstance(row.schedule_event, list)
            else [row.schedule_event]
        )
        for next_event in next_events:
            if next_event is not None:
                self.env.process(self.dispatch(next_event))

    # ------------------------------------------------------------------
    # Event-driven condition waiting (no polling)
    # ------------------------------------------------------------------

    def _wait_for_condition(self, row):
        """
        Block until all condition states are satisfied.

        Resources: yield resource.request() — SimPy unblocks automatically
                   when a slot becomes free.

        Queues:    register a waiter event; _notify_queue_waiters() calls
                   event.succeed() the moment the queue reaches the threshold.
                   This mirrors the original event.succeed() / yield pattern.
        """
        states = (
            row.schedule_condition_states
            if isinstance(row.schedule_condition_states, list)
            else [row.schedule_condition_states]
        )
        mins = (
            row.schedule_condition_state_min_values
            if isinstance(row.schedule_condition_state_min_values, list)
            else [row.schedule_condition_state_min_values]
        )
        pairs = [
            (s, int(m))
            for s, m in zip(states, mins)
            if s is not None and m is not None
        ]

        # IMPORTANT: acquire resources BEFORE draining queues.
        #
        # An entity must remain counted in its queue until a server is
        # genuinely free to serve it.  If we drained the queue first and
        # then blocked on a busy server, the queue would read artificially
        # low while entities are in fact still waiting — understating the
        # true backlog under load.  Processing resources first means the
        # queue stays elevated for the entire time the server is busy,
        # matching the original simulation's queue-length semantics.
        resource_pairs = [(s, n) for s, n in pairs if s in self.resources]
        queue_pairs    = [(s, n) for s, n in pairs if s in self.queues]

        # 1. Block until all required server slots are available
        for state, needed in resource_pairs:
            reqs = [self.resources[state].request() for _ in range(needed)]
            for req in reqs:
                yield req
            # Hold onto the requests so the release step can find them
            self._pending_requests[state].extend(reqs)

        # 2. Now that a server is secured, consume from the queue(s)
        for state, needed in queue_pairs:
            available = self.queues[state] - self._queue_reserved[state]
            if available >= needed:
                # Entities already present — consume immediately
                self.queues[state] -= needed
                self._record_state(state)
            else:
                # Not enough yet — park a waiter.  _notify_queue_waiters()
                # reserves capacity and calls succeed(); the decrement +
                # recording happen HERE when this process resumes, so they
                # are correctly attributed to this (start_service) event.
                waiter = self.env.event()
                self._queue_waiters[state].append((waiter, needed))
                yield waiter
                self.queues[state] -= needed
                self._queue_reserved[state] -= needed
                self._record_state(state)

    # ------------------------------------------------------------------
    # Queue waiter notification (called after every queue increment)
    # ------------------------------------------------------------------

    def _notify_queue_waiters(self, state: str):
        """
        After a queue increment, wake any waiters whose threshold can now
        be satisfied.

        This method only RESERVES capacity and fires ``event.succeed()`` — it
        does NOT decrement the live queue counter.  The actual decrement and
        state recording happen inside the woken process when it resumes, so
        each state change is attributed to the correct event in the trace
        (e.g. a start_service's queue decrement is logged under start_service,
        not under the end_service that happened to trigger the notification).
        """
        while self._queue_waiters[state]:
            waiter_event, needed = self._queue_waiters[state][0]
            available = self.queues[state] - self._queue_reserved[state]
            if available >= needed:
                self._queue_reserved[state] += needed
                self._queue_waiters[state].pop(0)
                waiter_event.succeed()
            else:
                break

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _get_state_value(self, state: str) -> float:
        """Return the current value of a queue or available resource slots."""
        if state in self.queues:
            return self.queues[state]
        if state in self.resources:
            return self.resources[state].capacity - self.resources[state].count
        return 0.0

    def _record_state(self, state: str):
        """
        Record the current state value into homodata.y using time-binned slots.

        Each slot covers ``stats_summary`` time units:
            slot = int(env.now // stats_summary)

        This matches the original paper's semantics: values within the same
        time window are accumulated and later averaged, producing the mean
        state value per time bin (e.g. average queue length per hour).
        Only recorded after warmup.
        """
        if self.env.now < self.warmup:
            return
        state_idx = np.where(self.homodata.states_names == state)[0]
        if len(state_idx) == 0:
            return
        slot = int(self.env.now // self.stats_summary)
        col = len(self.homodata.states_names) * slot + state_idx[0]
        # Grow y and y_count tensors dynamically if this slot is new
        if col >= self.homodata.y.shape[1]:
            extra = self.homodata.y.shape[1]
            pad = col - extra + 1
            self.homodata.y = _hcat_zeros(self.homodata.y, pad, dtype=self.homodata.y.dtype)
            self.homodata.y_count = _hcat_zeros(self.homodata.y_count, pad, dtype=self.homodata.y_count.dtype)
        self.homodata.y[0, col] += self._get_state_value(state)
        self.homodata.y_count[0, col] += 1


# ------------------------------------------------------------------
# Simulation runner
# ------------------------------------------------------------------

def run_simulation(
    homodata,
    sim_graph: DataFrame,
    sim_graph_states: DataFrame,
    distributions_df: DataFrame,
    warmup: float,
    runtime: float,
    stats_summary: float = 60.0,
    trace_path: str | None = None,
):
    """
    Run a DES simulation and return ``homodata`` populated with averaged labels.

    Parameters
    ----------
    homodata : torch_geometric.data.Data
        Graph structure built by ``graph_generation_homo``.
    sim_graph : pd.DataFrame
    sim_graph_states : pd.DataFrame
    distributions_df : pd.DataFrame
    warmup : float
        Simulation time before statistics collection begins.
    runtime : float
        Observation period after warmup.
    stats_summary : float
        Time-bin width for state recording (default 60, matching the paper).
        State values are bucketed into windows of this width; the final
        label is the average across all windows.
    trace_path : str or None
        If provided, an event-by-event trace is recorded and written as a
        CSV to this path.  The trace has one row per event firing with the
        simulation time, event name, warmup flag, and a snapshot of every
        queue length and resource usage.  If None (default), no trace is
        recorded (zero overhead).

    Returns
    -------
    torch_geometric.data.Data
        Same object as ``homodata``, with ``.y``, ``.y_node``, ``.y_edge``
        populated with time-averaged values.  Count tensors are removed
        after averaging since they are no longer needed.
    """
    env = simpy.Environment()
    sim = EventGraph(
        env, homodata, sim_graph, sim_graph_states, distributions_df,
        warmup=warmup, stats_summary=stats_summary,
    )
    sim.trace_enabled = trace_path is not None

    first_event = sim_graph["event"].iloc[0]
    env.process(sim.dispatch(first_event))
    env.run(until=warmup + runtime)

    # Write the event trace if requested
    if trace_path is not None:
        import pandas as pd
        import os as _os
        trace_dir = _os.path.dirname(trace_path)
        if trace_dir:
            _os.makedirs(trace_dir, exist_ok=True)
        pd.DataFrame(sim.trace).to_csv(trace_path, index=False)

    # Divide accumulated sums by counts to get time-averaged values
    mask = homodata.y_count != 0
    homodata.y[mask] = homodata.y[mask] / homodata.y_count[mask]

    mask = homodata.y_node_count != 0
    homodata.y_node[mask] = homodata.y_node[mask] / homodata.y_node_count[mask]

    mask = homodata.y_edge_count != 0
    homodata.y_edge[mask] = homodata.y_edge[mask] / homodata.y_edge_count[mask]

    # Count tensors have served their purpose — strip before saving to disk
    del homodata.y_count
    del homodata.y_node_count
    del homodata.y_edge_count

    return homodata
