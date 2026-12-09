# Multi-Agent Flood Mitigation System

Classical AI agents that sense, reroute, and store rainwater in real time during flash floods — a CS3081 (Artificial Intelligence) course project at Effat University.

**Team:** Anosha Kanwal, Amira Atiah, Ward Shakir
**Supervisor:** Dr. Naila Marir

## What this is

Jeddah is highly flood-vulnerable: a record 179mm of rain fell in six hours in 2022, after floods in 2009 and 2011 killed over 100 people. Fixed drainage plans can't adapt when sensors fail or roads block mid-storm.

This project simulates a city's drainage network under a storm and coordinates three classical AI agents to keep critical infrastructure (like a hospital access road) from flooding — without machine learning, and in a way that stays explainable:

- **Rainfall Monitoring Agent** — Bayesian sensor fusion over noisy, dropout-prone rainfall sensors.
- **Route/Drainage Agent** — A* pathfinding that reroutes water flow around blocked or closed drainage routes in real time.
- **Storage Management Agent** — rule-based rebalancing of storage basins, including emergency rerouting when a basin nears capacity.

An `evaluation.py` harness runs matched-seed trials comparing this multi-agent system (MAS) against a fixed-route baseline, across multiple storm intensities.

## Results (reproduced by running the code)

At 30 mm/h, with the Hospital Access Road's direct route closed mid-storm, averaged over 15 matched-seed trials:

| Metric | Baseline | Multi-Agent System |
|---|---|---|
| Avg. flooded zones | 1.00 | 0.00 |
| Runoff captured | 24.6% | 28.7% |
| Replan success rate | n/a | 100% |

Bayesian sensor fusion also cuts rainfall-estimation error by ~52% vs. raw noisy sensor readings (posterior MAE 1.93 mm/h vs. raw MAE 3.99 mm/h).

These are the same numbers reported on the project poster.

## Running it

Requires only the Python standard library (no third-party packages).

```bash
# Watch rainfall + storage coordination unfold tick-by-tick
python simulation.py

# Reproduce the evaluation table above across three storm intensities
python evaluation.py
```

## Files

| File | Role |
|---|---|
| `environment.py` | City model: zones, drainage graph, storage basins, overflow propagation |
| `rainfall_agent.py` | Bayesian rainfall-monitoring agent |
| `route_agent.py` | A*-based route/drainage agent |
| `storage_agent.py` | Rule-based storage management & emergency-response agent |
| `evaluation.py` | Baseline-vs-MAS comparison harness used for the results above |
| `simulation.py` | Simple tick-by-tick demo run |

## Status

This is a course project prototype built on a simulated city, not production infrastructure. Current limitations and planned next steps:

- Rainfall and water-level readings are simulated, not from real IoT sensors.
- Not yet validated against a real district's drainage data.
- Does not yet model what stored water would be used for afterward (irrigation, non-potable reuse).
