# Multi-Agent Flood Mitigation

CS3081 Artificial Intelligence, Effat College of Engineering, Fall 2026
Instructor: Dr Naila Marir
Section: 2

## Links

- GitHub: https://github.com/anoshakanwalt/flood-mitigation-multi-agent
- Video: https://drive.google.com/file/d/1vypaqUcOebADScPWj1JKvgRtgy0-mrNS/view?usp=sharing

## About the project

A multi-agent system that simulates flood mitigation for a flash-flood-prone
city modeled on Jeddah. Independent agents monitor rainfall under noisy
sensors, route drainage, and manage storage-basin capacity to reduce flooded
area while keeping one critical route — the Hospital Access Road — safe. The
agents use Bayesian inference (rainfall belief updating), A* search
(risk-weighted drainage routing), and rule-based coordination — no machine
learning or deep learning is used anywhere in this project.

## How to install

```bash
pip install -r requirements.txt
```

The core agents and simulation use only the Python standard library.
`matplotlib` is only needed to regenerate the result charts
(`make_charts.py`) — not to run or evaluate the agents themselves. Tested
with Python 3.9+.

## How to run the demo

```bash
python3 simulation.py
```

You should see: a tick-by-tick printout of a 35 mm/h, 20-tick storm with a
road closure at tick 8 — each zone's rainfall belief updating despite noisy,
sometimes-missing sensor readings, the Route/Drainage agent rerouting around
the closure the same tick it happens, and a final summary table of every
zone's water level, status, replan success rate, and whether the Hospital
Access Road ever flooded.

For the full evaluation behind the report's numbers (MAS vs. baseline at
10/30/60 mm/h, 30 trials each, plus a randomized fault-injection test), run:

```bash
python3 evaluation.py
```

Each agent file can also be run on its own (`python3 route_agent.py`, etc.)
for a small standalone demo of just that agent.

## Libraries

- Standard library only for the agents and simulation (`math`, `random`,
  `heapq`, `collections`, `contextlib`, `io`, `statistics`, `copy`, `time`)
- `matplotlib` — only for regenerating the result charts in `make_charts.py`

All listed in `requirements.txt`.

## Team

| Name | Student ID | What she or he did |
|---|---|---|
| Anosha Kanwal | S24109479 | Part of the code, report, poster, architecture diagram |
| Amira Atiah | S24109222 | Part of the code, video, literature review |
| Ward Shakir | S24109277 | Part of the code, project description, presentation |

---

## Architecture: 5 agents, 3 AI techniques, one shared environment

All agents read from and write to the shared city model in `environment.py`
(10 zones, a drainage graph, water levels, closures). No machine learning is
used anywhere in this project — every agent uses one of three classical AI
techniques, matching the course's and the report's chosen scope.

| Agent | File | Technique | What it does |
|---|---|---|---|
| Rainfall Monitoring | `rainfall_agent.py` | Bayesian inference (Gaussian conjugate update) | Maintains a per-zone posterior belief about rainfall intensity from noisy, sometimes-missing sensor readings. |
| Route / Drainage | `route_agent.py` | A* search | Finds the lowest-risk open path from any zone to an accepting storage basin; replans when a road closes or a basin stops accepting inflow. |
| Water Collection | `water_collection_agent.py` | Rule-based | Hard admission gate: a basin at/above 90% full refuses further inflow this tick. |
| Storage Management | `storage_agent.py` | Rule-based (+ reads the Bayesian forecast) | Proactively redirects a feeder zone away from a basin at/above 75% full (60% if that basin's feeders are forecast to see heavy rain), via a real A*-verified path. |
| Emergency Response | `emergency_response_agent.py` | Rule-based | Triggered only when a zone has no admissible route left (`environment.FLOODED_ZONES`); ranks flooded zones by criticality, with the hospital access road always first. |

Per-tick pipeline (see `simulation.py` / `evaluation.py`):
Water Collection → Rainfall Monitoring → Route/Drainage replanning →
baseline drainage → overflow propagation → Storage Management →
Emergency Response.

`environment.drain_zones()` is the network's normal throughput: each
tick, every zone sends 30% of its *current* water level downstream
along its open route, before anything is checked against capacity.
Earlier, water only ever left a zone once that zone was already
completely full, which isn't how a real storm-drain network behaves
and was the main reason runoff-capture numbers were unrealistically
low (see Results).

## Results (from `evaluation.py`, 30 trials per scenario)

| Scenario | Baseline flooded | MAS flooded | Flood reduction | Runoff captured (MAS) | Storage utilisation (MAS) | Basin overflow rate (MAS) | Objective 1 | Objective 2 |
|---|---|---|---|---|---|---|---|---|
| 10 mm/h | 0.00 | 0.00 | 0.0% | 82.6% | 42.4% | 0.0% | N/A (baseline doesn't flood) | MET |
| 30 mm/h | 3.00 | 0.77 | 74.4% | 64.2% | 98.8% | 70.0% | MET | NOT MET (overflow rate) |
| 60 mm/h | 3.00 | 3.00 | 0.0% | 32.5% | 100.0% | 100.0% | NOT MET | NOT MET |

(Objective 1 = Report 1's "≥30% flood reduction in every scenario where the
baseline floods"; Objective 2 = "≥60% runoff captured, with no basin
overflowing in more than 10% of runs.")

- Hospital Access Road (Zone B) was never the first zone to flood in any
  MAS trial, at any intensity.
- Route/Drainage replan success rate: 100% at 10 mm/h, dropping at higher
  intensities as both basins approach saturation and genuinely have nowhere
  left to accept water -- a capacity limit, not a search failure.
- Adaptation evaluation (30 runs, 1–3 random drainage closures per run, 20%
  sensor dropout, σ=5 mm/h noise): **88.5%** of closures were resolved with
  a working reroute within 5 ticks.
- Bayesian posterior MAE vs. raw sensor MAE: 52–57% lower error at
  10/30 mm/h, narrowing to ~21% at 60 mm/h as the signal itself gets noisier
  relative to the (fixed) sensor noise model.

**Honest findings, not adjusted to look better:**
- Objective 2 (≥60% runoff captured, ≤10% of runs with a basin overflow) is
  only fully met at 10 mm/h. At 30 mm/h capture itself clears 60%, but
  basins overflow in 70% of runs; at 60 mm/h neither half of the objective
  is met. Total basin capacity (650) is simply smaller than sustained
  60 mm/h runoff over a 20-tick storm -- a capacity-sizing limit, not an
  agent-coordination one.
- The adaptation evaluation's 88.5% falls just short of Report 1's ≥90%
  objective.
- At 60 mm/h, MAS does not reduce the *number* of flooded zones (3.00 vs.
  3.00) -- but it changes *which* zones flood. Baseline leaves the Hospital
  Access Road permanently flooded (its water is simply stranded once the
  direct route closes, so it never reaches a basin at all) alongside both
  basins overflowing. MAS instead keeps the hospital road safe the entire
  run by successfully rerouting its water into the shared basin system --
  which then has to absorb that extra volume, and floods the low-criticality
  Coastal Park zone instead. In other words: once total demand exceeds
  total storage capacity, coordination can't shrink the flood count, but it
  reliably trades a high-criticality flood for a low-criticality one. That
  is a real, meaningful result in its own right, distinct from (and more
  defensible than) a flat "MAS always floods fewer zones" claim.
- The 74.4% flood-reduction figure at 30 mm/h is still substantially driven
  by the one scripted road closure built into that scenario, not a general
  claim that MAS always reduces flooding -- see the adaptation evaluation
  above for the broader, randomized picture.

## Known deviations from the original report drafts

- **Tick count**: kept at 20 ticks rather than the originally stated 120.
  Each tick represents 10 simulated minutes, so 20 ticks is a ~3.3-hour
  storm — a realistic single flash-flood event. 120 ticks would be a
  20-hour storm that saturates both basins regardless of how well the
  agents coordinate, which would not meaningfully test anything.
- **Trial count**: standardized to 30 runs for every objective (Report 1
  originally mixed 30 and 50 across different objectives).
- **Route cost**: A* now uses a risk-weighted edge cost (`w(e) = 1 + 0.05 ×
  max(0, water_level − 0.8 × capacity)` on the destination zone), not a
  uniform hop count, matching Report 3's intended non-uniform-cost
  methodology.
