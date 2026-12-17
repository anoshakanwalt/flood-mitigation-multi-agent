"""
make_charts.py -- generates the two PNGs used in the slides/video:

  flood_results_chart.png  -- single representative trial at 30 mm/h:
                               the Hospital Access Road's water level,
                               baseline vs. MAS, showing the effect of
                               the tick-8 road closure.
  flood_summary_chart.png  -- flooded zones and runoff capture across all
                               three tested intensities (10/30/60 mm/h).

Not part of the agent pipeline itself -- just a reporting convenience
built on top of the same simulation code evaluation.py uses, so the
numbers always match the report/README exactly. Requires matplotlib
(the only non-stdlib dependency in this project, and only for this file).

Run: python3 make_charts.py
"""

import contextlib
import io
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import environment as env
from rainfall_agent import RainfallMonitoringAgent
from route_agent import RouteDrainageAgent
from storage_agent import StorageManagementAgent
from water_collection_agent import WaterCollectionAgent
from emergency_response_agent import EmergencyResponseAgent
from evaluation import NUM_TICKS, TRIALS, CLOSURE_TICK, run_comparison


def _run_tracked_level(mode, mm_per_hour, seed, zone_id="B"):
    """One trial, returning `zone_id`'s water level at every tick. Used
    for the single-trial causal time-series chart below -- unlike the
    averaged flooded-zone-count series we used originally, a water
    level is a continuous quantity that stays meaningful for one
    representative run, so it doesn't need to be averaged (and
    averaging a binary per-trial flood outcome across many runs is
    exactly what made the first version of this chart hard to read)."""
    random.seed(seed)
    env.reset_zones()
    rainfall = RainfallMonitoringAgent(dropout_prob=0.2)
    rainfall.set_storm_intensity(mm_per_hour)
    water_collection = WaterCollectionAgent(refuse_threshold=0.9)
    router = RouteDrainageAgent()
    storage = StorageManagementAgent(reroute_threshold=0.75)
    emergency = EmergencyResponseAgent()

    levels = []
    for tick in range(1, NUM_TICKS + 1):
        if mode == "mas":
            water_collection.enforce()
        rainfall.simulate_rainfall_tick()
        if tick == CLOSURE_TICK:
            env.close_connection("B", "F")
        if mode == "mas":
            router.replan_if_needed()
            env.drain_zones()
            env.propagate_overflow()
            storage.rebalance(route_agent=router, rainfall_agent=rainfall)
            emergency.respond()
        else:
            env.drain_zones()
            env.propagate_overflow()
        levels.append(env.ZONES[zone_id]["water_level"])
    return levels


def make_timeseries_chart(mm_per_hour=30, seed=1000, zone_id="B",
                           out="flood_results_chart.png"):
    """Single representative trial: Hospital Access Road (Zone B) water
    level over time, baseline vs. MAS, around the tick-8 closure of its
    direct route to the Central Storage Basin. Seed 1000 is the first
    trial of the standard 30-trial run (seeds 1000..1029 used
    throughout evaluation.py), so this is not cherry-picked -- it's
    simply trial #1, and its shape (baseline climbs past capacity and
    keeps rising; MAS stays flat and safe) matches the 30-trial
    aggregate reported in the README and report."""
    zone_name = env.ZONES[zone_id]["name"]
    capacity = env.ZONES[zone_id]["capacity"]
    with contextlib.redirect_stdout(io.StringIO()):
        levels_b = _run_tracked_level("baseline", mm_per_hour, seed, zone_id)
        levels_m = _run_tracked_level("mas", mm_per_hour, seed, zone_id)

    ticks = list(range(1, NUM_TICKS + 1))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ticks, levels_b, color="#d62728", linewidth=2.5,
            label="Baseline (no coordination)")
    ax.plot(ticks, levels_m, color="#1f77b4", linewidth=2.5,
            label="Multi-Agent System")
    ax.axhline(capacity, color="#888888", linestyle="--", linewidth=1.5,
               label=f"{zone_name} capacity ({capacity})")
    ax.axvline(CLOSURE_TICK, color="black", linestyle=":", alpha=0.6)
    ax.text(CLOSURE_TICK + 0.3, capacity * 1.2, "route closes", fontsize=9,
            rotation=90, va="bottom")
    ax.set_xlabel("Tick (10 min each)")
    ax.set_ylabel(f"{zone_name} water level")
    ax.set_title(
        f"What happens to the hospital access road after its route closes\n"
        f"({mm_per_hour} mm/h storm, one representative run)"
    )
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


def make_summary_chart(trials=TRIALS, out="flood_summary_chart.png"):
    intensities = [10, 30, 60]
    baseline, mas, capture = [], [], []
    for mm in intensities:
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_comparison(mm_per_hour=mm, trials=trials)
        # run_comparison doesn't return the raw baseline/MAS flooded counts
        # (only flood_reduction_pct), so recompute them directly here.
        env.reset_zones()
        flooded_b = [
            len(set(_run_trial_flooded("baseline", mm, 1000 + i)))
            for i in range(trials)
        ]
        flooded_m = [
            len(set(_run_trial_flooded("mas", mm, 1000 + i)))
            for i in range(trials)
        ]
        baseline.append(sum(flooded_b) / trials)
        mas.append(sum(flooded_m) / trials)
        capture.append(result["captured_pct_mas"])

    x = range(len(intensities))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    ax.bar([i - width / 2 for i in x], baseline, width, label="Baseline", color="#999999")
    ax.bar([i + width / 2 for i in x], mas, width, label="Multi-Agent System", color="#1f77b4")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{mm} mm/h" for mm in intensities])
    ax.set_ylabel("Avg. flooded zones")
    ax.set_title(f"Flooded zones by storm intensity ({trials} trials)")
    ax.legend()

    ax2 = axes[1]
    bars = ax2.bar([f"{mm} mm/h" for mm in intensities], capture, color="#2ca02c")
    ax2.axhline(60, color="red", linestyle="--", linewidth=1.5, label="Report objective (60%)")
    ax2.set_ylabel("Runoff captured (%)")
    ax2.set_title(f"Runoff capture vs. objective (MAS, {trials} trials)")
    ax2.set_ylim(0, 100)
    ax2.legend()
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                  f"{b.get_height():.0f}%", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


def _run_trial_flooded(mode, mm_per_hour, seed):
    """Just the final FLOODED_ZONES set, for the summary chart's bar
    heights (avoids re-deriving it from run_comparison's aggregate)."""
    random.seed(seed)
    env.reset_zones()
    rainfall = RainfallMonitoringAgent(dropout_prob=0.2)
    rainfall.set_storm_intensity(mm_per_hour)
    water_collection = WaterCollectionAgent(refuse_threshold=0.9)
    router = RouteDrainageAgent()
    storage = StorageManagementAgent(reroute_threshold=0.75)
    emergency = EmergencyResponseAgent()
    for tick in range(1, NUM_TICKS + 1):
        if mode == "mas":
            water_collection.enforce()
        rainfall.simulate_rainfall_tick()
        if tick == CLOSURE_TICK:
            env.close_connection("B", "F")
        if mode == "mas":
            router.replan_if_needed()
            env.drain_zones()
            env.propagate_overflow()
            storage.rebalance(route_agent=router, rainfall_agent=rainfall)
            emergency.respond()
        else:
            env.drain_zones()
            env.propagate_overflow()
    return env.FLOODED_ZONES


if __name__ == "__main__":
    make_timeseries_chart(mm_per_hour=30)
    make_summary_chart()
