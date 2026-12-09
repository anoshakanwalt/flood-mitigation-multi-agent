"""
evaluation.py -- the thing the poster's 30% / 60% / 90% numbers were
supposed to come from, and (as of tonight) actually do.

Runs two modes over the same randomly generated storms, so the
comparison is apples-to-apples:

  baseline -- fixed drainage routes, computed once, nothing replans and
              nothing coordinates. This mirrors Report 1's own
              definition of the baseline.
  mas      -- the full multi-agent system: Bayesian Rainfall Monitoring,
              A* Route/Drainage replanning, and rule-based Storage
              Management rerouting, all cooperating through the one
              shared environment.

At a fixed point mid-storm, the Hospital Access Road's direct route to
the Central Storage Basin is closed -- the exact "blocked road" moment
on the poster's city map. Only the MAS agents can react to it.

Run this directly to print real, reproducible numbers:
    python3 evaluation.py
"""

import contextlib
import io
import random
import statistics

import environment as env
from rainfall_agent import RainfallMonitoringAgent
from route_agent import RouteDrainageAgent
from storage_agent import StorageManagementAgent

NUM_TICKS = 20
CLOSURE_TICK = 3
CLOSURE_EDGE = ("B", "F")  # Hospital Access Road -> Central Storage Basin


def run_trial(mode, mm_per_hour, seed):
    random.seed(seed)
    env.reset_zones()

    rainfall = RainfallMonitoringAgent(dropout_prob=0.2)
    rainfall.set_storm_intensity(mm_per_hour)
    storage = StorageManagementAgent(reroute_threshold=0.75)
    router = RouteDrainageAgent()

    for tick in range(1, NUM_TICKS + 1):
        rainfall.simulate_rainfall_tick()

        if tick == CLOSURE_TICK:
            env.close_connection(*CLOSURE_EDGE)

        if mode == "mas":
            router.replan_if_needed()
            env.propagate_overflow()
            storage.rebalance()
        else:  # baseline: fixed routes, no replanning, no coordination
            env.propagate_overflow()

    storage_ids = env.storage_zone_ids()
    captured = sum(
        min(env.get_zone(s)["water_level"], env.get_zone(s)["capacity"])
        for s in storage_ids
    )
    total_rain = rainfall.total_rainfall_added
    captured_pct = 100 * captured / total_rain if total_rain else 0.0

    return {
        "flooded": len(env.FLOODED_ZONES),
        "captured_pct": captured_pct,
        "replan_rate": router.success_rate() if mode == "mas" else None,
        "mae": rainfall.mae_report(),
    }


def run_comparison(mm_per_hour=30, trials=15):
    baseline, mas = [], []
    for i in range(trials):
        seed = 1000 + i  # same seed for both modes -> same storm, fair comparison
        with contextlib.redirect_stdout(io.StringIO()):
            baseline.append(run_trial("baseline", mm_per_hour, seed))
            mas.append(run_trial("mas", mm_per_hour, seed))

    avg_flooded_b = statistics.mean(r["flooded"] for r in baseline)
    avg_flooded_m = statistics.mean(r["flooded"] for r in mas)
    avg_captured_b = statistics.mean(r["captured_pct"] for r in baseline)
    avg_captured_m = statistics.mean(r["captured_pct"] for r in mas)
    avg_replan = statistics.mean(r["replan_rate"] for r in mas)
    avg_post_mae = statistics.mean(r["mae"]["posterior_mae"] for r in mas)
    avg_raw_mae = statistics.mean(r["mae"]["raw_sensor_mae"] for r in mas)

    flood_reduction_pct = (
        100 * (avg_flooded_b - avg_flooded_m) / avg_flooded_b if avg_flooded_b else 0.0
    )

    print(f"=== Scenario: {mm_per_hour} mm/h storm, {trials} trials, "
          f"Hospital Access Road blocked at tick {CLOSURE_TICK} ===\n")
    print(f"{'Metric':<34}{'Baseline':<14}{'MAS':<14}")
    print(f"{'Avg. flooded zones':<34}{avg_flooded_b:<14.2f}{avg_flooded_m:<14.2f}")
    print(f"{'Avg. runoff captured (%)':<34}{avg_captured_b:<14.1f}{avg_captured_m:<14.1f}")
    print(f"{'Replan success rate (%)':<34}{'n/a':<14}{avg_replan * 100:<14.1f}")
    print()
    print(f"-> Flooded-zone reduction vs. baseline: {flood_reduction_pct:.1f}%")
    print(f"-> Bayesian posterior MAE: {avg_post_mae:.2f} mm/h   "
          f"vs. raw sensor MAE: {avg_raw_mae:.2f} mm/h "
          f"({100 * (avg_raw_mae - avg_post_mae) / avg_raw_mae:.0f}% lower error)")

    return {
        "flood_reduction_pct": flood_reduction_pct,
        "captured_pct_mas": avg_captured_m,
        "replan_rate_pct": avg_replan * 100,
        "posterior_mae": avg_post_mae,
        "raw_sensor_mae": avg_raw_mae,
    }


if __name__ == "__main__":
    for intensity in (10, 30, 60):
        run_comparison(mm_per_hour=intensity, trials=15)
        print("\n" + "=" * 60 + "\n")
