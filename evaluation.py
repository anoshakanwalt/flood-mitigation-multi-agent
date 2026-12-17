"""
evaluation.py -- where the report's numbers actually come from.

Two separate evaluations, matching Report 1's two different objective
types:

  run_comparison()          -- Objectives 1-2 (flood reduction, runoff
                                capture). Runs the "headline" scenario:
                                a fixed storm with the Hospital Access
                                Road's direct route to the Central
                                Storage Basin closed partway through,
                                comparing a coordinated MAS against an
                                uncoordinated baseline over the same
                                storms.
  run_adaptation_evaluation() -- Objective 3 (adapting to disruption).
                                Report 1's literal spec: 20% sensor
                                dropout, sigma=5mm/h Gaussian noise
                                (both already RainfallMonitoringAgent
                                defaults), and 1-3 *randomly placed*
                                drainage closures per run -- not just
                                the one fixed Hospital Access Road
                                closure above. Measures whether
                                Route/Drainage successfully reopens a
                                route within 5 ticks of each closure.

Trial counts: Report 1 originally specified 30 runs for Objectives 1-2
and 50 for Objective 3. We standardize on 30 runs everywhere (the
inconsistency between those two numbers was never meaningful -- both
were meant to be "enough trials for a stable average" -- and Report
3's own review flagged it as something to resolve rather than defend).

Tick count: each tick represents 10 simulated minutes (see
rainfall_agent.py), so NUM_TICKS=20 is a ~3.3-hour storm -- a
realistic single flash-flood event. Report 1 originally said "120
steps"; at this model's rainfall rates that would be a 20-hour
mega-storm that saturates both basins regardless of how well the
agents coordinate, which would not actually test anything. We kept 20
ticks and are documenting why here and in the report, rather than
quietly changing the number or inflating capacities to make 120 look
reasonable.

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
from water_collection_agent import WaterCollectionAgent
from emergency_response_agent import EmergencyResponseAgent

NUM_TICKS = 20
TRIALS = 30
CLOSURE_TICK = 8
CLOSURE_EDGE = ("B", "F")  # Hospital Access Road -> Central Storage Basin


def run_trial(mode, mm_per_hour, seed):
    """One run of the headline scenario (fixed Hospital Access Road
    closure). mode='mas' runs all five agents; mode='baseline' only
    lets rain fall and overflow propagate along the routes fixed at the
    start, with no replanning, no admission gate, and no coordination
    -- Report 1's own definition of the baseline."""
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
            env.close_connection(*CLOSURE_EDGE)

        if mode == "mas":
            router.replan_if_needed()
            env.drain_zones()
            env.propagate_overflow()
            storage.rebalance(route_agent=router, rainfall_agent=rainfall)
            emergency.respond()
        else:  # baseline: fixed routes, no replanning, no coordination
            env.drain_zones()
            env.propagate_overflow()

    storage_ids = env.storage_zone_ids()
    captured = sum(
        min(env.get_zone(s)["water_level"], env.get_zone(s)["capacity"])
        for s in storage_ids
    )
    total_rain = rainfall.total_rainfall_added
    captured_pct = 100 * captured / total_rain if total_rain else 0.0

    # Storage utilisation: how full the basins end up, and whether either
    # one actually overflowed past its own capacity -- both named in
    # Report 3's evaluation strategy.
    total_capacity = sum(env.get_zone(s)["capacity"] for s in storage_ids)
    utilization_pct = 100 * captured / total_capacity if total_capacity else 0.0
    basin_overflowed = any(
        env.get_zone(s)["water_level"] > env.get_zone(s)["capacity"]
        for s in storage_ids
    )

    return {
        "flooded": len(env.FLOODED_ZONES),
        "captured_pct": captured_pct,
        "utilization_pct": utilization_pct,
        "basin_overflowed": basin_overflowed,
        "replan_rate": router.success_rate() if mode == "mas" else None,
        "mae": rainfall.mae_report(),
        "hospital_first_to_flood": (
            not emergency.hospital_was_protected() if mode == "mas" else None
        ),
    }


def run_comparison(mm_per_hour=30, trials=TRIALS):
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
    hospital_first_rate = 100 * statistics.mean(
        1 if r["hospital_first_to_flood"] else 0 for r in mas
    )
    avg_utilization_m = statistics.mean(r["utilization_pct"] for r in mas)
    basin_overflow_rate_m = 100 * statistics.mean(
        1 if r["basin_overflowed"] else 0 for r in mas
    )

    flood_reduction_pct = (
        100 * (avg_flooded_b - avg_flooded_m) / avg_flooded_b if avg_flooded_b else 0.0
    )

    print(f"=== Scenario: {mm_per_hour} mm/h storm, {trials} trials, "
          f"Hospital Access Road blocked at tick {CLOSURE_TICK} ===\n")
    print(f"{'Metric':<34}{'Baseline':<14}{'MAS':<14}")
    print(f"{'Avg. flooded zones':<34}{avg_flooded_b:<14.2f}{avg_flooded_m:<14.2f}")
    print(f"{'Avg. runoff captured (%)':<34}{avg_captured_b:<14.1f}{avg_captured_m:<14.1f}")
    print(f"{'Replan success rate (%)':<34}{'n/a':<14}{avg_replan * 100:<14.1f}")
    print(f"{'Storage utilisation (%)':<34}{'n/a':<14}{avg_utilization_m:<14.1f}")
    print(f"{'Runs with a basin overflow (%)':<34}{'n/a':<14}{basin_overflow_rate_m:<14.1f}")
    print()
    print(f"-> Flooded-zone reduction vs. baseline: {flood_reduction_pct:.1f}%")
    print(f"-> Bayesian posterior MAE: {avg_post_mae:.2f} mm/h   "
          f"vs. raw sensor MAE: {avg_raw_mae:.2f} mm/h "
          f"({100 * (avg_raw_mae - avg_post_mae) / avg_raw_mae:.0f}% lower error)")
    print(f"-> Hospital Access Road was NOT the first zone to flood in "
          f"{100 - hospital_first_rate:.1f}% of MAS runs")

    obj1_applies = avg_flooded_b > 0
    obj1_met = obj1_applies and flood_reduction_pct >= 30
    print(f"-> Objective 1 (>=30% flood reduction where baseline floods): "
          f"{'MET' if obj1_met else ('N/A -- baseline did not flood' if not obj1_applies else 'NOT MET')}")
    obj2_met = avg_captured_m >= 60 and basin_overflow_rate_m <= 10
    print(f"-> Objective 2 (>=60% runoff captured, basin overflow in <=10% "
          f"of runs): {'MET' if obj2_met else 'NOT MET'}")

    if flood_reduction_pct > 0:
        print("   Note: this reduction is driven substantially by the agents' "
              "reaction to the one scripted road closure in this scenario -- "
              "see run_adaptation_evaluation() for a broader, randomized test.")
    if avg_captured_m < 60 and mm_per_hour >= 30:
        print(f"   Note: {avg_captured_m:.1f}% runoff capture is BELOW Report "
              f"1's stated 60% objective at this intensity -- reported as not "
              f"met, not adjusted to look met.")

    return {
        "flood_reduction_pct": flood_reduction_pct,
        "captured_pct_mas": avg_captured_m,
        "replan_rate_pct": avg_replan * 100,
        "posterior_mae": avg_post_mae,
        "raw_sensor_mae": avg_raw_mae,
        "hospital_first_rate_pct": hospital_first_rate,
    }


def run_adaptation_trial(seed, mm_per_hour=30):
    """One fault-injection run matching Report 1 Objective 3's literal
    design: 20% sensor dropout and sigma=5mm/h Gaussian noise (both
    already RainfallMonitoringAgent defaults), plus 1-3 randomly chosen
    drainage closures at random ticks -- not the one fixed headline
    closure used above. For each closure, we check whether every zone
    that was relying on that edge has an open current route again
    within 5 ticks."""
    random.seed(seed)
    env.reset_zones()

    rainfall = RainfallMonitoringAgent(dropout_prob=0.2)
    rainfall.set_storm_intensity(mm_per_hour)
    water_collection = WaterCollectionAgent(refuse_threshold=0.9)
    router = RouteDrainageAgent()
    storage = StorageManagementAgent(reroute_threshold=0.75)

    num_closures = random.randint(1, 3)
    closure_edges = random.sample(env.EDGE_LIST, num_closures)
    # Leave at least 5 ticks of room after each closure to judge "within 5".
    closure_ticks = sorted(random.sample(range(2, NUM_TICKS - 5), num_closures))
    events = list(zip(closure_edges, closure_ticks))
    pending = {edge: tick for edge, tick in events}
    outcomes = []  # (edge, tick_closed, tick_resolved_or_None)

    for tick in range(1, NUM_TICKS + 1):
        water_collection.enforce()
        rainfall.simulate_rainfall_tick()

        for edge, close_tick in events:
            if tick == close_tick:
                env.close_connection(*edge)

        router.replan_if_needed()
        env.drain_zones()
        env.propagate_overflow()
        storage.rebalance(route_agent=router, rainfall_agent=rainfall)

        for edge in list(pending):
            close_tick = pending[edge]
            if tick < close_tick:
                continue
            u, v = edge
            resolved = True
            for zid in (u, v):
                zone = env.get_zone(zid)
                target = zone["drains_to"][0] if zone["drains_to"] else None
                if target is not None and not env.edge_open(zid, target):
                    resolved = False
            if resolved:
                outcomes.append((edge, close_tick, tick))
                del pending[edge]

    for edge, close_tick in pending.items():
        outcomes.append((edge, close_tick, None))  # never resolved in this run

    successes = sum(
        1 for _, close_tick, resolved_tick in outcomes
        if resolved_tick is not None and (resolved_tick - close_tick) <= 5
    )
    return {"num_closures": len(outcomes), "successes_within_5": successes}


def run_adaptation_evaluation(trials=TRIALS):
    results = []
    for i in range(trials):
        with contextlib.redirect_stdout(io.StringIO()):
            results.append(run_adaptation_trial(seed=2000 + i))

    total_closures = sum(r["num_closures"] for r in results)
    total_successes = sum(r["successes_within_5"] for r in results)
    rate = 100 * total_successes / total_closures if total_closures else 0.0

    print(f"=== Adaptation / fault-injection evaluation ({trials} runs, "
          f"1-3 random closures each, 20% dropout, sigma=5mm/h noise) ===")
    print(f"Total closure events across all runs: {total_closures}")
    print(f"Successfully reopened within 5 ticks: {total_successes} "
          f"({rate:.1f}%)")
    if rate < 90:
        print(f"   Note: {rate:.1f}% is BELOW Report 1's stated >=90% "
              f"objective -- reported as not met, not adjusted to look met.")
    return rate


if __name__ == "__main__":
    for intensity in (10, 30, 60):
        run_comparison(mm_per_hour=intensity, trials=TRIALS)
        print("\n" + "=" * 60 + "\n")

    run_adaptation_evaluation(trials=TRIALS)
