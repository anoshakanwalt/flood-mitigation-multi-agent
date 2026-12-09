"""
simulation.py — runs the Rainfall Monitoring agent and the Storage
Management agent together, tick by tick, so you can see real
multi-agent coordination:
  1. Rain falls on the city's surface zones (roads, residential areas).
  2. Any zone that overflows sends its excess water downstream.
  3. The Storage Management agent checks the storage basins and
     reroutes feeders away from any basin that's getting full.
  4. The Rainfall Monitoring agent reports any zone still near capacity.

"""

import time

import environment as env
from rainfall_agent import RainfallMonitoringAgent
from storage_agent import StorageManagementAgent


def run_simulation(num_ticks=9, delay_seconds=0.4):
    # Only rain on zones that aren't storage basins — basins fill from
    # drainage, not directly from the sky, in this model.
    surface_zones = [zid for zid in env.all_zones() if not env.is_storage_zone(zid)]

    rainfall_agent = RainfallMonitoringAgent(zones_to_watch=surface_zones)
    storage_agent = StorageManagementAgent(reroute_threshold=0.6)

    print("Starting combined simulation (rainfall + storage coordination)\n")

    for tick in range(1, num_ticks + 1):
        print(f"===== Time step {tick} =====")

        rainfall_agent.simulate_rainfall_tick()
        env.propagate_overflow()
        storage_agent.rebalance()
        rainfall_agent.check_and_report()

        print()
        time.sleep(delay_seconds)

    print("Simulation finished. Final city state:\n")
    env.print_city_state()
    print()
    storage_agent.check_storage_levels()


if __name__ == "__main__":
    run_simulation()