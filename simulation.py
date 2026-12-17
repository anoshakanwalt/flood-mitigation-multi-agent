"""
simulation.py -- runs all five agents together, tick by tick, in the
coordination order Report 1 describes:

  1. Water Collection   -- refuse inflow at any basin already >=90% full.
  2. Rainfall Monitoring -- Bayesian belief update + add real rainfall.
  3. Route / Drainage    -- A* replan around any currently-blocked route.
  4. (environment)        -- propagate overflow along current routes.
  5. Storage Management  -- redirect feeders away from a congested basin
                             (reacting early if the forecast is heavy).
  6. Emergency Response  -- rank anything that still flooded this tick
                             by criticality (hospital access road first).

The defaults below are deliberately *not* a gentle drizzle: a 35 mm/h
storm closes the Hospital Access Road's direct route to the Central
Storage Basin partway through, so the run actually shows every agent
doing something -- refusing inflow, replanning a route, rerouting a
feeder, ranking a flood -- which is the point of this file as the demo
for the submission video. (The default used to be 9 ticks of light,
unclosed rain, which produced no coordination at all -- nothing here
ever got close to capacity.)
"""

import time

import environment as env
from rainfall_agent import RainfallMonitoringAgent
from route_agent import RouteDrainageAgent
from storage_agent import StorageManagementAgent
from water_collection_agent import WaterCollectionAgent
from emergency_response_agent import EmergencyResponseAgent


def run_simulation(num_ticks=20, delay_seconds=0.3, mm_per_hour=35,
                    closure_tick=8, closure_edge=("B", "F")):
    # Only rain on zones that aren't storage basins -- basins fill from
    # drainage, not directly from the sky, in this model.
    surface_zones = [zid for zid in env.all_zones() if not env.is_storage_zone(zid)]

    rainfall = RainfallMonitoringAgent(zones_to_watch=surface_zones)
    rainfall.set_storm_intensity(mm_per_hour)
    water_collection = WaterCollectionAgent(refuse_threshold=0.9)
    router = RouteDrainageAgent()
    storage = StorageManagementAgent(reroute_threshold=0.75)
    emergency = EmergencyResponseAgent()

    print(f"Starting combined simulation: {mm_per_hour} mm/h storm, "
          f"{num_ticks} ticks, Hospital Access Road (B->F) closing at "
          f"tick {closure_tick}\n")

    for tick in range(1, num_ticks + 1):
        print(f"===== Time step {tick} =====")

        water_collection.enforce()
        rainfall.simulate_rainfall_tick()

        if tick == closure_tick:
            env.close_connection(*closure_edge)
            print(f"  [!] Road closure: {closure_edge[0]} <-> {closure_edge[1]} "
                  f"is now blocked")

        router.replan_if_needed()
        env.drain_zones()
        env.propagate_overflow()
        storage.rebalance(route_agent=router, rainfall_agent=rainfall)
        emergency.respond()
        rainfall.check_and_report()

        print()
        time.sleep(delay_seconds)

    print("Simulation finished. Final city state:\n")
    env.print_city_state()
    print()
    storage.check_storage_levels()
    print(f"\nRoute/Drainage replan success rate: {router.success_rate()*100:.0f}%")
    print(f"Hospital Access Road ever flooded this run? "
          f"{emergency.hospital_ever_flooded()}")
    print(f"Hospital Access Road ever the FIRST to flood? "
          f"{not emergency.hospital_was_protected()}")


if __name__ == "__main__":
    run_simulation()
