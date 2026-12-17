"""
The Water Collection Agent.

Rule-based hard admission gate at each storage basin: "basin above 90%
full: refuse inflow." This is a reactive, binary cutoff, distinct from
Storage Management's proactive ~75% rerouting (and ~60% when the
rainfall forecast for a basin's feeders is already heavy) -- Storage
Management tries to steer water away from a filling basin *before* it
is full; Water Collection is the hard stop at the door once a basin
actually is full, independent of whether rerouting succeeded.

When inflow is refused, the upstream zone has nowhere to send its
overflow this tick (see environment.propagate_overflow), so it floods
-- which is exactly the trigger the Emergency Response agent reacts to.
"""

import environment as env


class WaterCollectionAgent:
    def __init__(self, refuse_threshold=0.9):
        self.refuse_threshold = refuse_threshold
        self.storage_ids = env.storage_zone_ids()

    def enforce(self):
        """Recompute which storage zones are refusing new inflow this
        tick, based on their current fill ratio. Call this once per
        tick, before environment.propagate_overflow()."""
        env.REFUSED_INFLOW.clear()
        for sid in self.storage_ids:
            if env.fill_ratio(sid) >= self.refuse_threshold:
                env.REFUSED_INFLOW.add(sid)
                print(f"  [Water Collection] {sid} ({env.get_zone(sid)['name']}) "
                      f"is {env.fill_ratio(sid)*100:.0f}% full — refusing further inflow")
        return set(env.REFUSED_INFLOW)


if __name__ == "__main__":
    agent = WaterCollectionAgent()
    env.add_water("F", 370)  # push Central Storage Basin above 90% (400 capacity)
    print("Zone F fill ratio:", env.fill_ratio("F"))
    refused = agent.enforce()
    print("Refusing inflow at:", refused)
