"""
The Emergency Response Agent.

Rule-based, and deliberately narrow in scope so its boundary with
Water Collection and Storage Management stays clean -- this is the
exact fix Report 3's own AI-reviewer appendix asked for. It is
triggered ONLY when a zone shows up in environment.FLOODED_ZONES,
meaning Route/Drainage's A* already failed to find any open route for
it *and* Water Collection has already refused it admission wherever it
tried to go this tick. In other words: "no admissible route exists."

When that happens, it ranks every currently-flooded zone by
criticality so the response can be prioritized -- the hospital access
road (zone B) is always treated as the highest priority, matching the
criticality field already in environment.ZONES, regardless of which
zone technically flooded "worse" by volume.
"""

import environment as env

# Fixed criticality ranking: lower number = respond to first.
CRITICALITY_RANK = {
    "main_road": 0,
    "residential": 1,
    "open_area": 2,
}


class EmergencyResponseAgent:
    def __init__(self):
        self.history = []  # one ranked list per tick this agent has run

    def _priority_key(self, zone_id):
        zone = env.get_zone(zone_id)
        # Zone B (Hospital Access Road) is the one main_road zone that must
        # always come first even among other main roads -- it's not just
        # "a road," it's the road the city's hospital depends on.
        is_hospital_road = (zone_id == "B")
        return (
            0 if is_hospital_road else 1,
            CRITICALITY_RANK.get(zone["criticality"], 99),
            zone_id,
        )

    def respond(self):
        """Look at every currently-flooded zone and rank it by criticality.
        Returns the priority-ordered list (highest priority first); empty
        if nothing is flooded this tick. Call this after
        environment.propagate_overflow() each tick."""
        flooded = list(env.FLOODED_ZONES)
        if not flooded:
            self.history.append([])
            return []

        ranked = sorted(flooded, key=self._priority_key)
        self.history.append(ranked)

        print("  [Emergency Response] Flooded zones, by priority:")
        for rank, zid in enumerate(ranked, start=1):
            zone = env.get_zone(zid)
            tag = " <- HOSPITAL ACCESS" if zid == "B" else ""
            print(f"    {rank}. {zid} ({zone['name']}, {zone['criticality']}){tag}")

        return ranked

    def hospital_was_protected(self):
        """True if, across every tick recorded in this run, Zone B
        (Hospital Access Road) was never the first zone ranked -- i.e.
        never the top-priority flood. This is the metric Report 3
        promises: 'fraction of runs in which the highest-criticality
        zone is not the first to overflow.'"""
        for ranked in self.history:
            if ranked and ranked[0] == "B":
                return False
        return True

    def hospital_ever_flooded(self):
        return any("B" in ranked for ranked in self.history)


if __name__ == "__main__":
    agent = EmergencyResponseAgent()
    env.FLOODED_ZONES.update({"D", "B", "I"})
    agent.respond()
    print("\nHospital protected (never first to flood this run)?",
          agent.hospital_was_protected())
