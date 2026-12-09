"""
Watches the city's storage/collection zones (the ones with nowhere
further to drain) and the zones feeding into them. If a feeder zone is
about to send water into a storage zone that's nearly full, this agent
reroutes that feeder toward whichever storage zone currently has the
most available room — the exact "redirect to another reservoir" idea
from the original pitch.

This is the piece that turns the system from "one agent watching
water levels" into actual multi-agent coordination: it reacts to
conditions the Rainfall Monitoring agent's data creates.
"""

import environment as env


class StorageManagementAgent:
    def __init__(self, reroute_threshold=0.75):
        # If a storage zone is at/above this fill ratio, start
        # redirecting new feeders away from it.
        self.reroute_threshold = reroute_threshold
        self.storage_ids = env.storage_zone_ids()

    def check_storage_levels(self):
        """Print how full each storage/collection zone currently is."""
        print("  [Storage] Current basin levels:")
        for sid in self.storage_ids:
            zone = env.get_zone(sid)
            pct = env.fill_ratio(sid) * 100
            print(f"    {sid} ({zone['name']}): "
                  f"{zone['water_level']}/{zone['capacity']} ({pct:.0f}%)")

    def best_alternative(self, exclude_id):
        """
        Find the storage zone with the most available room, other than
        the one we're trying to avoid. Returns None if there's no
        better option available.
        """
        candidates = [sid for sid in self.storage_ids if sid != exclude_id]
        if not candidates:
            return None
        # Pick whichever has the most free capacity remaining
        best = max(
            candidates,
            key=lambda sid: env.get_zone(sid)["capacity"] - env.get_zone(sid)["water_level"],
        )
        return best

    def rebalance(self):
        """
        Check every non-storage zone. If it drains into a storage zone
        that's nearly full, and a better storage zone is available,
        reroute it there instead.
        """
        for zone_id, zone in env.ZONES.items():
            if env.is_storage_zone(zone_id):
                continue  # storage zones themselves don't need rerouting

            if not zone["drains_to"]:
                continue

            target_id = zone["drains_to"][0]
            if target_id not in self.storage_ids:
                continue  # only rebalance feeders that go straight into storage

            if env.fill_ratio(target_id) >= self.reroute_threshold:
                alternative = self.best_alternative(exclude_id=target_id)
                if alternative and alternative != target_id:
                    env.redirect(zone_id, alternative)
                    print(f"  [Storage] {env.get_zone(target_id)['name']} is "
                          f"{env.fill_ratio(target_id)*100:.0f}% full — "
                          f"rerouting Zone {zone_id} "
                          f"({zone['name']}) to {alternative} "
                          f"({env.get_zone(alternative)['name']}) instead")


if __name__ == "__main__":
    # Quick standalone check: manually fill one basin and watch it reroute
    agent = StorageManagementAgent()
    print("Before:")
    agent.check_storage_levels()

    env.add_water("F", 105)  # push Central Storage Basin above its 75% reroute threshold
    print("\nAfter filling Zone F heavily:")
    agent.check_storage_levels()

    print("\nRunning rebalance...")
    agent.rebalance()

    print("\nZone H now drains to:", env.get_zone("H")["drains_to"])