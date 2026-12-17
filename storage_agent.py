"""
Watches the city's storage/collection zones (the ones with nowhere
further to drain) and the zones feeding into them -- directly, or
several hops upstream through intermediate zones. If a feeder's water
eventually ends up in a storage zone that's nearly full, this agent
redirects it toward whichever storage zone currently has the most
available room — the "redirect to another reservoir" idea from the
original pitch.

Redirecting is delegated to the Route/Drainage agent's A* search
(plan_path_to): this agent decides WHAT it wants (move this zone's
water toward a specific alternate basin), and Route/Drainage decides
HOW to get there over the actual drainage graph. That keeps this
agent from ever writing an impossible connection (e.g. redirecting a
zone to a basin it has no real path to) -- the bug an earlier version
of this file had, when it picked "the other basin" by free capacity
alone with no connectivity check at all.

This is also where the Bayesian rainfall estimate stops being purely
descriptive: if the Rainfall Monitoring agent's forecast for a
basin's feeder zones is already heavy, this agent lowers its
reroute threshold for that basin, reacting earlier instead of
waiting for the water level itself to cross 75%.
"""

import environment as env


class StorageManagementAgent:
    def __init__(self, reroute_threshold=0.75, early_reroute_threshold=0.6,
                 heavy_rain_forecast=25.0):
        # If a storage zone is at/above this fill ratio, start
        # redirecting new feeders away from it.
        self.reroute_threshold = reroute_threshold

        # Lowered threshold used when the forecast for a basin's feeders
        # already looks heavy -- react earlier rather than waiting for the
        # basin to actually fill up.
        self.early_reroute_threshold = early_reroute_threshold
        self.heavy_rain_forecast = heavy_rain_forecast  # mm/h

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
        other option at all. This only picks a *candidate* -- whether a
        real path to it currently exists is checked separately, by
        Route/Drainage's plan_path_to(), before anything is redirected.
        """
        candidates = [sid for sid in self.storage_ids if sid != exclude_id]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda sid: env.get_zone(sid)["capacity"] - env.get_zone(sid)["water_level"],
        )

    def _ultimate_storage_target(self, zone_id, max_hops=10):
        """Follow zone_id's current drains_to chain (possibly through
        several intermediate zones) to find which storage zone its water
        actually ends up in right now. Returns None if the chain doesn't
        currently reach a storage zone within max_hops."""
        current = zone_id
        for _ in range(max_hops):
            zone = env.get_zone(current)
            nxt = zone["drains_to"][0] if zone["drains_to"] else None
            if nxt is None:
                return None
            if env.is_storage_zone(nxt):
                return nxt
            current = nxt
        return None

    def _feeder_zones(self, storage_id):
        """Every non-storage zone whose water currently ends up in
        storage_id, directly or via intermediate hops."""
        return [
            zid for zid in env.ZONES
            if not env.is_storage_zone(zid)
            and self._ultimate_storage_target(zid) == storage_id
        ]

    def _effective_threshold(self, storage_id, rainfall_agent):
        """The reroute threshold to use for storage_id this tick: lowered
        if the Rainfall Monitoring agent's forecast for storage_id's
        feeder zones is already heavy."""
        if rainfall_agent is None:
            return self.reroute_threshold
        feeders = self._feeder_zones(storage_id)
        forecasts = [
            rainfall_agent.belief[z][0] for z in feeders
            if z in rainfall_agent.belief
        ]
        if forecasts and (sum(forecasts) / len(forecasts)) >= self.heavy_rain_forecast:
            return self.early_reroute_threshold
        return self.reroute_threshold

    def rebalance(self, route_agent=None, rainfall_agent=None):
        """
        Check every non-storage zone. If its water currently ends up in a
        storage zone that's nearly full (or forecast to get that way),
        and a real open path to a better basin exists, redirect it there.

        route_agent, if given, is used to find a genuine path to the
        alternative basin (handling multi-hop feeders and avoiding the
        no-connectivity-check bug). Without it, this falls back to only
        rerouting zones directly adjacent to the alternative -- strictly
        more conservative, never writes an invalid connection.
        """
        for zone_id, zone in env.ZONES.items():
            if env.is_storage_zone(zone_id):
                continue  # storage zones themselves don't need rerouting

            target_id = self._ultimate_storage_target(zone_id)
            if target_id is None:
                continue

            threshold = self._effective_threshold(target_id, rainfall_agent)
            if env.fill_ratio(target_id) < threshold:
                continue

            alternative = self.best_alternative(exclude_id=target_id)
            if not alternative:
                continue

            reason = ("forecast heavy rain" if threshold == self.early_reroute_threshold
                      else f"{env.fill_ratio(target_id)*100:.0f}% full")

            if route_agent is not None:
                path = route_agent.plan_path_to(zone_id, alternative)
                if path and len(path) > 1:
                    next_hop = path[1]
                    if zone["drains_to"] != [next_hop]:
                        env.redirect(zone_id, next_hop)
                        print(f"  [Storage] {env.get_zone(target_id)['name']} "
                              f"({reason}) — rerouting Zone {zone_id} "
                              f"({zone['name']}) toward {alternative} "
                              f"({env.get_zone(alternative)['name']}) via "
                              f"{' -> '.join(path)}")
                # else: no real open path to the alternative right now --
                # correctly do nothing rather than writing an impossible edge.
            else:
                # No route agent available: only safe to redirect if the
                # alternative is a direct neighbor.
                if alternative in env.GRAPH.get(zone_id, []):
                    env.redirect(zone_id, alternative)
                    print(f"  [Storage] {env.get_zone(target_id)['name']} "
                          f"({reason}) — rerouting Zone {zone_id} "
                          f"({zone['name']}) to {alternative} "
                          f"({env.get_zone(alternative)['name']}) instead")


if __name__ == "__main__":
    import route_agent as ra

    # Quick standalone check: manually fill one basin and watch it reroute
    agent = StorageManagementAgent()
    router = ra.RouteDrainageAgent()
    print("Before:")
    agent.check_storage_levels()

    env.add_water("F", 350)  # push Central Storage Basin (capacity 400) above its 75% reroute threshold
    # (and above the 80% capacity point where A*'s risk-weighted edge cost
    # starts penalizing routes that pass back through F)
    print("\nAfter filling Zone F heavily:")
    agent.check_storage_levels()

    print("\nRunning rebalance...")
    agent.rebalance(route_agent=router)

    print("\nZone H now drains to:", env.get_zone("H")["drains_to"])
