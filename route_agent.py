"""
The Route / Drainage Agent.

Finds the shortest open path from any zone to a storage basin using A*
search over environment.GRAPH (every physically possible connection,
not just the single pipe currently in use). When a connection a zone
is relying on gets closed mid-storm, this agent replans around it --
that's the "blocked road -> alternative route" moment on the poster's
city map.

Edge cost is *risk-weighted*, not uniform: moving onto a zone that is
already under stress (>= 80% full) costs more than moving onto a zone
with headroom, so A* prefers paths that avoid pushing water toward
zones close to overflowing, not just the path with the fewest hops.
The cost is always >= 1 (a flat hop cost plus a non-negative stress
penalty), so the hop-count heuristic below never overestimates the
true remaining cost and A* is still admissible.

Heuristic: fewest hops to the target over the *full* graph (ignoring
closures). This never overestimates the true remaining cost, since
every real edge costs at least as much as one hop -- so the heuristic
is admissible and A* still returns the lowest-risk open path.
"""

import heapq
from collections import deque

import environment as env

# Weight on the stress penalty in edge_cost(). Tunable; 0 would reduce to
# the original uniform-cost version.
RISK_ALPHA = 0.05


class RouteDrainageAgent:
    def __init__(self):
        self.replan_attempts = 0
        self.replan_successes = 0

    def edge_cost(self, to_zone_id):
        """Cost of moving onto `to_zone_id`: a flat hop cost of 1, plus a
        penalty proportional to how far over 80% full that zone already
        is. Non-uniform and never negative."""
        zone = env.get_zone(to_zone_id)
        stress = max(0.0, zone["water_level"] - 0.8 * zone["capacity"])
        return 1 + RISK_ALPHA * stress

    def _is_accepting_storage_zone(self, zone_id):
        """A storage zone counts as a real destination only if it isn't
        currently refusing inflow (Water Collection's 90% gate)."""
        return env.is_storage_zone(zone_id) and zone_id not in env.REFUSED_INFLOW

    def _traversable_neighbors(self, node):
        """Currently-open neighbors of `node`, excluding any storage zone
        that's refusing inflow right now. Water only ever moves one hop
        per tick along drains_to (see environment.propagate_overflow), so
        a refused basin can't be used as a pass-through waypoint either --
        if it can't accept the water as a final stop, routing through it
        doesn't actually get anywhere."""
        return [
            n for n in env.neighbors(node)
            if not (env.is_storage_zone(n) and n in env.REFUSED_INFLOW)
        ]

    def _hops_to_storage(self, start, ignore_closures=True):
        """BFS hop-count from `start` to the nearest *accepting* storage
        zone. Used as the A* heuristic (ignore_closures=True, so it's
        admissible even when some edges are currently closed)."""
        if self._is_accepting_storage_zone(start):
            return 0
        visited = {start}
        q = deque([(start, 0)])
        while q:
            node, d = q.popleft()
            edges = env.GRAPH.get(node, []) if ignore_closures else env.neighbors(node)
            for n in edges:
                if n in visited:
                    continue
                if self._is_accepting_storage_zone(n):
                    return d + 1
                visited.add(n)
                q.append((n, d + 1))
        return float("inf")

    def _hops_to(self, start, target_id, ignore_closures=True):
        """BFS hop-count from `start` to a *specific* target zone. Used as
        the A* heuristic for plan_path_to()."""
        if start == target_id:
            return 0
        visited = {start}
        q = deque([(start, 0)])
        while q:
            node, d = q.popleft()
            edges = env.GRAPH.get(node, []) if ignore_closures else env.neighbors(node)
            for n in edges:
                if n == target_id:
                    return d + 1
                if n in visited:
                    continue
                visited.add(n)
                q.append((n, d + 1))
        return float("inf")

    def plan_path(self, start):
        """A* search from `start` to the nearest *reachable* storage zone,
        only traveling along connections that are currently open. Returns
        the full path as a list of zone IDs, or None if every storage
        zone is cut off."""
        if self._is_accepting_storage_zone(start):
            return [start]

        counter = 0  # tie-breaker so heapq never has to compare lists
        start_h = self._hops_to_storage(start)
        open_set = [(start_h, 0, counter, start, [start])]
        best_cost = {start: 0}

        while open_set:
            f, g, _, node, path = heapq.heappop(open_set)
            if self._is_accepting_storage_zone(node):
                return path
            for neighbor in self._traversable_neighbors(node):  # open edges, no refused basins
                new_g = g + self.edge_cost(neighbor)
                if new_g < best_cost.get(neighbor, float("inf")):
                    best_cost[neighbor] = new_g
                    h = self._hops_to_storage(neighbor)
                    counter += 1
                    heapq.heappush(open_set, (new_g + h, new_g, counter, neighbor, path + [neighbor]))
        return None  # no open path to any storage zone

    def plan_path_to(self, start, target_id):
        """A* search from `start` to one *specific* target zone (e.g. the
        particular alternate basin Storage Management wants to redirect
        toward), over currently-open connections only. Returns the full
        path, or None if no open path to that target exists right now --
        the caller (Storage Management) uses that to decide whether the
        reroute is actually possible before writing it to drains_to."""
        if start == target_id:
            return [start]
        if self._hops_to(start, target_id) == float("inf"):
            return None  # not even reachable ignoring closures -- don't bother searching

        counter = 0
        start_h = self._hops_to(start, target_id)
        open_set = [(start_h, 0, counter, start, [start])]
        best_cost = {start: 0}

        while open_set:
            f, g, _, node, path = heapq.heappop(open_set)
            if node == target_id:
                return path
            for neighbor in self._traversable_neighbors(node):
                new_g = g + self.edge_cost(neighbor)
                if new_g < best_cost.get(neighbor, float("inf")):
                    best_cost[neighbor] = new_g
                    h = self._hops_to(neighbor, target_id)
                    counter += 1
                    heapq.heappush(open_set, (new_g + h, new_g, counter, neighbor, path + [neighbor]))
        return None  # target exists on the full graph but no currently-open path reaches it

    def replan_if_needed(self):
        """Check every surface zone's current route. If its next hop is
        blocked -- the connection is closed, or (just as much a dead end
        for this tick) the target is a storage zone currently refusing
        inflow via the Water Collection agent -- use A* to find a new
        route over the still-open, still-accepting connections and
        switch to it."""
        for zone_id, zone in list(env.ZONES.items()):
            if env.is_storage_zone(zone_id):
                continue

            target = zone["drains_to"][0] if zone["drains_to"] else None
            route_ok = (
                target is not None
                and env.edge_open(zone_id, target)
                and target not in env.REFUSED_INFLOW
            )
            if route_ok:
                continue  # current route still works, nothing to do

            self.replan_attempts += 1
            path = self.plan_path(zone_id)
            if path and len(path) > 1:
                env.redirect(zone_id, path[1])
                self.replan_successes += 1
                print(f"  [Route/Drainage] {zone_id} re-routed via A* -> "
                      f"{' -> '.join(path)}")
            else:
                print(f"  [Route/Drainage] {zone_id} has no open route to a "
                      f"basin right now!")

    def success_rate(self):
        if self.replan_attempts == 0:
            return 1.0
        return self.replan_successes / self.replan_attempts


if __name__ == "__main__":
    # Quick standalone demo: block the Hospital Access Road's direct route
    # to the Central Storage Basin and watch A* find the alternative.
    agent = RouteDrainageAgent()
    print("Zone B (Hospital Access Road) currently drains to:",
          env.get_zone("B")["drains_to"])

    env.close_connection("B", "F")
    print("\nClosed connection B <-> F (blocked road)\n")

    agent.replan_if_needed()
    print("\nZone B now drains to:", env.get_zone("B")["drains_to"])
    print("Replan success rate:", agent.success_rate())
