"""
The Route / Drainage Agent.

Finds the shortest open path from any zone to a storage basin using A*
search over environment.GRAPH (every physically possible connection,
not just the single pipe currently in use). When a connection a zone
is relying on gets closed mid-storm, this agent replans around it --
that's the "blocked road -> alternative route" moment on the poster's
city map.

Heuristic: fewest hops to the nearest storage zone over the *full*
graph (ignoring closures). This never overestimates the true
remaining cost, since every real edge costs at least as much as one
hop -- so the heuristic is admissible and A* still returns a shortest
open path.
"""

import heapq
from collections import deque

import environment as env


class RouteDrainageAgent:
    def __init__(self):
        self.replan_attempts = 0
        self.replan_successes = 0

    def _hops_to_storage(self, start, ignore_closures=True):
        """BFS hop-count from `start` to the nearest storage zone. Used as
        the A* heuristic (ignore_closures=True, so it's admissible even
        when some edges are currently closed)."""
        if env.is_storage_zone(start):
            return 0
        visited = {start}
        q = deque([(start, 0)])
        while q:
            node, d = q.popleft()
            edges = env.GRAPH.get(node, []) if ignore_closures else env.neighbors(node)
            for n in edges:
                if n in visited:
                    continue
                if env.is_storage_zone(n):
                    return d + 1
                visited.add(n)
                q.append((n, d + 1))
        return float("inf")

    def plan_path(self, start):
        """A* search from `start` to the nearest *reachable* storage zone,
        only traveling along connections that are currently open. Returns
        the full path as a list of zone IDs, or None if every storage
        zone is cut off."""
        if env.is_storage_zone(start):
            return [start]

        counter = 0  # tie-breaker so heapq never has to compare lists
        start_h = self._hops_to_storage(start)
        open_set = [(start_h, 0, counter, start, [start])]
        best_cost = {start: 0}

        while open_set:
            f, g, _, node, path = heapq.heappop(open_set)
            if env.is_storage_zone(node):
                return path
            for neighbor in env.neighbors(node):  # only currently-open edges
                new_g = g + 1
                if new_g < best_cost.get(neighbor, float("inf")):
                    best_cost[neighbor] = new_g
                    h = self._hops_to_storage(neighbor)
                    counter += 1
                    heapq.heappush(open_set, (new_g + h, new_g, counter, neighbor, path + [neighbor]))
        return None  # no open path to any storage zone

    def replan_if_needed(self):
        """Check every surface zone's current route. If its next hop is
        blocked (or it never had one), use A* to find a new route over
        the still-open connections and switch to it."""
        for zone_id, zone in list(env.ZONES.items()):
            if env.is_storage_zone(zone_id):
                continue

            target = zone["drains_to"][0] if zone["drains_to"] else None
            if target is not None and env.edge_open(zone_id, target):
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
