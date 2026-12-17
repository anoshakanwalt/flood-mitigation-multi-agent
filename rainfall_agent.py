"""
The Rainfall Monitoring Agent.

This version actually does Bayesian updating, as claimed on the poster:
each zone keeps a belief (mean, variance) about how hard it's currently
raining there. Every tick, a noisy — and sometimes missing — sensor
reading comes in, and that belief is updated via the standard
Gaussian conjugate update (prior * likelihood -> posterior), the same
prior/likelihood/posterior framing described in Report 3.

The belief is kept separate from the ground-truth rainfall used to
actually add water to the environment, so we can honestly measure how
much closer the Bayesian estimate tracks reality than the raw noisy
readings do (mean absolute error, both ways) -- that comparison is the
real evidence behind "Bayesian sensing" on the poster.
"""

import math
import random

import environment as env


class RainfallMonitoringAgent:
    def __init__(self, zones_to_watch=None, prior_mean=15.0, prior_var=100.0,
                 sensor_var=25.0, dropout_prob=0.2):
        # By default, watch every zone in the city
        self.zones_to_watch = zones_to_watch or env.all_zones()

        # sensor_var = 25 -> sigma = 5 mm/h, matching the noise level used
        # in Report 3's fault-injection design.
        self.sensor_var = sensor_var
        self.dropout_prob = dropout_prob

        # belief[zone] = (mean, variance): this agent's current estimate of
        # that zone's rainfall intensity (mm/h), before any ground truth is
        # known.
        self.belief = {z: (prior_mean, prior_var) for z in self.zones_to_watch}

        # Ground truth for this storm (only used to generate noisy sensor
        # readings and to score accuracy -- the agent itself never reads
        # this directly).
        self.true_rate = {z: prior_mean for z in self.zones_to_watch}

        # Running totals, for evaluation.
        self.total_rainfall_added = 0.0
        self._posterior_abs_err = 0.0
        self._raw_abs_err = 0.0
        self._posterior_samples = 0
        self._raw_samples = 0

    def set_storm_intensity(self, mm_per_hour):
        """Ground-truth rainfall rate for this storm (mm/h), with a little
        zone-to-zone spatial variation so it's not perfectly uniform."""
        for z in self.zones_to_watch:
            self.true_rate[z] = max(0.0, mm_per_hour + random.uniform(-3, 3))

    def _bayesian_update(self, zone_id, reading):
        """Gaussian conjugate update: combine the current belief (prior)
        with a new noisy reading (likelihood) into an updated belief
        (posterior). A precise reading pulls the estimate toward it hard;
        a reading from a less certain sensor pulls it less."""
        mean, var = self.belief[zone_id]
        posterior_var = 1.0 / (1.0 / var + 1.0 / self.sensor_var)
        posterior_mean = posterior_var * (mean / var + reading / self.sensor_var)
        self.belief[zone_id] = (posterior_mean, posterior_var)

    def simulate_rainfall_tick(self):
        """One time step: for each zone, (maybe) take a noisy sensor
        reading, update the Bayesian belief, and add the *true* rainfall
        to the environment (the belief informs agent decisions; it isn't
        what physically falls)."""
        for zone_id in self.zones_to_watch:
            true_rate = self.true_rate[zone_id]

            if random.random() < self.dropout_prob:
                reading = None  # sensor dropout -- nothing arrives this tick
            else:
                reading = true_rate + random.gauss(0, math.sqrt(self.sensor_var))
                reading = max(0.0, reading)
                self._raw_abs_err += abs(reading - true_rate)
                self._raw_samples += 1
                self._bayesian_update(zone_id, reading)

            posterior_mean, _ = self.belief[zone_id]
            self._posterior_abs_err += abs(posterior_mean - true_rate)
            self._posterior_samples += 1

            # mm/h -> amount added this tick (ticks represent 10 simulated
            # minutes each)
            amount = true_rate / 6.0
            new_level = env.add_water(zone_id, amount)
            self.total_rainfall_added += amount
            print(f"  [Rainfall] Zone {zone_id} received +{amount:.1f} "
                  f"→ now at {new_level:.1f} "
                  f"(belief: {posterior_mean:.1f} mm/h"
                  f"{', reading dropped' if reading is None else ''})")

    def check_and_report(self):
        """After adding rainfall, flag any zone that's nearing capacity."""
        for zone_id in self.zones_to_watch:
            if env.is_near_capacity(zone_id):
                zone = env.get_zone(zone_id)
                print(f"  [ALERT] Zone {zone_id} ({zone['name']}) is "
                      f"approaching capacity: "
                      f"{zone['water_level']:.1f}/{zone['capacity']}")

    def forecasted_rate(self, zone_id):
        """Current posterior mean rainfall estimate (mm/h) for a zone --
        this is what the Storage Management agent reads to reroute
        *before* a basin actually fills up, instead of leaving the
        Bayesian estimate purely descriptive."""
        return self.belief[zone_id][0]

    def mae_report(self):
        """How much closer the Bayesian posterior tracks the true rainfall
        rate than the raw noisy sensor readings do -- lower is better."""
        return {
            "posterior_mae": self._posterior_abs_err / max(self._posterior_samples, 1),
            "raw_sensor_mae": self._raw_abs_err / max(self._raw_samples, 1),
        }

    def run_event(self, num_ticks=5, delay_seconds=0.0, mm_per_hour=30):
        """Runs a full simulated rainfall event over several time steps."""
        self.set_storm_intensity(mm_per_hour)
        print("Starting rainfall event simulation...\n")
        for tick in range(1, num_ticks + 1):
            print(f"-- Time step {tick} --")
            self.simulate_rainfall_tick()
            self.check_and_report()
            print()

        print("Event finished. Final city state:\n")
        env.print_city_state()
        print("\nSensing accuracy:", self.mae_report())


if __name__ == "__main__":
    agent = RainfallMonitoringAgent()
    agent.run_event(num_ticks=5)
