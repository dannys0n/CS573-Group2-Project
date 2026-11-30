"""Balanced pursuer starts for the simplified benchmark."""
import numpy as np

from scripted_scenarios import reference, rotation
from evader_paths import PERIMETER_PERIOD, WEAVE_PERIOD, FIGURE_EIGHT_PERIOD

CORNERS = {
    "bottom-left": (0, 0), "bottom-right": (3, 0),
    "top-left": (0, 3), "top-right": (3, 3),
}
STARTS = ("close behind", "opposite end", "center", *CORNERS)
PERIOD = {"figure-eight": FIGURE_EIGHT_PERIOD, "inner-perimeter": PERIMETER_PERIOD, "directional-weave": WEAVE_PERIOD,
          "boundary-slide": 48., "circle": 2*np.pi*.85/.16,
          "zigzag-ping-pong": 55., "smooth-away": 1.}


def diverse_case(behavior, seed, orientation, start):
    rng = np.random.default_rng([seed, 725])
    matrix = rotation(orientation)
    for _ in range(128):
        phase = float(rng.uniform(0., PERIOD[behavior]))
        point, velocity = reference(behavior, phase)
        evader = matrix @ (point - 1.5) + 1.5
        margin = rng.uniform(.12, .38, 2)
        if start == "close behind":
            if behavior == "smooth-away":
                velocity = np.array([1., 0.])
            speed = np.linalg.norm(velocity)
            if speed < .04:
                continue
            direction = matrix @ (velocity / speed)
            side = np.array([-direction[1], direction[0]])
            angle = rng.uniform(-.22, .22)
            pursuer = evader - rng.uniform(.15, .32) * (direction*np.cos(angle) + side*np.sin(angle))
        elif start == "opposite end":
            edge = int(np.argmax(np.abs(evader - 1.5)))
            pursuer = rng.uniform(.25, 2.75, 2)
            pursuer[edge] = margin[edge] if evader[edge] > 1.5 else 3 - margin[edge]
            if np.linalg.norm(pursuer - evader) < 1.85:
                continue
        elif start == "center":
            pursuer = rng.uniform(1.25, 1.75, 2)
        else:
            pursuer = np.abs(np.asarray(CORNERS[start]) - margin)
        gap = float(np.linalg.norm(pursuer - evader))
        if np.all((.08 <= pursuer) & (pursuer <= 2.92)) and gap >= .14:
            return dict(behavior=behavior, seed=seed, orientation=orientation, phase=phase,
                        offset=(pursuer - evader).tolist(), start_group=start,
                        pursuer_start=pursuer.tolist(), evader_start=evader.tolist(),
                        start_distance=gap, escape_rule="heading")
    raise RuntimeError(f"Could not place {start} for {behavior}, seed {seed}")


def diverse_panel(namespace, per_start, behaviors):
    return [diverse_case(behavior, namespace * 1_000_000 + b * 10_000 + s * 100 + i,
                         (i + s + b) % 4, start)
            for b, behavior in enumerate(behaviors)
            for s, start in enumerate(STARTS) for i in range(per_start)]
