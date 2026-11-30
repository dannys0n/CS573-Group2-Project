"""Classical policies using exactly the same observation as PPO."""
import numpy as np
from environment import Config, unit


def greedy(obs, config=Config()):
    """Move toward the evader's current position."""
    return unit(obs[2:4]-obs[:2]).astype(np.float32)


def predictive(obs, config=Config()):
    """Constant-velocity intercept: solve ||r + vt|| = pursuer_speed*t.

    Uses the earliest nonnegative intercept time; uses the prototype's 0.5 s lookahead if no feasible solution exists. Horizon and arena clipping
    reduce unrealistic extrapolation, but acceleration/turns are ignored.
    """
    r = np.asarray(obs[2:4]-obs[:2], dtype=float)*config.arena_size
    v = np.asarray(obs[6:8], dtype=float)*config.evader_speed
    a = float(v @ v - config.pursuer_speed**2)
    b = float(2*r @ v)
    c = float(r @ r)
    if abs(a) < 1e-10:
        roots = [-c/b] if abs(b) > 1e-10 else []
    else:
        disc = b*b-4*a*c
        roots = [(-b-np.sqrt(disc))/(2*a), (-b+np.sqrt(disc))/(2*a)] if disc >= 0 else []
    valid = [t for t in roots if np.isfinite(t) and t >= 0]
    t = min(min(valid), 3.0) if valid else 0.5
    target = np.clip(obs[2:4]+v*t/config.arena_size, 0, 1)
    return unit(target-obs[:2]).astype(np.float32)
