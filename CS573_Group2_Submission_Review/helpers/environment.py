"""Gymnasium pursuit-evasion environment with shared deterministic dynamics."""
from dataclasses import dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from curriculum import LEVELS, FULL_LEVEL


@dataclass(frozen=True)
class Config:
    """Physical and reward parameters; identical for every pursuer."""
    dt: float = 0.05
    max_steps: int = 1000
    arena_size: float = 3.0
    capture_radius: float = 0.03
    pursuer_speed: float = 0.20
    evader_speed: float = 0.20
    pursuer_acceleration: float = 0.20
    evader_acceleration: float = 0.30
    dodge_distance: float = 0.20
    capture_reward: float = 10.0
    step_penalty: float = 0.01
    progress_weight: float = 2.0
    observation_mode: str = "absolute"
    shaping: str = "difference"
    gamma: float = 0.99


TRAIN_BEHAVIORS = ("random", "away", "lateral")
TEST_BEHAVIORS = (*TRAIN_BEHAVIORS, "zigzag", "dodge")
# Separate diagnostic seeds; fixed interior placements specified before training.
# Positions are world units, not normalized observations. The first dodge pair
# translates the prototype's initial positions by (+1,+1), preserving separation.
CURATED_CASES = (
    ("random", 6_000_000, (0.9, 1.2), (1.7, 1.2), 0.0, "Random heading changes"),
    ("away", 6_000_001, (1.0, 1.5), (1.8, 1.5), 0.0, "Direct escape"),
    ("lateral", 6_000_002, (1.1, 1.1), (1.9, 1.1), 0.0, "Continuous lateral escape"),
    ("zigzag", 6_000_003, (1.0, 1.5), (1.8, 1.5), 0.0, "Unseen zigzag"),
    ("dodge", 6_000_004, (1.1, 1.1), (1.9, 1.1), 0.0, "Prototype dodge, translated start"),
    ("dodge", 6_000_005, (1.4, 1.2), (1.55, 1.2), 0.0, "Prototype dodge, close-range start"),
)
CURATED_BY_SEED = {case[1]: case for case in CURATED_CASES}


def limit(vector, maximum=1.0):
    """Clip Euclidean magnitude, preserving direction."""
    vector = np.asarray(vector, dtype=np.float64)
    return vector * min(1.0, maximum / max(np.linalg.norm(vector), 1e-12))


def unit(vector):
    """Return a unit vector (or zero for a zero-length input)."""
    vector = np.asarray(vector, dtype=np.float64)
    return vector / max(np.linalg.norm(vector), 1e-12)


def heading(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def enhanced_observation(obs, config=Config()):
    """Append normalized features derived exclusively from the original observation.

    Relative velocity and closing speed are scaled by the sum of speed limits.
    Distance is normalized by the arena diagonal. All features lie in [-1, 1].
    """
    obs = np.asarray(obs, dtype=np.float32)
    relative = obs[2:4] - obs[:2]
    velocity = (obs[6:8]*config.evader_speed - obs[4:6]*config.pursuer_speed) / (config.evader_speed + config.pursuer_speed)
    distance = np.linalg.norm(relative)
    closing = -float(relative @ velocity) / max(float(distance), 1e-12)
    return np.clip(np.concatenate((obs, relative, velocity, [distance/np.sqrt(2), closing])), -1, 1).astype(np.float32)


def progress_reward(old_distance, distance, terminated, config):
    """Legacy distance difference or discounted potential shaping.

    Capture is absorbing (zero terminal potential). A time-limit truncation
    is bootstrapped by SB3, so it retains its next-state potential.
    """
    if config.shaping == 'potential':
        return config.progress_weight * (old_distance - config.gamma * (0.0 if terminated else distance))
    return config.progress_weight * (old_distance-distance)


class PursuitEnv(gym.Env):
    """Action: acceleration direction and fraction of maximum in the unit disk.

    Observation: [p_x,p_y,e_x,e_y,p_vx,p_vy,e_vx,e_vy], with positions
    in [0,1] and velocities divided by the corresponding speed limit.
    Training samples scenario seeds below 1,000,000; validation/test use
    explicit, disjoint scenario seeds. Zigzag and proximity-triggered dodge are never trained.
    """
    metadata = {"render_modes": []}

    def __init__(self, behavior="mixed", config=Config(), curriculum=False):
        super().__init__()
        if behavior not in (*TEST_BEHAVIORS, "mixed"):
            raise ValueError(f"Unknown behavior: {behavior}")
        if config.observation_mode not in ("absolute", "enhanced") or config.shaping not in ("difference", "potential"):
            raise ValueError("Invalid observation or shaping mode")
        self.behavior = behavior
        self.cfg = config
        if curriculum and behavior != 'mixed':
            raise ValueError('Curriculum is only for mixed training environments.')
        self.curriculum = curriculum
        self.pending_level = 0 if curriculum else FULL_LEVEL
        self.active_level = self.pending_level
        self.evader_speed_scale = 1.0
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        size = 14 if config.observation_mode == "enhanced" else 8
        self.observation_space = spaces.Box(
            low=np.array([0]*4 + [-1]*(size-4), dtype=np.float32),
            high=np.ones(size, dtype=np.float32), dtype=np.float32)

    def _observation(self):
        c = self.cfg
        obs = np.concatenate((self.p/c.arena_size, self.e/c.arena_size, self.pv/c.pursuer_speed,
                              self.ev/c.evader_speed)).astype(np.float32)
        return enhanced_observation(obs, c) if c.observation_mode == "enhanced" else obs

    def set_curriculum_stage(self, index):
        """Queue a level change; end the old training episode on its next step."""
        if not self.curriculum or not 0 <= index <= FULL_LEVEL:
            raise ValueError('Invalid training curriculum stage.')
        self.pending_level = index

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        scenario_seed = options.get("scenario_seed")
        if scenario_seed is None:
            scenario_seed = int(self.np_random.integers(0, 1_000_000))
        self.scenario_seed = int(scenario_seed)
        self.rng = np.random.default_rng(self.scenario_seed)
        self.active_behavior = (str(np.random.default_rng(self.scenario_seed + 3_000_000).choice(TRAIN_BEHAVIORS))
                                if self.behavior == "mixed" else self.behavior)
        self.active_level = self.pending_level if self.curriculum and self.scenario_seed < 1_000_000 else FULL_LEVEL
        level = LEVELS[self.active_level]
        self.evader_speed_scale = level.speed_scale
        if level.behavior != 'mixed':
            self.active_behavior = level.behavior
        c = self.cfg
        # Central starts with prototype-scale separation, not opposite arena edges.
        center = c.arena_size / 2
        if self.scenario_seed in CURATED_BY_SEED:
            behavior, _, p, e, angle, _ = CURATED_BY_SEED[self.scenario_seed]
            if self.active_behavior != behavior:
                raise ValueError("Diagnostic seed must be paired with its declared behavior")
            self.p, self.e = np.array(p), np.array(e)
            self.base_angle = angle
        else:
            midpoint = self.rng.uniform(center - 0.35, center + 0.35, 2)
            separation = self.rng.uniform(*level.separation)
            offset = heading(self.rng.uniform(-np.pi, np.pi)) * separation / 2
            self.p, self.e = midpoint - offset, midpoint + offset
            self.base_angle = self.rng.uniform(-np.pi, np.pi)
        self.pv = np.zeros(2)
        self.ev = np.zeros(2)
        self.direction = heading(self.base_angle)
        self.p_wall_hits = self.e_wall_hits = 0
        self.steps = 0
        self.finished = False
        return self._observation(), self._info(False)

    def _evader_action(self):
        """Scripted evaders; no learned policy or privileged pursuer input."""
        if self.active_behavior == 'stationary':
            return np.zeros(2)
        if self.active_behavior == 'straight':
            return self.direction
        if self.active_behavior == "random":
            if self.steps % 12 == 0:
                self.direction = heading(self.rng.uniform(-np.pi, np.pi))
            return self.direction
        away = self.e - self.p
        if self.active_behavior == "away":
            return unit(away)
        if self.active_behavior in ("lateral", "dodge"):
            sideways = np.array([-away[1], away[0]])
            turn = -0.98 if self.active_behavior == "dodge" and np.linalg.norm(away) < self.cfg.dodge_distance else 0.98
            # Normalize combined vector; the prototype accidentally exceeded aemax.
            return unit(away + turn * sideways)
        offset = 0.9 if (self.steps // 15) % 2 == 0 else -0.9
        return heading(self.base_angle + offset)

    def _move(self, position, velocity, action, speed, acceleration):
        """Forward Euler acceleration control and reflecting bounded walls."""
        c = self.cfg
        position = position + velocity * c.dt
        velocity = limit(velocity + limit(action) * acceleration * c.dt, speed)
        hits = (position < 0) | (position > c.arena_size)
        velocity[hits] *= -1
        return np.clip(position, 0, c.arena_size), velocity, int(hits.any())

    def _info(self, captured):
        return {"captured": bool(captured), "steps": self.steps,
                "time": self.steps*self.cfg.dt,
                "distance": float(np.linalg.norm(self.p-self.e)),
                "behavior": self.active_behavior, "scenario_seed": self.scenario_seed,
                "pursuer_wall_hits": self.p_wall_hits, "evader_wall_hits": self.e_wall_hits,
                "curriculum_level": self.active_level + 1}

    def step(self, action):
        if self.finished:
            raise RuntimeError("Reset the environment before another step.")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Expected two finite action components.")
        c = self.cfg
        old_distance = np.linalg.norm(self.p-self.e)
        evader_action = self._evader_action()  # Both commands use the old state.
        self.p, self.pv, hits = self._move(self.p, self.pv, action, c.pursuer_speed, c.pursuer_acceleration)
        self.p_wall_hits += hits
        self.e, self.ev, hits = self._move(self.e, self.ev, evader_action, c.evader_speed * self.evader_speed_scale, c.evader_acceleration)
        self.e_wall_hits += hits
        self.steps += 1
        distance = np.linalg.norm(self.p-self.e)
        terminated = bool(distance <= c.capture_radius)
        # Administrative time limit at a training-stage boundary. The final
        # validation/test environments never enable this mechanism.
        switch = self.curriculum and self.pending_level != self.active_level and self.scenario_seed < 1_000_000
        truncated = bool((self.steps >= c.max_steps or switch) and not terminated)
        self.finished = terminated or truncated
        reward = -c.step_penalty + progress_reward(old_distance, distance, terminated, c)
        if terminated:
            reward += c.capture_reward
        info = self._info(terminated)
        info['curriculum_switch'] = bool(switch and not terminated)
        return self._observation(), float(reward), terminated, truncated, info
