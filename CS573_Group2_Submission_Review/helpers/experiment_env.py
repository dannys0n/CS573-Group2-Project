"""V13 experiment environment using V12's integration and pursuit scripts."""
from dataclasses import replace

import gymnasium as gym
import numpy as np

from environment import Config, PursuitEnv, TRAIN_BEHAVIORS, heading, enhanced_observation
from baselines import greedy, predictive

STAGES = ((.14, .22, .45), (.09, .35, .65), (.05, .50, .85), (.03, .60, 1.00))
PHYSICS = Config(progress_weight=0.)
BEHAVIORS = (*TRAIN_BEHAVIORS, "burst-and-turn", "zigzag", "dodge")
OBS_SPACE = gym.spaces.Box(-1., 1., (18,), np.float32)


def classical(policy, obs):
    state = np.array(obs[:8], copy=True)
    state[:4] = (state[:4] + 1) / 2
    return policy(state, PHYSICS)


class ExperimentEnv(PursuitEnv):
    def __init__(self, stage=3, gamma=.9985, stream=0, worker=0, diagnostics=True, reflect_overshoot=False):
        super().__init__()
        self.observation_space = OBS_SPACE
        self.stage = stage
        self.next_stage = stage
        self.gamma = gamma
        self.stream = stream
        self.worker = worker
        self.diagnostics = diagnostics
        self.reflect_overshoot = reflect_overshoot
        self.episode = 0

    def schedule(self, stage):
        self.next_stage = stage

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self.stage = self.next_stage
        radius, low, high = STAGES[self.stage]
        self.cfg = replace(self.cfg, capture_radius=radius)
        if options is None:
            # Match reset quantiles and script randomness by worker and episode.
            options = scenario(self.stream, self.episode * 8 + self.worker,
                               TRAIN_BEHAVIORS[(self.episode + self.worker) % 3])
            self.episode += 1
        self.active_behavior = options["behavior"]
        self.scenario_seed = options["seed"]
        self.rng = np.random.default_rng([self.scenario_seed, 1])
        rng = np.random.default_rng([self.scenario_seed, 0])
        midpoint = rng.uniform(1.15, 1.85, 2)
        delta = heading(rng.uniform(-np.pi, np.pi)) * rng.uniform(low, high) / 2
        self.p, self.e = midpoint - delta, midpoint + delta
        if "positions" in options:
            self.p, self.e = np.asarray(options["positions"], dtype=float)
        self.base_angle = options.get("angle", rng.uniform(-np.pi, np.pi))
        self.direction = heading(self.base_angle)
        self.burst_angle, self.next_turn = self.base_angle, 0
        self.active_level = self.stage
        self.pv, self.ev = np.zeros(2), np.zeros(2)
        self.steps = self.p_wall_hits = self.e_wall_hits = 0
        self.finished = False
        self.dodge_entries = 0
        self.in_dodge = False
        self.wall = [dict(first=None, last=None, bursts=0, previous=None, clearance=1.5)
                     for _ in range(2)]
        self.saturation = self.braking = 0
        distance = float(np.linalg.norm(self.e - self.p))
        self.min_distance = self.swept_min_distance = distance
        self.closest_clearances = [self.clearance(self.p), self.clearance(self.e)]
        self.near_steps = self.post_hit_steps = 0
        return self._observation(), self._info(False)

    @staticmethod
    def clearance(p):
        return float(np.min(np.minimum(p, 3. - p)))

    def _observation(self):
        raw = np.r_[self.p / 3, self.e / 3, self.pv / .2, self.ev / .2]
        obs = enhanced_observation(raw, self.cfg)
        obs[:4] = 2 * obs[:4] - 1
        lead = np.clip((self.e - self.p + .5 * (self.ev - self.pv)) / 3, -1, 1)
        return np.asarray([*obs, *lead, 1 - self.steps / 1000,
                           self.cfg.capture_radius / .14], dtype=np.float32)

    def _evader_action(self):
        if self.active_behavior == "burst-and-turn":
            if self.steps == self.next_turn:
                if self.steps:
                    self.burst_angle += self.rng.choice([-120, -60, 60, 120]) * np.pi / 180
                self.next_turn += int(self.rng.integers(16, 33))
            return heading(self.burst_angle)
        return super()._evader_action()


    def _move(self, position, velocity, action, speed, acceleration):
        displacement = velocity
        moved, velocity, hit = super()._move(position, velocity, action, speed, acceleration)
        if hit and self.reflect_overshoot:
            candidate = position + displacement * self.cfg.dt
            moved = np.where(candidate < 0, -candidate, np.where(candidate > 3, 6 - candidate, candidate))
        return moved, velocity, hit

    def _wall_event(self, agent, old, velocity):
        predicted = old + velocity * self.cfg.dt
        sides = tuple(np.where(predicted < 0, -1, np.where(predicted > 3, 1, 0)))
        entry = self.wall[agent]
        if any(sides):
            if entry["first"] is None:
                entry["first"] = self.steps
            entry["last"] = self.steps
            entry["bursts"] += int(sides != entry["previous"])
            entry["previous"] = sides
        else:
            entry["previous"] = None

    def log_metrics(self):
        info = dict(min_distance=self.min_distance, swept_min_distance=self.swept_min_distance,
                    near_fraction=self.near_steps / max(1, self.steps),
                    evader_post_hit_steps=self.post_hit_steps, dodge_entries=self.dodge_entries,
                    action_saturation=self.saturation, braking_steps=self.braking)
        for i, (name, position) in enumerate((("pursuer", self.p), ("evader", self.e))):
            wall = self.wall[i]
            info.update({f"{name}_first_hit": wall["first"], f"{name}_last_hit": wall["last"],
                         f"{name}_contact_bursts": wall["bursts"],
                         f"{name}_closest_clearance": self.closest_clearances[i],
                         f"{name}_end_clearance": self.clearance(position)})
        return info

    def step(self, action):
        old_p, old_e, old_pv, old_ev = self.p, self.e, self.pv, self.ev
        old_r = old_e - old_p
        old_dist = float(np.linalg.norm(old_r))
        in_dodge = self.active_behavior == "dodge" and old_dist < self.cfg.dodge_distance
        self.dodge_entries += int(in_dodge and not self.in_dodge)
        self.in_dodge = in_dodge
        self.saturation += int(np.linalg.norm(action) >= 1)
        self.braking += int(np.dot(action, old_pv) < 0)
        obs, _, capture, timeout, info = super().step(action)
        if not self.diagnostics:
            done = capture or timeout
            base = -.01 + 10 * capture
            info.update(base_reward=base, stage=self.stage, radius=self.cfg.capture_radius)
            return obs, base + 2 * (old_dist - self.gamma * (0 if done else info["distance"])), done, False, info
        self._wall_event(0, old_p, old_pv)
        self._wall_event(1, old_e, old_ev)
        self.post_hit_steps += int(self.wall[1]["first"] is not None)
        dist = info["distance"]
        self.near_steps += int(dist <= 2 * self.cfg.capture_radius)
        if dist < self.min_distance:
            self.min_distance = dist
            self.closest_clearances = [self.clearance(self.p), self.clearance(self.e)]
        dr = self.e - self.p - old_r
        t = np.clip(-np.dot(old_r, dr) / max(np.dot(dr, dr), 1e-15), 0, 1)
        self.swept_min_distance = min(self.swept_min_distance, float(np.linalg.norm(old_r + t * dr)))
        done = capture or timeout
        base = -.01 + 10 * capture
        shaped = base + 2 * (old_dist - self.gamma * (0 if done else dist))
        info.update(base_reward=base, stage=self.stage, radius=self.cfg.capture_radius)
        if done:
            info.update(self.log_metrics())
        return obs, shaped, done, False, info


def scenario(namespace, index, behavior):
    return {"behavior": behavior, "seed": namespace * 1_000_000 + index}


def panel(namespace, count, behaviors=BEHAVIORS):
    return [scenario(namespace, group * 10_000 + i, behavior)
            for group, behavior in enumerate(behaviors) for i in range(count)]




