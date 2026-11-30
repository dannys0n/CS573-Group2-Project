"""Independent scripted-evader checks using frozen V13 controllers."""
import argparse

from functools import partial
from pathlib import Path

from runtime import limit_threads
limit_threads()
import numpy as np
import torch
from stable_baselines3 import PPO

from environment import limit
from evader_paths import perimeter, directional_weave, figure_eight
from experiment import CLASSICS, batch, csv_rows, digest, dump, play, read, summarize
from experiment_env import ExperimentEnv
from fast_render import render_trajectories

PATTERNS = ("boundary-slide", "circle", "zigzag-ping-pong", "smooth-away")
DT = .05
HORIZON = 1000


def reference(pattern, t):
    """Analytic paths in the 3-unit arena, including reference velocity."""
    if pattern == "figure-eight":
        return figure_eight(t)
    if pattern == "inner-perimeter":
        return perimeter(t)
    if pattern == "directional-weave":
        return directional_weave(t)
    if pattern == "boundary-slide":
        w = 2 * np.pi / 48
        return np.array([1.5 - 1.16 * np.cos(w*t), .16]), np.array([1.16*w*np.sin(w*t), 0.])
    if pattern == "circle":
        w = .16 / .85
        return (1.5 + .85*np.array([np.cos(w*t), np.sin(w*t)]),
                .16*np.array([-np.sin(w*t), np.cos(w*t)]))
    if pattern == "smooth-away":
        return np.array([2.15, 1.5]), np.zeros(2)
    w = 2 * np.pi / 55
    z = 2 * np.pi / 11
    return (np.array([1.5 - 1.26*np.cos(w*t), 1.5 + .19*np.cos(z*t)]),
            np.array([1.26*w*np.sin(w*t), -.19*z*np.sin(z*t)]))


def rotation(quarter_turns):
    matrices = (((1, 0), (0, 1)), ((0, -1), (1, 0)),
                ((-1, 0), (0, -1)), ((0, 1), (-1, 0)))
    return np.asarray(matrices[quarter_turns % 4])


class ScriptedScenario(ExperimentEnv):
    def reset(self, *, seed=None, options=None):
        self.pattern = options["behavior"]
        self.start_group = options.get("start_group")
        self.escape_rule = options.get("escape_rule", "legacy")
        self.start_distance = options.get("start_distance")
        self.orientation = rotation(options["orientation"])
        self.phase = options["phase"]
        start, _ = self.target(0.)
        offset = np.asarray(options["offset"])
        return super().reset(seed=seed, options=dict(options, positions=[start + offset, start]))

    def _info(self, captured):
        info = super()._info(captured)
        if self.start_group is not None:
            info.update(start_group=self.start_group, start_distance=self.start_distance)
        return info

    def target(self, t):
        p, v = reference(self.pattern, t + self.phase)
        return self.orientation @ (p - 1.5) + 1.5, self.orientation @ v

    def _evader_action(self):
        if self.pattern == "smooth-away":
            return self.smooth_escape()
        pos, vel = self.target(self.steps * DT)
        # Reference tracking uses only the clock and the evader's own state.
        desired_velocity = limit(vel + (pos - self.e) / .75, .18)
        return limit((desired_velocity - self.ev) / (.40 * self.cfg.evader_acceleration))


    def smooth_escape(self):
        """Flee directly in the interior, then steer along the boundary."""
        away = self.e - self.p
        away /= max(np.linalg.norm(away), 1e-12)
        radial = self.e - 1.5
        distance = np.linalg.norm(radial)
        clearance = self.clearance(self.e)
        blend = np.clip((.55 - clearance) / .30, 0., 1.)
        blend = blend * blend * (3 - 2 * blend)
        tangent = np.array([-radial[1], radial[0]]) / max(distance, 1e-12)
        wall_heading = tangent - .45 * radial / max(distance, 1e-12)
        if self.escape_rule == "heading":
            # Turn between headings without averaging away the target speed.
            turn = np.arctan2(away[0] * wall_heading[1] - away[1] * wall_heading[0],
                              np.dot(away, wall_heading))
            angle = np.arctan2(away[1], away[0]) + blend * turn
            velocity = .17 * np.array([np.cos(angle), np.sin(angle)])
        else:
            velocity = .17 * ((1 - blend) * away + blend * wall_heading)
        # Reduce outward drift before the wall, including at corners.
        velocity = np.clip(velocity, -np.maximum(0., self.e - .12),
                           np.maximum(0., 2.88 - self.e))
        return limit((velocity - self.ev) / (.45 * self.cfg.evader_acceleration))

def make_case(pattern, seed, orientation, phase=None):
    rng = np.random.default_rng(seed)
    if phase is None:
        phase = float(rng.uniform(0, 5))
    start, _ = reference(pattern, phase)
    start = rotation(orientation) @ (start - 1.5) + 1.5
    inward = (1.5 - start) / np.linalg.norm(1.5 - start)
    transverse = np.array([-inward[1], inward[0]])
    distance = float(rng.uniform(.65, .90))
    angle = float(rng.uniform(-.3, .3))
    offset = distance * (inward*np.cos(angle) + transverse*np.sin(angle))
    return dict(behavior=pattern, seed=seed, orientation=orientation,
                phase=phase, offset=offset.tolist())


def cases_for(split, count):
    namespace = {"validation": 61, "test": 62, "demo": 63}[split]
    return [make_case(pattern, namespace * 1_000_000 + group * 10_000 + i,
                      i % 4, phase=0. if split == "demo" else None)
            for group, pattern in enumerate(PATTERNS) for i in range(count)]



def validate_paths(cases):
    rows = []
    for case in cases:
        left, right = ScriptedScenario(), ScriptedScenario()
        left.reset(options=case)
        right.reset(options=case)
        start = left.e.copy()
        track = [start]
        speed, accel, wall_hits = 0., 0., 0
        for _ in range(HORIZON):
            previous = left.ev.copy()
            left.p, right.p = np.array([.01, .01]), np.array([2.99, 2.99])
            left.pv, right.pv = np.array([.1, 0.]), np.array([0., -.12])
            action = left._evader_action()
            assert np.array_equal(action, right._evader_action())
            for env in (left, right):
                env.e, env.ev, hit = env._move(env.e, env.ev, action, .2, .3)
                env.steps += 1
            assert np.array_equal(left.e, right.e)
            wall_hits += hit
            speed = max(speed, float(np.linalg.norm(left.ev)))
            accel = max(accel, float(np.linalg.norm(left.ev - previous)/DT))
            track.append(left.e.copy())
        xy = np.asarray(track)
        local = (xy - 1.5) @ left.orientation + 1.5
        if case["behavior"] == "boundary-slide":
            assert np.max(np.abs(local[:, 1] - .16)) < .001 and np.ptp(local[:, 0]) > 2.2
        elif case["behavior"] == "circle":
            angles = np.unwrap(np.arctan2(local[:, 1] - 1.5, local[:, 0] - 1.5))
            assert angles[-1] - angles[0] > 2*np.pi and np.max(np.abs(np.linalg.norm(local - 1.5, axis=1) - .85)) < .12
        else:
            assert np.ptp(local[:, 0]) > 2.35 and np.ptp(local[:, 1]) > .32
            dx = np.diff(local[:, 0])
            assert dx[dx > 0].sum() > 1.7 and -dx[dx < 0].sum() > 1.7
        assert wall_hits == 0 and speed <= .20 + 1e-12 and accel <= .30 + 1e-12
        rows.append(dict(case, peak_speed=speed, peak_acceleration=accel, wall_hits=wall_hits,
                         track_length=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())))
    return rows


def play_cases(policy, cases, paths=False, env_factory=ScriptedScenario):
    envs = [env_factory() for _ in cases]
    obs = [env.reset(options=case)[0] for env, case in zip(envs, cases)]
    tracks = [[(value[:4] + 1) / 2] for value in obs] if paths else None
    active = list(range(len(cases)))
    scores = [None] * len(cases)
    base = np.zeros(len(cases))
    shaped = np.zeros(len(cases))
    while active:
        next_active = []
        for i, action in zip(active, policy(np.stack([obs[j] for j in active])), strict=True):
            obs[i], reward, done, _, row = envs[i].step(action)
            base[i] += row["base_reward"]
            shaped[i] += reward
            if paths:
                tracks[i].append((obs[i][:4] + 1) / 2)
            if done:
                scores[i] = dict(row, base_return=float(base[i]), shaped_return=float(shaped[i]))
            else:
                next_active.append(i)
        active = next_active
    return scores, tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, output = args.frozen_run, args.output
    output.mkdir(parents=True, exist_ok=False)
    validation, test, demo = cases_for("validation", 12), cases_for("test", 40), cases_for("demo", 1)
    dump(output / "scenarios.json", dict(validation=validation, test=test, demo=demo))
    validation_rows = validate_paths([case for case in validation if case["behavior"] != "smooth-away"])
    demo_rows = validate_paths([case for case in demo if case["behavior"] != "smooth-away"])
    csv_rows(output / "path_validation.csv", validation_rows + demo_rows)
    print(f"Validated {len(validation_rows) + len(demo_rows)} complete paths", flush=True)

    torch.set_num_threads(2)
    frozen = read(root / "frozen.json")
    controllers = {name: batch(policy) for name, policy in CLASSICS.items()}
    for name, sha in frozen["models"].items():
        path = root / name / "best.zip"
        if digest(path) != sha:
            raise ValueError(f"Frozen model hash mismatch: {name}")
        controllers[name] = partial(play, PPO.load(path, device="cpu"))
    all_rows, summary = [], {}
    replays = [[] for _ in demo]
    for name, policy in controllers.items():
        rows, _ = play_cases(policy, test)
        summary[name] = summarize(rows)
        all_rows.extend(dict(row, method=name) for row in rows)
        print(name, [summary[name]["by_behavior"][p]["captures"] for p in PATTERNS], flush=True)
        if name in CLASSICS or "-201-" in name:
            outcomes, tracks = play_cases(policy, demo, paths=True)
            label = "PPO " + name.split("-")[0] if "-201-" in name else name
            for entries, result, path in zip(replays, outcomes, tracks, strict=True):
                entries.append((label, result, path))
    csv_rows(output / "test_episodes.csv", all_rows)
    dump(output / "summary.json", summary)
    for records, case in zip(replays, demo, strict=True):
        render_trajectories(records, case["behavior"], case["seed"],
                            output / f"{case['behavior']}.mp4", dt=DT,
                            capture_radius=.03 / 3, speed=4, dpi=84)
    for pattern in PATTERNS[:3]:
        case = next(item for item in demo if item["behavior"] == pattern)
        env = ScriptedScenario()
        env.reset(options=case)
        points = [env.e / 3]
        for tick in range(HORIZON):
            env.steps = tick
            env.e, env.ev, _ = env._move(env.e, env.ev, env._evader_action(), .2, .3)
            points.append(env.e / 3)
        np.save(output / f"{pattern}-path.npy", points)


if __name__ == "__main__":
    main()
