"""Train speed-conditioned PPO and evaluate a matched chaser-speed sweep."""
import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

from runtime import limit_threads
limit_threads()
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from baselines import greedy, predictive
from experiment import BUDGET, CLASSICS, MAIN_SEEDS, ROLLOUT, batch, csv_rows, digest, dump, play, read, summarize, train_job
from experiment_env import PHYSICS
from scripted_scenarios import ScriptedScenario, play_cases
from start_scenarios import STARTS, diverse_case, diverse_panel
from train_clean_evaders import GAMMA, verify_manifests

FAMILIAR = ("smooth-away", "inner-perimeter", "circle", "directional-weave")
BEHAVIORS = (*FAMILIAR, "zigzag-ping-pong")

CAPS = (.20, .17, .15)
ARM = "speed"
SOURCE = Path(__file__).resolve().parent
OLD_RUN = SOURCE / "runs" / "clean-diverse"


class SpeedScenario(ScriptedScenario):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_space = gym.spaces.Box(-1., 1., (19,), np.float32)

    def reset(self, *, seed=None, options=None):
        if options is None:
            if seed is not None:
                self.episode = 0
            index = self.episode * 8 + self.worker
            scenario_seed = (self.stream + 300) * 1_000_000 + index
            behavior = FAMILIAR[(self.episode + self.worker) % len(FAMILIAR)]
            start = STARTS[(self.episode // len(FAMILIAR) + self.worker) % len(STARTS)]
            cap = CAPS[(self.episode // (len(FAMILIAR) * len(STARTS)) + self.worker) % len(CAPS)]
            orientation = int(np.random.default_rng([scenario_seed, 4]).integers(4))
            options = dict(diverse_case(behavior, scenario_seed, orientation, start), pursuer_cap=cap)
            self.episode += 1
        cap = options["pursuer_cap"]
        if cap not in CAPS:
            raise ValueError(f"Unsupported chaser speed cap: {cap}")
        self.cfg = replace(self.cfg, pursuer_speed=cap)
        self.speed_sum = np.zeros(2)
        self.peak_speed = np.zeros(2)
        self.mouse_faster_steps = 0
        return super().reset(seed=seed, options=options)

    def _observation(self):
        obs = super()._observation()
        # Rebuild the derived relative-velocity features with the fixed .20 scale.
        # The inherited observation interprets the chaser fields against its cap.
        relative_velocity = (self.ev - self.pv) / .40
        relative_position = (self.e - self.p) / 3
        obs[10:12] = relative_velocity
        obs[13] = -np.dot(relative_position, relative_velocity) / max(np.linalg.norm(relative_position), 1e-12)
        return np.append(obs, np.float32(self.cfg.pursuer_speed / .20))

    def _info(self, captured):
        return dict(super()._info(captured), pursuer_cap=self.cfg.pursuer_speed)

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        if self.diagnostics:
            speeds = np.array([np.linalg.norm(self.pv), np.linalg.norm(self.ev)])
            self.speed_sum += speeds
            self.peak_speed = np.maximum(self.peak_speed, speeds)
            self.mouse_faster_steps += int(speeds[1] > speeds[0] + 1e-9)
            if done:
                info.update(chaser_mean_speed=float(self.speed_sum[0]/self.steps),
                            mouse_mean_speed=float(self.speed_sum[1]/self.steps),
                            chaser_peak_speed=float(self.peak_speed[0]),
                            mouse_peak_speed=float(self.peak_speed[1]),
                            mouse_faster_fraction=self.mouse_faster_steps/self.steps)
        return obs, reward, done, truncated, info


def matched_cases(namespace, count, behaviors):
    return [dict(case, pursuer_cap=cap) for cap in CAPS
            for case in diverse_panel(namespace, count, behaviors)]


def validation(policy, cases, stage, gamma):
    assert stage == 3 and gamma == GAMMA
    return play_cases(policy, cases, env_factory=SpeedScenario)


def baseline(policy, cap, obs):
    state = np.array(obs[:8], copy=True)
    state[:4] = (state[:4] + 1) / 2
    return policy(state, replace(PHYSICS, pursuer_speed=cap))


def evaluate_one(root, name):
    torch.set_num_threads(2)
    frozen = read(root / "frozen.json")
    verify_manifests(root, frozen)
    cases = read(root / "test_manifest.json")
    if name in CLASSICS:
        policy = greedy if name == "Greedy" else predictive
    elif name.startswith("frozen-"):
        seed = name.split("-")[1]
        original = f"flat-{seed}-{GAMMA}"
        checkpoint = OLD_RUN / original / "best.zip"
        if digest(checkpoint) != frozen["transfer_models"][original]:
            raise ValueError(f"Original checkpoint changed: {original}")
        model = PPO.load(checkpoint, device="cpu")
        controller = lambda obs: play(model, obs[:, :18].copy())
    else:
        controller = partial(play, PPO.load(root / name / "best.zip", device="cpu"))
    rows = []
    for cap in CAPS:
        action = batch(partial(baseline, policy, cap)) if name in CLASSICS else controller
        selected = [case for case in cases if case["pursuer_cap"] == cap]
        result, _ = play_cases(action, selected, env_factory=SpeedScenario)
        if any(row["chaser_peak_speed"] > cap + 1e-8 or row["mouse_peak_speed"] > .20 + 1e-8 for row in result):
            raise ValueError("Recorded trajectory violated its speed cap")
        rows.extend(dict(row, method=name) for row in result)
    dump(root / f"test-{name}.json", rows)


def report(root, names):
    all_rows = [row for name in names for row in read(root / f"test-{name}.json")]
    csv_rows(root / "test_episodes.csv", all_rows)
    results = {}
    lines = ["# Chaser speed-cap sweep", "",
             "Each cell gives captures/attempts and median successful capture time in seconds.", "",
             "| Chaser cap | Pursuer | " + " | ".join(BEHAVIORS) + " |",
             "|---:|---|" + "---:|" * len(BEHAVIORS)]
    for cap in CAPS:
        results[str(cap)] = {}
        for name in names:
            rows = [row for row in all_rows if row["method"] == name and row["pursuer_cap"] == cap]
            metrics = summarize(rows)
            results[str(cap)][name] = metrics
            for behavior, stats in metrics["by_behavior"].items():
                subset = [row for row in rows if row["behavior"] == behavior]
                for key in ("chaser_mean_speed", "mouse_mean_speed", "mouse_faster_fraction"):
                    stats[key] = float(np.mean([row[key] for row in subset]))
            cells = []
            for behavior in BEHAVIORS:
                item = metrics["by_behavior"][behavior]
                t = item["median_success_seconds"]
                cells.append(f"{item['captures']}/{item['attempts']} / " + (f"{t:.2f}" if t is not None else "--"))
            lines.append(f"| {cap:.2f} | {name} | " + " | ".join(cells) + " |")
    dump(root / "test_summary.json", results)
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    dump(root / "development_manifest.json", {"checkpoints": matched_cases(94, 3, FAMILIAR)})
    dump(root / "test_manifest.json", matched_cases(95, 5, BEHAVIORS))
    test_hash = digest(root / "test_manifest.json")
    transfer_models = read(OLD_RUN / "frozen.json")["models"]
    dump(root / "protocol.json", dict(chaser_caps=CAPS, mouse_cap=.20,
         observation="Original 18 features plus chaser cap divided by .20",
         training_seeds=MAIN_SEEDS, per_seed_transitions=BUDGET * ROLLOUT,
         familiar=FAMILIAR, held_out="zigzag-ping-pong", test_manifest=test_hash,
         transfer_models=transfer_models))
    launch_jobs(root, "train", MAIN_SEEDS, 3)
    model_names = [f"{ARM}-{seed}-{GAMMA}" for seed in MAIN_SEEDS]
    if digest(root / "test_manifest.json") != test_hash:
        raise ValueError("Test manifest changed during training")
    frozen = dict(models={name: digest(root / name / "best.zip") for name in model_names},
                  transfer_models=transfer_models, test_manifest=test_hash,
                  source={path.name: digest(path) for path in SOURCE.glob("*.py")})
    dump(root / "frozen.json", frozen)
    names = [*CLASSICS, *(f"frozen-{seed}" for seed in MAIN_SEEDS), *model_names]
    launch_jobs(root, "evaluate", names, 3)
    report(root, names)


def launch_jobs(root, mode, jobs, slots):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import subprocess
    import sys

    def invoke(job):
        with (root / f"{mode}-{job}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-B", __file__, mode, str(root), str(job)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        return job

    with ThreadPoolExecutor(max_workers=slots) as pool:
        for future in as_completed([pool.submit(invoke, job) for job in jobs]):
            print(f"{mode} finished: {future.result()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "train", "evaluate"))
    parser.add_argument("root", type=Path)
    parser.add_argument("job", nargs="?")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "train":
        train_job(root, ARM, int(args.job), GAMMA, BUDGET,
                  env_factory=SpeedScenario, validation_rollout=validation)
    elif args.mode == "evaluate":
        evaluate_one(root, args.job)
    else:
        run(root)
