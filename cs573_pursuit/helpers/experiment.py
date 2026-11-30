"""Run the paired V13 pursuit-evasion experiment and persist its evidence."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import subprocess
import sys

from runtime import limit_threads
limit_threads()
import numpy as np

from experiment_env import (
    BEHAVIORS, PHYSICS, STAGES, TRAIN_BEHAVIORS, ExperimentEnv,
    classical, greedy, panel, predictive, scenario,
)
from environment import limit

ROLLOUT = 2048
BUDGET = 344
CHECKPOINTS = (220, 260, 300, 344)
MAIN_SEEDS = (201, 202, 203)
GAMMAS = (.997, .9985)
CLASSICS = {"Greedy": partial(classical, greedy),
            "Predictive": partial(classical, predictive)}
SOURCE = Path(__file__).resolve().parent


def dump(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2), encoding="utf-8")
    pending.replace(path)


def append_json(path, record):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def batch(policy):
    return lambda observations: np.stack([policy(obs) for obs in observations])


def play(model, observations):
    return model.predict(observations, deterministic=True)[0]


def rollout(policy, cases, stage=3, gamma=.9985, paths=False, reflect_overshoot=False):
    envs = [ExperimentEnv(stage, gamma, reflect_overshoot=reflect_overshoot) for _ in cases]
    obs = [env.reset(options=case)[0] for env, case in zip(envs, cases)]
    recorded = [[item[:4].copy()] for item in obs] if paths else None
    completed = [None] * len(cases)
    shaped_returns = np.zeros(len(cases))
    base_returns = np.zeros(len(cases))
    active = list(range(len(cases)))
    while active:
        pending = []
        for index, action in zip(active, policy(np.stack([obs[i] for i in active]))):
            item, reward, done, _, info = envs[index].step(action)
            obs[index] = item
            shaped_returns[index] += reward
            base_returns[index] += info["base_reward"]
            if paths:
                recorded[index].append(item[:4].copy())
            if done:
                last_hit = info["evader_last_hit"]
                info.update(base_return=float(base_returns[index]),
                            shaped_return=float(shaped_returns[index]),
                            capture_within_one_second_of_evader_hit=bool(
                                info["captured"] and last_hit is not None and info["steps"] - last_hit <= 20))
                completed[index] = info
            else:
                pending.append(index)
        active = pending
    return completed, recorded


def summarize(rows):
    results = {}
    for behavior in dict.fromkeys(row["behavior"] for row in rows):
        selected = [row for row in rows if row["behavior"] == behavior]
        times = [row["time"] for row in selected if row["captured"]]
        results[behavior] = {
            "attempts": len(selected), "captures": len(times),
            "capture_rate": len(times) / len(selected),
            "median_success_seconds": float(np.median(times)) if times else None,
            "capped_seconds": float(np.mean([row["time"] for row in selected])),
            "mean_base_return": float(np.mean([row["base_return"] for row in selected])),
            "mean_shaped_return": float(np.mean([row["shaped_return"] for row in selected])),
        }
    return dict(by_behavior=results,
                macro_capture=float(np.mean([item["capture_rate"] for item in results.values()])),
                capped_seconds=float(np.mean([item["capped_seconds"] for item in results.values()])))


def steering_check(obs):
    aim = CLASSICS["Predictive"](obs)
    velocity = obs[4:6] * PHYSICS.pursuer_speed
    return limit((aim * PHYSICS.pursuer_speed - velocity) / (.5 * PHYSICS.pursuer_acceleration))


def preflight(root, manifests, v12=None):
    config = PHYSICS
    env = ExperimentEnv()
    p, e, pv, ev = np.array([1., 1.]), np.array([1.8, 1.]), np.zeros(2), np.zeros(2)
    action = np.array([1., 0.])
    for _ in range(20):
        p, pv, _ = env._move(p, pv, action, .2, .2)
        e, ev, _ = env._move(e, ev, action, .2, .3)
    assert np.isclose(e[0] - p[0], .83325)
    p, v, hit = env._move(np.array([2.999, 2.999]), np.array([.1, .1]),
                          np.array([1., 1.]), .2, .2)
    assert hit and np.all(p == 3) and np.all(v < 0) and np.linalg.norm(v) <= .2
    _, v, _ = env._move(np.ones(2), np.zeros(2), np.ones(2), .2, .2)
    assert np.isclose(np.linalg.norm(v), .2 * config.dt)
    case = dict(scenario(33, 0, "stationary"), positions=[[1., 1.], [1.8, 1.]])
    toy = [case, dict(case, behavior="away"), dict(case, behavior="straight")]
    initial = env.reset(options=case)[0]
    assert env.observation_space.contains(initial)
    assert np.array_equal(initial, env.reset(options=case)[0])
    toy_rows, _ = rollout(batch(CLASSICS["Greedy"]), toy)
    assert toy_rows[0]["captured"] and toy_rows[0]["evader_wall_hits"] == 0
    assert 4 < toy_rows[0]["time"] < 5
    assert toy_rows[1]["captured"] and toy_rows[1]["evader_wall_hits"] >= 1
    assert all(row["swept_min_distance"] <= row["min_distance"] + 1e-12 for row in toy_rows)
    controllers = {name: batch(policy) for name, policy in CLASSICS.items()}
    controllers["Acceleration-aware"] = batch(steering_check)
    if v12 and v12.is_file():
        from stable_baselines3 import PPO

        import torch
        torch.set_num_threads(2)
        model = PPO.load(v12, device="cpu")
        def legacy(obs):
            state = obs[:, :14].copy()
            state[:, :4] = (state[:, :4] + 1) / 2
            return play(model, state)
        controllers["Frozen V12 shaped"] = legacy
    crossing = dict(case, behavior="straight", angle=float(np.pi / 2),
                    positions=[[1., 1.], [1.4, .6]])
    crossed, _ = rollout(batch(CLASSICS["Predictive"]), [crossing])
    assert crossed[0]["swept_min_distance"] <= crossed[0]["min_distance"] + 1e-12
    sensitivity = {}
    sensitivity_cases = panel(37, 8, TRAIN_BEHAVIORS)
    for name, policy in controllers.items():
        sensitivity[name] = {}
        for mode in ("clip", "reflect_overshoot"):
            rows, _ = rollout(policy, sensitivity_cases, reflect_overshoot=mode == "reflect_overshoot")
            sensitivity[name][mode] = summarize(rows)
            for row in rows:
                append_json(root / "boundary_sensitivity.jsonl", dict(row, method=name, wall_rule=mode))
    dump(root / "boundary_sensitivity.json", sensitivity)
    totals = []
    for stage in range(4):
        by_method = {}
        for name, policy in controllers.items():
            rows, _ = rollout(policy, manifests["preflight"], stage)
            by_method[name] = summarize(rows)
            for row in rows:
                append_json(root / "preflight_episodes.jsonl", dict(row, method=name))
        totals.append(by_method)
        print(f"Preflight stage {stage + 1}: " +
              ", ".join(f"{name} {scores['macro_capture']:.0%}"
                        for name, scores in by_method.items()), flush=True)
    weak = [(stage + 1, behavior) for stage, methods in enumerate(totals)
            for behavior in TRAIN_BEHAVIORS
            if max(m["by_behavior"][behavior]["captures"] for m in methods.values()) < 5]
    dump(root / "preflight.json", dict(toy=toy_rows, stages=totals, below_floor=weak))
    return weak


def train_job(root, arm, seed, gamma, job_budget, smoke=False, env_factory=ExperimentEnv, validation_rollout=rollout, learning_rate=.0001, checkpoints=CHECKPOINTS):
    import platform
    from importlib.metadata import version
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    torch.set_num_threads(2)
    path = root / f"{arm}-{seed}-{gamma}"
    path.mkdir()
    manifests = read(root / "development_manifest.json")
    source_panel = manifests["pilot"] if arm == "pilot" else manifests["checkpoints"]
    if smoke:
        source_panel = source_panel[:2]
    initial = 0 if arm == "curriculum" else 3
    vec = DummyVecEnv([partial(env_factory, initial, gamma, seed + 10, worker, diagnostics=False)
                       for worker in range(8)])
    job_config = dict(arm=arm, seed=seed, gamma=gamma, rollouts=job_budget,
                      requested_transitions=job_budget * ROLLOUT, rollout_size=ROLLOUT,
                      stages=STAGES, physics=vars(PHYSICS), environments=8,
                      n_steps=256, batch=128, epochs=10, layers=[128, 128],
                      learning_rate=learning_rate, clip=.2, gae=.95, entropy=.001,
                      value_coefficient=.5, max_grad_norm=.5, torch_threads=2,
                      development_manifest=digest(root / "development_manifest.json"),
                      python=platform.python_version(),
                      packages={name: version(name) for name in ("numpy", "gymnasium", "torch", "stable-baselines3")})
    dump(path / "config.json", job_config)

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.exposure = np.zeros((8, 4), dtype=int)
            self.best = (-1., float("-inf"))
            self.best_step = None
            self.base = np.zeros(8)
            self.shaped = np.zeros(8)
            self.clipped = np.zeros(8, dtype=int)

        def _on_step(self):
            for worker, info in enumerate(self.locals["infos"]):
                self.exposure[worker, info["stage"]] += 1
                self.base[worker] += info["base_reward"]
                self.shaped[worker] += self.locals["rewards"][worker]
                self.clipped[worker] += int(np.any(np.abs(self.locals["actions"][worker]) > 1))
                if self.locals["dones"][worker]:
                    append_json(path / "training_episodes.jsonl", dict(
                        {key: value for key, value in info.items() if key != "terminal_observation"},
                        transition=self.num_timesteps, worker=worker,
                        base_return=float(self.base[worker]), shaped_return=float(self.shaped[worker]),
                        clipped_action_steps=int(self.clipped[worker])))
                    self.base[worker] = self.shaped[worker] = self.clipped[worker] = 0
            return True

        def assess(self, cases, stage, kind, select=False):
            rows, _ = validation_rollout(partial(play, self.model), cases, stage, gamma)
            score = summarize(rows)
            record = dict(score, stage=stage + 1, kind=kind, transition=self.num_timesteps,
                          worker_stage_exposure=self.exposure.tolist())
            append_json(path / "validation.jsonl", record)
            for row in rows:
                append_json(path / "validation_episodes.jsonl",
                            dict(row, transition=self.num_timesteps, kind=kind))
            rank = (score["macro_capture"], -score["capped_seconds"])
            if select and rank > self.best:
                self.best, self.best_step = rank, self.num_timesteps
                self.model.save(path / "best")
                dump(path / "best.json", dict(record, model_sha256=digest(path / "best.zip")))
            print(f"{path.name} {self.num_timesteps:,} {kind}: {rank[0]:.1%}", flush=True)

        def _on_rollout_start(self):
            update = self.num_timesteps // ROLLOUT
            if update and update % 20 == 0:
                dump(path / "progress.json", dict(transitions=self.num_timesteps, total=job_budget * ROLLOUT,
                                                worker_stage_exposure=self.exposure.tolist()))
            if arm == "curriculum" and update in (40, 80, 120):
                stage = update // 40 - 1
                cases = manifests["stage"] if not smoke else manifests["stage"][:2]
                self.assess(cases, stage, "active-stage")
                vec.env_method("schedule", stage + 1)
                append_json(path / "curriculum.jsonl", dict(
                    transition=self.num_timesteps, scheduled_stage=stage + 2,
                    worker_stage_exposure=self.exposure.tolist()))
            if arm != "pilot" and update in checkpoints:
                self.assess(source_panel, 3, "selection", select=True)

        def _on_training_end(self):
            self.assess(source_panel, 3, "selection", select=True)
            dump(path / "completed.json", dict(actual_transitions=self.num_timesteps,
                 best_transition=self.best_step, worker_stage_exposure=self.exposure.tolist()))
            self.model.save(path / "last")

    try:
        model = PPO("MlpPolicy", vec, n_steps=256, batch_size=128, n_epochs=10,
                    learning_rate=learning_rate, gamma=gamma, gae_lambda=.95, ent_coef=.001,
                    clip_range=.2, vf_coef=.5, max_grad_norm=.5,
                    policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}},
                    seed=seed, device="cpu")
        model.learn(total_timesteps=job_budget * ROLLOUT, callback=Progress())
    finally:
        vec.close()


def csv_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(root, frozen):
    from stable_baselines3 import PPO

    assert digest(root / "test_manifest.json") == frozen["test_manifest"]
    cases = read(root / "test_manifest.json")
    models = {name: batch(controller) for name, controller in CLASSICS.items()}
    for name, identifier in frozen["models"].items():
        path = root / name / "best.zip"
        assert digest(path) == identifier
        models[name] = partial(play, PPO.load(path, device="cpu"))
    all_rows, scores = [], {}
    for name, model in models.items():
        rows, _ = rollout(model, cases, gamma=frozen["gamma"])
        scores[name] = summarize(rows)
        all_rows.extend(dict(row, method=name) for row in rows)
        print(f"Locked test {name}: {scores[name]['macro_capture']:.1%}", flush=True)
    csv_rows(root / "test_episodes.csv", all_rows)
    dump(root / "test_summary.json", scores)
    return all_rows


def parallel_jobs(root, jobs, slots, smoke):
    def job(args):
        arm, seed, gamma, budget = args
        log = root / f"log-{arm}-{seed}-{gamma}.txt"
        with log.open("w", encoding="utf-8") as stream:
            command = [sys.executable, "-B", __file__, "job", str(root), arm,
                       str(seed), str(gamma), str(budget)]
            if smoke:
                command.append("--smoke")
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print(f"Finished {arm}, seed {seed}, gamma {gamma}", flush=True)
    with ThreadPoolExecutor(max_workers=slots) as executor:
        list(executor.map(job, jobs))


def pipeline(root, slots, v12, smoke):
    root.mkdir(parents=True, exist_ok=False)
    count = 2 if smoke else 100
    manifest = dict(preflight=panel(31, 30, TRAIN_BEHAVIORS),
                    pilot=panel(34, 24, TRAIN_BEHAVIORS),
                    checkpoints=panel(35, 48, TRAIN_BEHAVIORS),
                    stage=panel(36, 24, TRAIN_BEHAVIORS))
    dump(root / "development_manifest.json", manifest)
    test = panel(49 if smoke else 41, count)
    dump(root / "test_manifest.json", test)
    if not smoke:
        weak = preflight(root, manifest, v12)
        if weak:
            raise SystemExit(f"Preflight requires review below feasibility floor: {weak}")
    pilot_jobs = [("pilot", seed, gamma, 2 if smoke else 50)
                  for seed in (101, 102) for gamma in GAMMAS]
    parallel_jobs(root, pilot_jobs, slots, smoke)
    scores = {f"{seed}-{gamma}": read(root / f"pilot-{seed}-{gamma}" / "best.json")
              for _, seed, gamma, _ in pilot_jobs}
    differences = {str(seed): scores[f"{seed}-{GAMMAS[0]}"]["macro_capture"] -
                              scores[f"{seed}-{GAMMAS[1]}"]["macro_capture"]
                   for seed in (101, 102)}
    gamma = GAMMAS[0] if min(differences.values()) >= .05 - 1e-12 else GAMMAS[1]
    dump(root / "tournament.json", dict(checkpoints=scores, paired_differences=differences,
         selected_gamma=gamma, selection_rule="Choose .997 only with at least +5 pp on both seeds."))
    jobs = [(arm, seed, gamma, 2 if smoke else BUDGET)
            for seed in (MAIN_SEEDS[:1] if smoke else MAIN_SEEDS)
            for arm in ("curriculum", "flat")]
    parallel_jobs(root, jobs, slots, smoke)
    frozen = dict(gamma=gamma, test_manifest=digest(root / "test_manifest.json"),
                  models={name: digest(root / name / "best.zip")
                          for arm, seed, discount, _ in jobs
                          for name in [f"{arm}-{seed}-{discount}"]},
                  source={p.name: digest(p) for p in sorted(SOURCE.glob("*.py"))},
                  smoke=smoke)
    dump(root / "frozen.json", frozen)
    evaluate(root, frozen)
    if not smoke:
        from report import write_report
        write_report(root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run", "preflight", "job", "demo"))
    parser.add_argument("root", type=Path)
    parser.add_argument("job", nargs="*")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--slots", type=int, default=3)
    parser.add_argument("--v12", type=Path)

    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "job":
        arm, seed, gamma, budget = args.job
        train_job(root, arm, int(seed), float(gamma), int(budget), args.smoke)
    elif args.mode == "preflight":
        root.mkdir(parents=True, exist_ok=False)
        weak = preflight(root, {"preflight": panel(31, 30, TRAIN_BEHAVIORS)}, args.v12)
        print(f"Below floor: {weak}", flush=True)
    elif args.mode == "demo":
        from demo import render
        render(root, args.job[0])
    else:
        pipeline(root, args.slots, args.v12, args.smoke)


if __name__ == "__main__":
    main()





