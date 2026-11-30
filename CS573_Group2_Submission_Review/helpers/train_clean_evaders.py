"""Train and evaluate the simplified evader benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from statistics import median
import subprocess
import sys

from runtime import limit_threads
limit_threads()
import numpy as np

from experiment import (BUDGET, CHECKPOINTS, CLASSICS, MAIN_SEEDS, ROLLOUT,
                        batch, csv_rows, digest, dump, play, read, summarize, train_job)
from scripted_scenarios import (ScriptedScenario, play_cases, validate_paths)
from fast_render import render_trajectories
from start_scenarios import STARTS, diverse_case, diverse_panel

FAMILIAR = ("smooth-away", "boundary-slide", "circle")
UNFAMILIAR = "zigzag-ping-pong"
BEHAVIORS = (*FAMILIAR, UNFAMILIAR)
GAMMA = .9985


class TrainingScenario(ScriptedScenario):
    def reset(self, *, seed=None, options=None):
        if options is None:
            if seed is not None:
                self.episode = 0
            index = self.episode * 8 + self.worker
            episode_seed = (self.stream + 100) * 1_000_000 + index
            behavior = FAMILIAR[(self.episode + self.worker) % len(FAMILIAR)]
            orientation = int(np.random.default_rng([episode_seed, 4]).integers(4))
            start = STARTS[(self.episode // len(FAMILIAR) + self.worker) % len(STARTS)]
            options = diverse_case(behavior, episode_seed, orientation, start)
            self.episode += 1
        return super().reset(seed=seed, options=options)


def validation_rollout(policy, cases, stage, gamma):
    assert stage == 3 and gamma == GAMMA
    assert all(case["behavior"] in FAMILIAR for case in cases)
    return play_cases(policy, cases)


def verify_manifests(root, frozen):
    if digest(root / "test_manifest.json") != frozen["test_manifest"]:
        raise ValueError("Test manifest changed after freeze")
    for name, sha in frozen["models"].items():
        if digest(root / name / "best.zip") != sha:
            raise ValueError(f"Frozen checkpoint changed: {name}")


def models_for(root, frozen):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(2)
    return {**{name: batch(policy) for name, policy in CLASSICS.items()},
            **{name: partial(play, PPO.load(root / name / "best.zip", device="cpu"))
               for name in frozen["models"]}}


def evaluate_one(root, name):
    frozen = read(root / "frozen.json")
    verify_manifests(root, frozen)
    cases = read(root / "test_manifest.json")
    if name in CLASSICS:
        policy = batch(CLASSICS[name])
    else:
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(2)
        policy = partial(play, PPO.load(root / name / "best.zip", device="cpu"))
    rows, _ = play_cases(policy, cases)
    dump(root / f"test-{name}.json", rows)
    print(name, [summarize(rows)["by_behavior"][b]["captures"] for b in BEHAVIORS])


def render_demos(root):
    frozen = read(root / "frozen.json")
    verify_manifests(root, frozen)
    cases = read(root / "demo_manifest.json")
    models = models_for(root, frozen)
    names = ("Greedy", "Predictive", f"flat-{MAIN_SEEDS[0]}-{GAMMA}")
    replays = [[] for _ in cases]
    for name in names:
        results, tracks = play_cases(models[name], cases, paths=True)
        for target, outcome, path in zip(replays, results, tracks, strict=True):
            target.append((name if name in CLASSICS else "PPO seed 201", outcome, path))
    for index, (case, tracks) in enumerate(zip(cases, replays, strict=True)):
        render_trajectories(tracks, case["behavior"], case["seed"],
                            root / f"{case['behavior']}-{index % len(STARTS) + 1}.mp4", dt=.05, capture_radius=.01,
                            speed=4, dpi=84)


def report(root, names):
    all_rows, metrics = [], {}
    lines = ["# Simplified evader benchmark", "",
             "Cells show captures/attempts and median successful capture time in seconds.", "",
             "| Pursuer | " + " | ".join(BEHAVIORS) + " |",
             "|---|" + "---:|" * len(BEHAVIORS)]
    for name in names:
        rows = read(root / f"test-{name}.json")
        metrics[name] = summarize(rows)
        metrics[name]["by_start"] = {start: summarize([row for row in rows if row["start_group"] == start])
                                      for start in STARTS}
        all_rows.extend(dict(row, method=name) for row in rows)
        cells = []
        for behavior in BEHAVIORS:
            item = metrics[name]["by_behavior"][behavior]
            t = item["median_success_seconds"]
            cells.append(f"{item['captures']}/{item['attempts']} / " + (f"{t:.2f}" if t is not None else "—"))
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    csv_rows(root / "test_episodes.csv", all_rows)
    dump(root / "test_summary.json", metrics)
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def launch(root, mode, jobs, slots):
    def invoke(job):
        with (root / f"{mode}-{job}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-B", __file__, mode, str(root), str(job)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        return job
    with ThreadPoolExecutor(max_workers=slots) as pool:
        for future in as_completed([pool.submit(invoke, job) for job in jobs]):
            print(f"{mode} finished: {future.result()}", flush=True)


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    validation = diverse_panel(81, 8, FAMILIAR)
    dump(root / "development_manifest.json", {"checkpoints": validation})
    dump(root / "test_manifest.json", diverse_panel(82, 15, BEHAVIORS))
    dump(root / "demo_manifest.json", diverse_panel(83, 1, BEHAVIORS))
    csv_rows(root / "path_validation.csv",
             validate_paths([case for case in diverse_panel(84, 1, BEHAVIORS)
                             if case["behavior"] != "smooth-away"]))
    dump(root / "protocol.json", dict(familiar=FAMILIAR, unfamiliar=UNFAMILIAR, gamma=GAMMA,
         start_groups=STARTS, validation_per_start=8, test_per_start=15,
         seeds=MAIN_SEEDS, per_seed_transitions=BUDGET * ROLLOUT, validation_rollouts=CHECKPOINTS,
         selection="Macro capture rate, then lower mean capped time, then earlier checkpoint.",
         test_manifest=digest(root / "test_manifest.json")))
    launch(root, "train", MAIN_SEEDS, 3)
    model_names = [f"flat-{seed}-{GAMMA}" for seed in MAIN_SEEDS]
    frozen = dict(models={name: digest(root / name / "best.zip") for name in model_names},
                  test_manifest=digest(root / "test_manifest.json"),
                  source={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")})
    if frozen["test_manifest"] != read(root / "protocol.json")["test_manifest"]:
        raise ValueError("Test manifest changed during training")
    dump(root / "frozen.json", frozen)
    names = [*CLASSICS, *model_names]
    launch(root, "evaluate", names, 3)
    report(root, names)
    render_demos(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "train", "evaluate", "demo"))
    parser.add_argument("root", type=Path)
    parser.add_argument("job", nargs="?")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "train":
        train_job(root, "flat", int(args.job), GAMMA, BUDGET,
                  env_factory=TrainingScenario, validation_rollout=validation_rollout)
    elif args.mode == "evaluate":
        evaluate_one(root, args.job)
    elif args.mode == "demo":
        render_demos(root)
    else:
        run(root)


if __name__ == "__main__":
    main()
