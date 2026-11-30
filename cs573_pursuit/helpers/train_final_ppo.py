"""Select and confirm PPO settings before evaluating a sealed pursuit benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys

from runtime import limit_threads
limit_threads()
import numpy as np
import torch
from stable_baselines3 import PPO

from baselines import greedy, predictive
from experiment import BUDGET, ROLLOUT, batch, csv_rows, digest, dump, play, read, summarize, train_job
from replay_clean_evaders import render
from scripted_scenarios import play_cases
from start_scenarios import STARTS
from train_clean_evaders import verify_manifests
from train_speed_sweep import CAPS, FAMILIAR, GAMMA, SpeedScenario, baseline, matched_cases

SETTINGS = {"control": (.0001, 0.), "lr-low": (.00005, 0.),
            "lr-high": (.0002, 0.), "intercept": (.0001, .4)}
HORIZON_SETTINGS = {"control": (.0001, 0., 0.),
                    **{f"horizon-{i}": (.0001, .4, i / 2) for i in range(1, 5)}}
SCREEN_SEEDS = (401, 402, 403)
CONFIRM_SEEDS = (501, 502, 503)
UNFAMILIAR = "figure-eight"
TEST_BEHAVIORS = (*FAMILIAR, UNFAMILIAR)


class DiagnosticScenario(SpeedScenario):
    def __init__(self, *args, shaping_weight=0., prediction_seconds=.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.shaping_weight = shaping_weight
        self.prediction_seconds = prediction_seconds

    def reset(self, **kwargs):
        self.close_passes = self.overshoots = self.stall_steps = self.wall_streak = self.longest_wall_streak = 0
        self.near_approach = False
        return super().reset(**kwargs)

    def interception_potential(self):
        offset = self.e - self.p
        predicted = offset + self.prediction_seconds * (self.ev - self.pv)
        distance = np.linalg.norm(offset)
        weight = max(0., 1. - distance/.4)
        return self.shaping_weight * weight * (distance - np.linalg.norm(predicted))

    def step(self, action):
        shaping = self.shaping_weight != 0.
        previous = self.interception_potential() if shaping else 0.
        if self.diagnostics:
            prior_gap = float(np.linalg.norm(self.e - self.p))
            walls = self.p_wall_hits
        obs, reward, done, truncated, info = super().step(action)
        if shaping:
            reward += self.gamma * (0. if done or truncated else self.interception_potential()) - previous
        if self.diagnostics:
            gap = info["distance"]
            if gap < prior_gap and gap <= .09 and not self.near_approach:
                self.close_passes += 1
                self.near_approach = True
            # Count a retreat beyond the near-capture zone after closing into it.
            if self.near_approach and gap >= .15:
                self.overshoots += 1
                self.near_approach = False
            self.stall_steps += int(self.steps > 20 and np.linalg.norm(self.pv) < .025)
            self.wall_streak = self.wall_streak + 1 if self.p_wall_hits > walls else 0
            self.longest_wall_streak = max(self.longest_wall_streak, self.wall_streak)
            if done or truncated:
                info.update(close_passes=self.close_passes, overshoots=self.overshoots,
                            chaser_stall_seconds=self.stall_steps * self.cfg.dt,
                            longest_chaser_wall_hit_streak=self.longest_wall_streak,
                            failure_type=("captured" if info["captured"] else
                                          "close-pass-retreat" if self.overshoots else
                                          "close-without-capture" if self.min_distance <= .09 else
                                          "never-close"))
        return obs, reward, done, truncated, info


def validation(policy, cases, _stage, _gamma):
    return play_cases(policy, cases, env_factory=DiagnosticScenario)


def run_jobs(script_mode, root, jobs, slots):
    def invoke(job):
        log = root / f"{job}.log"
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, "-B", __file__, script_mode, str(root), job],
                                    stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{job} failed. Read {log}")
        print(f"Finished {job}", flush=True)
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(invoke, jobs))


def train(root, job):
    setting, seed_text, budget_text = job.rsplit("_", 2)
    seed, budget = int(seed_text), int(budget_text)
    trial = root / "training_settings.json"
    settings = read(trial) if trial.exists() else SETTINGS
    rate, weight, *horizon = settings[setting]
    prediction = horizon[0] if horizon else .5
    arm = "ppo-" + setting
    schedule = {160: (80, 120), 320: (160, 240), 344: (80, 160, 220, 260, 300),
                688: (160, 320, 440, 520, 600)}
    checkpoints = schedule.get(budget, ())
    train_job(root, arm, seed, GAMMA, budget, learning_rate=rate,
              checkpoints=checkpoints,
              env_factory=partial(DiagnosticScenario, shaping_weight=weight,
                                  prediction_seconds=prediction),
              validation_rollout=validation)


def rank(rows):
    return float(np.mean([row["macro_capture"] for row in rows])), -float(np.mean([row["capped_seconds"] for row in rows]))


def run(root, slots, smoke, horizon_sweep=False):
    settings = HORIZON_SETTINGS if horizon_sweep else SETTINGS
    root.mkdir(parents=True, exist_ok=False)
    development, final_test = root / "development_manifest.json", root / "test_manifest.json"
    phase_one, phase_two = root / "screen", root / "confirm"
    phase_one.mkdir()
    phase_two.mkdir()
    namespaces = ((211, 212, 213) if smoke else (111, 112, 113)) if horizon_sweep else (
        (191, 192, 193) if smoke else (101, 102, 103))
    for phase in (phase_one, phase_two):
        dump(phase / "training_settings.json", settings)
    screen_panel = matched_cases(namespaces[0], 1 if smoke else 2, FAMILIAR)
    confirm_panel = matched_cases(namespaces[1], 1 if smoke else 3, FAMILIAR)
    test_panel = matched_cases(namespaces[2], 1 if smoke else 5, TEST_BEHAVIORS)
    dump(phase_one / development.name, {"checkpoints": screen_panel})
    dump(phase_two / development.name, {"checkpoints": confirm_panel})
    dump(final_test, test_panel)
    test_hash = digest(final_test)
    screen_seeds = SCREEN_SEEDS[:1] if smoke else SCREEN_SEEDS
    confirm_seeds = CONFIRM_SEEDS[:1] if smoke else CONFIRM_SEEDS
    budget_scale = 2 if horizon_sweep else 1
    screen_budget, confirm_budget = (1, 1) if smoke else (160 * budget_scale, BUDGET * budget_scale)
    dump(root / "protocol.json", dict(settings=settings, horizon_sweep=horizon_sweep, screen_seeds=screen_seeds,
         confirm_seeds=confirm_seeds, screen_transitions=screen_budget*ROLLOUT,
         confirm_transitions=confirm_budget*ROLLOUT, caps=CAPS, starts=STARTS,
         familiar=FAMILIAR, unseen=UNFAMILIAR, sealed_test=test_hash,
         ranking="Mean validation capture rate across seeds, then lower capped time",
         smoke=smoke))
    run_jobs("train", phase_one, [f"{setting}_{seed}_{screen_budget}"
                                 for setting in settings for seed in screen_seeds], slots)
    scores = {setting: [read(phase_one / f"ppo-{setting}-{seed}-{GAMMA}" / "best.json")
                        for seed in screen_seeds] for setting in settings}
    challenger = max((setting for setting in settings if setting != "control"),
                     key=lambda setting: rank(scores[setting]))
    finalists = ("control", challenger)
    dump(root / "selection.json", dict(finalists=finalists, screening=scores))
    print(f"Confirming on new seeds: control and {challenger}", flush=True)
    run_jobs("train", phase_two, [f"{setting}_{seed}_{confirm_budget}"
                                 for setting in finalists for seed in confirm_seeds], slots)
    contenders = {setting: [f"ppo-{setting}-{seed}-{GAMMA}" for seed in confirm_seeds]
                  for setting in finalists}
    confirmation = {setting: [read(phase_two / name / "best.json") for name in names]
                    for setting, names in contenders.items()}
    winner = max(finalists, key=lambda setting: rank(confirmation[setting]))
    names = contenders[winner]
    best = max(names, key=lambda name: rank([read(phase_two / name / "best.json")]))
    dump(root / "selection.json", dict(finalists=finalists, screening=scores,
                                       confirmation=confirmation, setting=winner, checkpoint=best))
    if digest(final_test) != test_hash:
        raise ValueError("Final test manifest changed during training")
    frozen = dict(models={f"confirm/{name}": digest(phase_two / name / "best.zip") for name in names},
                  test_manifest=test_hash, selected=best, setting=winner,
                  source={path.name: digest(path) for path in Path(__file__).parent.glob("*.py")})
    dump(root / "frozen.json", frozen)
    run_jobs("eval", root, ["Greedy", "Predictive", *names], slots)
    report(root, ["Greedy", "Predictive", *names], frozen)
    if not smoke:
        record(root, "curated")


def controllers(root, frozen, names):
    torch.set_num_threads(1)
    available = {"Greedy": lambda cap: batch(partial(baseline, greedy, cap)),
                 "Predictive": lambda cap: batch(partial(baseline, predictive, cap))}
    for name in names:
        if name in available:
            continue
        model = PPO.load(root / "confirm" / name / "best.zip", device="cpu")
        available[name] = lambda cap, model=model: partial(play, model)
    return {name: available[name] for name in names}


def simulate(controller, cases, paths=False):
    rows, tracks = [], []
    for cap, group in groupby(cases, key=lambda case: case["pursuer_cap"]):
        result, trajectories = play_cases(controller(cap), list(group), paths=paths,
                                          env_factory=DiagnosticScenario)
        rows.extend(result)
        if paths:
            tracks.extend(trajectories)
    return rows, tracks


def evaluate(root, name):
    frozen = read(root / "frozen.json")
    verify_manifests(root, frozen)
    controller = controllers(root, frozen, [name])[name]
    rows, _ = simulate(controller, read(root / "test_manifest.json"))
    dump(root / f"test-{name}.json", rows)


def report(root, names, frozen):
    rows = [dict(row, method=name) for name in names for row in read(root / f"test-{name}.json")]
    csv_rows(root / "test_episodes.csv", rows)
    lines = ["# Final pursuit evaluation", "", f"Validation-selected checkpoint: {frozen['selected']}",
             "", "Each cell is captures/attempts and conditional median successful time (seconds).",
             "", "| Chaser cap | Method | " + " | ".join(TEST_BEHAVIORS) + " |",
             "|---:|---|" + "---:|" * len(TEST_BEHAVIORS)]
    for cap in CAPS:
        for name in names:
            cases = [row for row in rows if row["method"] == name and row["pursuer_cap"] == cap]
            stats = summarize(cases)["by_behavior"]
            cells = []
            for behavior in TEST_BEHAVIORS:
                item = stats[behavior]
                t = item["median_success_seconds"]
                cells.append(f"{item['captures']}/{item['attempts']} / " + (f"{t:.2f}" if t is not None else "—"))
            lines.append(f"| {cap:.2f} | {name} | " + " | ".join(cells) + " |")
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    groups = {}
    for name in names:
        for cap in CAPS:
            for behavior in TEST_BEHAVIORS:
                for start in STARTS:
                    key = (name, cap, behavior, start)
                    groups[key] = [row for row in rows if (row["method"], row["pursuer_cap"],
                                                          row["behavior"], row["start_group"]) == key]
    breakdown = []
    for (name, cap, behavior, start), subset in groups.items():
        stats = summarize(subset)["by_behavior"][behavior]
        breakdown.append(dict(method=name, cap=cap, behavior=behavior, start=start, **stats,
                              close_pass_retreat_failures=sum(row["failure_type"] == "close-pass-retreat" for row in subset),
                              close_without_capture_failures=sum(row["failure_type"] == "close-without-capture" for row in subset),
                              never_close_failures=sum(row["failure_type"] == "never-close" for row in subset)))
    csv_rows(root / "test_by_condition.csv", breakdown)
    for phase in ("screen", "confirm"):
        curves = []
        for folder in sorted((root / phase).glob("ppo-*")):
            for line in (folder / "validation.jsonl").read_text(encoding="utf-8").splitlines():
                point = json.loads(line)
                curves.append(dict(run=folder.name, steps=point["transition"], capture=point["macro_capture"],
                                   capped_seconds=point["capped_seconds"]))
        csv_rows(root / f"{phase}_learning_curves.csv", curves)
        plot_curves(root, phase, curves)



def plot_curves(root, phase, curves):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 6), layout="constrained")
    FigureCanvasAgg(figure)
    capture, time = figure.subplots(2, 1, sharex=True)
    from matplotlib import colormaps
    settings = sorted({point["run"].removeprefix("ppo-").rsplit("-", 2)[0] for point in curves})
    colors = {setting: colormaps["tab10"](i) for i, setting in enumerate(settings)}
    runs = sorted({point["run"] for point in curves})
    for run in runs:
        points = [point for point in curves if point["run"] == run]
        setting, seed, _ = run.removeprefix("ppo-").rsplit("-", 2)
        x = [point["steps"] for point in points]
        capture.plot(x, [100*point["capture"] for point in points], ".-", alpha=.7,
                     color=colors[setting], label=f"{setting} / {seed}")
        time.plot(x, [point["capped_seconds"] for point in points], ".-", alpha=.7,
                  color=colors[setting])
    capture.set(ylabel="Capture (%)", ylim=(0, 104), title=f"PPO validation — {phase}")
    capture.legend(ncol=3, fontsize=8)
    time.set(ylabel="Mean capped time (s)", xlabel="Simulator transitions")
    for axis in (capture, time):
        axis.grid(alpha=.2)
    figure.savefig(root / f"{phase}_learning_curves.png", dpi=130)

def record(root, split):
    frozen = read(root / "frozen.json")
    curated = split == "curated"
    cases = (read(root / "confirm" / "development_manifest.json")["checkpoints"]
             if split == "validation" else read(root / "test_manifest.json"))
    if curated:
        cases = [next(case for case in cases if case["behavior"] == behavior and case["pursuer_cap"] == .17
                      and case["start_group"] == "opposite end") for behavior in TEST_BEHAVIORS]

    def load_models(_root, _frozen):
        models = controllers(root, frozen, ["Greedy", "Predictive", frozen["selected"]])
        models[f"Selected PPO ({frozen['setting']})"] = models.pop(frozen["selected"])
        return models

    render(root, split, cases=cases, output=root / f"{split}-replay.mp4",
           speed=1 if curated else 4, load_models=load_models, simulate=simulate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "train", "eval", "record"))
    parser.add_argument("root", type=Path)
    parser.add_argument("job", nargs="?")
    parser.add_argument("--slots", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--horizon-sweep", action="store_true", help="Compare reward horizons with double training budgets.")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "run":
        run(root, args.slots, args.smoke, args.horizon_sweep)
    elif args.mode == "train":
        train(root, args.job)
    elif args.mode == "eval":
        evaluate(root, args.job)
    elif args.job in ("curated", "validation", "test"):
        record(root, args.job)
    else:
        parser.error("record requires curated, validation, or test")
