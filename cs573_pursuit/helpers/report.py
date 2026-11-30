"""Write experiment summaries with paired, scenario-level uncertainty."""
import csv
import json
from statistics import median

import numpy as np

from experiment import BEHAVIORS, MAIN_SEEDS, dump, read


def write_report(root):
    with (root / "test_episodes.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    by_method = {}
    for row in rows:
        by_method.setdefault(row["method"], {})[int(row["scenario_seed"])] = row
    method_report = {}
    for name, records in by_method.items():
        entries = list(records.values())
        behavior_report = {}
        for behavior in BEHAVIORS:
            group = [row for row in entries if row["behavior"] == behavior]
            wins = [row for row in group if row["captured"] == "True"]
            distances = [float(row["evader_end_clearance"]) for row in wins]
            behavior_report[behavior] = {
                "captures": len(wins),
                "attempts": len(group),
                "median_success_seconds": median(float(row["time"]) for row in wins) if wins else None,
                "capped_seconds": float(np.mean([float(row["time"]) for row in group])),
                "capture_before_wall_hit": sum(not row["evader_first_hit"] for row in wins),
                "capture_after_or_at_wall_hit": sum(bool(row["evader_first_hit"]) for row in wins),
                "capture_within_one_second_of_hit": sum(row["capture_within_one_second_of_evader_hit"] == "True" for row in wins),
                "evader_clearance_counts": [sum(x <= .06 for x in distances),
                                           sum(.06 < x <= .20 for x in distances),
                                           sum(x > .20 for x in distances)],
                "post_hit_exposure_seconds": .05 * sum(int(row["evader_post_hit_steps"]) for row in group),
                "pre_hit_exposure_seconds": .05 * sum(int(row["steps"]) - int(row["evader_post_hit_steps"])
                                                       for row in group),
            }
        method_report[name] = behavior_report

    def paired(left, right):
        result, primary = {}, []
        for behavior in BEHAVIORS:
            keys = sorted(key for key, row in by_method[left].items() if row["behavior"] == behavior)
            a, b = ([by_method[method][key] for key in keys] for method in (left, right))
            wins_a, wins_b = (np.array([row["captured"] == "True" for row in values])
                              for values in (a, b))
            both = wins_a & wins_b
            differences = wins_a.astype(float) - wins_b
            if behavior in BEHAVIORS[:4]:
                primary.append(differences)
            result[behavior] = dict(
                capture_difference=float(differences.mean()), mutual_captures=int(both.sum()),
                median_paired_time_difference=float(np.median([
                    float(x["time"]) - float(y["time"])
                    for x, y, mutual in zip(a, b, both) if mutual])) if any(both) else None,
            )
        return result, np.stack(primary)

    gamma = read(root / "frozen.json")["gamma"]
    rng = np.random.default_rng(941)
    comparisons, curriculum_effects = {}, []
    for seed in MAIN_SEEDS:
        left, right = f"curriculum-{seed}-{gamma}", f"flat-{seed}-{gamma}"
        per_behavior, deltas = paired(left, right)
        curriculum_effects.append(deltas)
        comparisons[str(seed)] = {"curriculum_vs_flat": per_behavior,
                                  "primary_macro_difference": float(deltas.mean())}
        for arm in (left, right):
            for baseline in ("Greedy", "Predictive"):
                per_behavior, differences = paired(arm, baseline)
                comparisons[str(seed)][f"{arm}_vs_{baseline}"] = {
                    "by_behavior": per_behavior, "primary_macro_difference": float(differences.mean())}
    averaged = np.mean(curriculum_effects, axis=0)
    indices = rng.integers(averaged.shape[1], size=(4000, averaged.shape[0], averaged.shape[1]))
    boot = averaged[np.arange(averaged.shape[0])[None, :, None], indices].mean(axis=(1, 2))
    effect = float(averaged.mean())
    signs = sum(comparisons[str(seed)]["primary_macro_difference"] > 0 for seed in MAIN_SEEDS)
    effect_summary = dict(mean=effect, paired_scenario_interval=np.quantile(boot, [.025, .975]).tolist(),
                          positive_seeds=signs, meets_practical_target=effect >= .05 and signs >= 2)
    dump(root / "paired_results.json", dict(methods=method_report, comparisons=comparisons,
                                             curriculum_effect=effect_summary))
    lines = ["# CS573 pursuit-evasion V13", "",
             "Each entry gives captures/attempts and median successful time in seconds.", "",
             "| Method | " + " | ".join(BEHAVIORS) + " |",
             "|---|" + "---:|" * len(BEHAVIORS)]
    for name, behavior_report in method_report.items():
        cells = []
        for values in behavior_report.values():
            t = values["median_success_seconds"]
            cells.append(f"{values['captures']}/{values['attempts']} / " + (f"{t:.2f}" if t is not None else "—"))
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    lines.extend(["", f"Primary curriculum effect across the three matched seeds: {effect:+.1%}.",
                  f"Positive seed pairs: {signs}/3.",
                  f"The scenario bootstrap interval is {np.quantile(boot, .025):+.1%} to "
                  f"{np.quantile(boot, .975):+.1%}, conditional on these trained policies.",
                  "", "See paired_results.json for baseline comparisons and wall diagnostics."])
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
