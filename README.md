# Learning to Intercept an Evader in 2D

**CS573 - Group 2 - Fall 2026**  
CJ Osborne - Danny Son - Camila Basualdo Cibils - Kjell Gunnar Trimbo-Forthun

- **Question.** Can a learned chaser catch a maneuvering evader more reliably than two rule-based chasers?
- **Result.** Selected PPO captured **472/525** versus predictive’s **392/525**. Predictive usually finished shared captures faster.

[Submission notebook](CS573_Group2_Submission_Review/project.ipynb) - [Download the presentation with both video players](other%20related%20files/CS573_Pursuit_Portable.html)

Open the downloaded HTML in a browser to play the looping clips inside the presentation.

<details open>
<summary>Load and verify the frozen run</summary>

```python
# Configure the run directory and verify the frozen inputs before loading results.
from pathlib import Path
import os
import subprocess
import sys

# Use the frozen benchmark by default. Recording is independent of retraining.
RUN_DIRECTORY = "runs/prediction-horizons"
TRAIN_FROM_SCRATCH = False
RECORD_FULL = True

project = Path.cwd()
helpers = project / "helpers"
if not (helpers / "train_final_ppo.py").is_file():
    raise FileNotFoundError("Open the notebook from the extracted project folder.")
if str(helpers) not in sys.path:
    sys.path.insert(0, str(helpers))
run = (project / RUN_DIRECTORY).resolve()


# Stream helper output so long recordings show progress.
def run_script(script, *arguments):
    command = [sys.executable, "-u", "-B", str(helpers / script), *map(str, arguments)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          cwd=project, env=env, encoding="utf-8", errors="replace") as process:
        try:
            for line in process.stdout:
                print(line.replace(str(project) + os.sep, ""), end="", flush=True)
        except KeyboardInterrupt:
            process.terminate()
            raise
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


if TRAIN_FROM_SCRATCH:
    if run.exists():
        raise FileExistsError(f"Training requires an unused RUN_DIRECTORY: {run}")
    run_script("train_final_ppo.py", "run", run, "--horizon-sweep")

import hashlib
import json

from IPython.display import Image, display
import matplotlib.pyplot as plt
import pandas as pd

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

# Hash file bytes to check the saved benchmark inputs.
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# Verify the frozen test cases, checkpoints, and implementation before analysis.
protocol = read_json(run / "protocol.json")
frozen = read_json(run / "frozen.json")
selection = read_json(run / "selection.json")
manifest = read_json(run / "test_manifest.json")
assert digest(run / "test_manifest.json") == frozen["test_manifest"]
for folder, expected in frozen["models"].items():
    assert digest(run / folder / "best.zip") == expected, folder
frozen_core = ('baselines.py', 'curriculum.py', 'demo.py', 'environment.py', 'evader_paths.py', 'experiment.py', 'experiment_env.py', 'fast_render.py', 'replay_clean_evaders.py', 'report.py', 'runtime.py', 'scripted_scenarios.py', 'start_scenarios.py', 'train_clean_evaders.py', 'train_final_ppo.py', 'train_speed_sweep.py')
for filename in frozen_core:
    assert digest(helpers / filename) == frozen["source"][filename], filename
verification_summary = (f"Verified {len(frozen_core)} training/evaluation source files, "
      f"{len(frozen['models'])} checkpoints, and {len(manifest)} test scenarios.")
```

</details>

## 1. One arena, three speed caps

- **Arena.** $`3\times3`$ units, $`0.05`$ s per step, capture within $`0.03`$ units, timeout at $`50`$ s.
- **Speed caps.** Pursuer $`0.20`$, $`0.17`$, or $`0.15`$ units/s. Evader nominal cap $`0.20`$. Acceleration limits are $`0.20`$ and $`0.30`$ units/s², respectively.
- **Variation.** Seven start groups and one behavior per chase. Smooth-away reacts. Perimeter, circle, and weave follow fixed scripts. Figure-eight is held out for this run.
- **PPO inputs.** 19 features from current motion, gap, closing speed, half-second projection, radius, cap, and time remaining. The script and phase are hidden.
- **Action.** 2D acceleration. Momentum carries across steps, and wall contact reverses the impacted velocity component [1].

### Where the data comes from

- **Training data.** Eight simulator instances generate new transitions as PPO acts. Each transition records an observation, action, reward, and what happens next. Training varies start geometry, path phase, evader behavior, and pursuer cap.
- **Evaluation data.** Saved scenario manifests specify the starts, scripts, phases, orientations, and caps. The episode CSV stores the outcome and elapsed time for each controller–scenario pair. The same geometry is reused across caps, so the speed comparison holds the starting situation fixed.
- **Why vary these conditions?** Close and distant starts test different approach distances. Scripted turns test the predictive baseline’s constant-velocity assumption. Lower pursuer caps test whether taking a shorter route can offset a speed disadvantage.

### From simulator state to 19 PPO inputs

| Features | Count | How they are prepared |
|:--|--:|:--|
| Both positions and velocities | 8 | Map positions to $`[-1,1]`$ and divide velocity components by $`0.20`$. |
| Relative position and velocity, gap, closing speed | 6 | Scale relative motion by arena width or speed scale. Scale gap by arena diagonal. Closing speed tells whether the gap is shrinking. |
| Half-second projected relative position | 2 | Extrapolate current relative motion, divide by arena width, and clip. |
| Time remaining, radius, pursuer cap | 3 | Scale by the episode length or a fixed reference value. |

- **Why these features?** Current motion makes it possible to anticipate a crossing. Scaling keeps distances, velocities, and time on comparable numerical ranges. The policy receives the current cap so one model can adapt across speed settings.
- **What remains hidden?** The policy gets neither the evader’s script label nor its path phase. Two similar motion snapshots can therefore lead to different turns.

![Seven starting layouts sampled from our locked test](CS573_Group2_Submission_Review/presentation-assets/starting-layouts.png)

**Our implementation:** Blue marks the pursuer and orange marks the evader. Our seven layouts vary the starting gap and approach angle, and each controller faces the same cases. Figure 3 in [10] illustrates why it helps to check capture performance across different starting geometries.

![Bajcsy et al. Figure 3, capture times across starting configurations](CS573_Group2_Submission_Review/presentation-assets/bajcsy-figure-3.png)

**Inspiration:** Each point represents a sampled relative starting configuration. Color encodes normalized time to capture. The panels compare policies and evader models across 500 sampled starts. [Bajcsy et al. [10], Fig. 3 (source figure)](https://arxiv.org/html/2308.16185v1#S5.F3) - [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## 2. Three ways to chase

- **Greedy.** Steer toward the evader’s current position.
- **Predictive.** Solve for a meeting time assuming constant evader velocity. Aim at its projected position [11].
- **PPO.** Choose acceleration using a policy learned in simulation. All controllers share movement and capture rules.

```math
\|\mathbf p_e-\mathbf p_p+\tau\mathbf v_e\|_2=v_{p,\max}\tau,
\qquad \widehat{\mathbf p}_e=\mathbf p_e+\tau\mathbf v_e.
```

| Symbol | Meaning |
|:--|:--|
| $`\mathbf p_e,\mathbf p_p`$ | Evader and pursuer positions |
| $`\mathbf v_e`$ | Current evader velocity |
| $`v_{p,\max}`$ | Pursuer speed cap |
| $`\tau,\widehat{\mathbf p}_e`$ | Meeting time and projected aim point |

- The predictive baseline uses the earliest nonnegative solution, capped at 3 s. It falls back to 0.5 s and clips the aim point to the arena.

### Why these three controllers?

- **Greedy** measures what direct chase can achieve with no motion forecast.
- **Predictive** measures what a simple motion forecast adds. It can lead a steady target, but a turn makes its projected aim point stale.
- **PPO** can learn when to turn or brake from the same measurements. Its actor chooses continuous acceleration, so we can use the simulator’s action space directly instead of rounding directions into a fixed set [3–5].
- **Concrete example.** If the evader is to the right and moving upward, greedy initially points right. Predictive aims above the current position. Either controller still has to accelerate and may overshoot.

## 3. How PPO learns

- **Actor:** chooses acceleration. **Critic:** estimates future reward.
- One PPO update uses **2,048 fresh transitions** and ten passes in minibatches of 128. PPO clips the policy objective [3–5].
- **Control:** capture bonus, step cost, and feedback from the distance potential [6].

```math
r_t=10\mathbf 1_{\mathrm{capture}}-0.01+
\gamma\Phi(s_{t+1})-\Phi(s_t),\qquad
\Phi(s)=-2d(s).
```

| Symbol | Meaning |
|:--|:--|
| $`r_t`$ | Reward for this step |
| $`\mathbf 1_{\mathrm{capture}}`$ | One on capture, zero otherwise |
| $`s_t,s_{t+1}`$ | State before and after the action |
| $`d(s),\gamma`$ | Gap and discount ($`0.9985`$) |
| $`\Phi`$ | Distance potential. Successor potential is zero at capture or timeout. |

- **Horizon variants:** add forecast-based reward feedback at **0.5, 1.0, 1.5, or 2.0 s** [6,7].
- **Same input for all five:** a half-second forecast feature. The sweep tests the extra reward.

![Our PPO objective illustrated at a clip range of 0.2](CS573_Group2_Submission_Review/presentation-assets/ppo-clipping.png)

**Our implementation:** We use the clipped PPO objective [3] with a clip range of 0.2. The plot sets advantage to +1 and −1 so the two plateaus are easy to see. The objective stops rewarding a larger move in the favorable direction past a ratio of 1.2 or 0.8.

![Schulman et al. Figure 1, clipped objective terms by advantage sign](CS573_Group2_Submission_Review/presentation-assets/schulman-figure-1.png)

**Inspiration:** The original PPO figure plots the clipped objective for positive advantage on the left and negative advantage on the right. The red dots mark a probability ratio of 1, where the old and new policies agree on the sampled action’s probability. [Schulman et al. [3], Section 3, Fig. 1 (cropped from the paper)](https://arxiv.org/pdf/1707.06347v2#page=3).

### Why train with this reward?

- A capture-only reward can be rare early in training. Distance shaping gives feedback before the first capture, while the step cost favors quicker chases.
- **Worked step.** If the gap shrinks from $`0.30`$ to $`0.25`$ units, the shaping contribution is about $`+0.101`$. After the step cost, that non-capture step earns about $`+0.091`$.
- **Why look ahead?** A closing chaser can still overshoot. A short relative-motion forecast may reward an approach that leaves the chaser well positioned. An imminent turn or wall contact can make the extrapolation unreliable [6,7].
- **What changed in the sweep?** The reward forecast horizon. Physics, observations, learning rate, and the training budget within each phase stayed matched.

![Current and projected gaps in our 2D arena](CS573_Group2_Submission_Review/presentation-assets/relative-forecast.png)

**Our implementation:** Solid dots show current positions and open dots show projected positions. We extend each velocity to estimate the future gap, using the linear projection in [7]. That gap supplied extra reward feedback in our horizon experiment.

![Xu et al. Figure 6, predicted relative position and the capture cone](CS573_Group2_Submission_Review/presentation-assets/xu-figure-6.png)

**Inspiration:** The authors’ diagram shows how the forecast reward uses predicted distance and angle relative to their capture cone. Their drone extension gives a linear projection in Equation 27. [Xu et al. [7], Fig. 6 and Section 4.6.3, Eq. 27 (source figure)](https://www.mdpi.com/2504-446X/9/9/636) - [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## 4. Fresh validation favored control

| Phase | Training seeds | Transitions per run | Scoring cases |
|:--|:--|--:|--:|
| Screen all five settings | 401–403 | 655,360 | 168 validation |
| Confirm two finalists | 501–503 | 1,409,024 | 252 fresh validation |
| Test frozen policies and baselines | Frozen | — | 525 held-out |

![Our screening, confirmation, and locked-test protocol](CS573_Group2_Submission_Review/presentation-assets/validation-protocol.png)

**Our implementation:** We screened five reward settings, checked the two finalists with fresh training seeds and scenarios, then froze the policies for 525 matched test cases. This follows the motivation in [8] to check how sensitive a setting is to the seed before drawing conclusions.

![Eimer et al. Figure 2, PPO return across hyperparameter values](CS573_Group2_Submission_Review/presentation-assets/eimer-figure-2.png)

**Inspiration:** The four plots show how PPO return changes with clip range, entropy coefficient, or learning rate in the authors’ environments. Each point summarizes five seeds and the error bars show standard deviation. [Eimer, Lindauer, and Raileanu [8], Fig. 2 (cropped from the paper)](https://arxiv.org/pdf/2306.01324v1#page=4) - [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Validation capture rate ranks checkpoints. Ties favor lower mean time with misses counted at 50 s.
- The winning setting has the highest mean across confirmation seeds. Its top checkpoint becomes the demo policy [1,8].
- Test cases match across controllers: five behaviors × seven starts × three caps × five cases.

<details open>
<summary>Check the splits and summarize validation</summary>

```python
# Load the three scenario panels and verify the separation between experiment phases.
def development_panel(phase):
    return pd.DataFrame(read_json(run / phase / "development_manifest.json")["checkpoints"])


screen_cases = development_panel("screen")
confirm_cases = development_panel("confirm")
test_cases = pd.DataFrame(manifest)
panels = (screen_cases, confirm_cases, test_cases)
assert tuple(map(len, panels)) == (168, 252, 525)
# Check the intended scenario count for each behavior, start, and speed.
for panel, repeats in zip(panels, (2, 3, 5), strict=True):
    strata = panel.groupby(["behavior", "start_group", "pursuer_cap"]).size()
    assert (strata == repeats).all()
    assert set(panel["start_group"]) == set(protocol["starts"])
    assert set(panel["pursuer_cap"]) == set(protocol["caps"])
    assert not panel.duplicated(["seed", "pursuer_cap"]).any()
# The scenario seed namespaces must be disjoint across development and test.
# Screening, confirmation, and test use disjoint scenario seeds.
seed_sets = [set(panel["seed"]) for panel in panels]
assert all(seed_sets[i].isdisjoint(seed_sets[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
assert set(screen_cases["behavior"]) == set(confirm_cases["behavior"]) == set(protocol["familiar"])
assert set(test_cases["behavior"]) == {*protocol["familiar"], protocol["unseen"]}
assert protocol["sealed_test"] == frozen["test_manifest"]
assert selection["checkpoint"] == frozen["selected"]


def validation_table(phase, seeds):
    values = {setting: [100 * row["macro_capture"] for row in rows]
              for setting, rows in selection[phase].items()}
    table = pd.DataFrame.from_dict(values, orient="index", columns=[str(seed) for seed in seeds])
    return table.assign(Mean=table.mean(axis=1))


screen = validation_table("screening", protocol["screen_seeds"])
confirmation = validation_table("confirmation", protocol["confirm_seeds"])
display(confirmation.style.format("{:.1f}").set_caption("Confirmation capture rate (%)"))
```

</details>

**Confirmation capture rate (%)**

| Setting | 501 | 502 | 503 | Mean |
| --- | --- | --- | --- | --- |
| control | 68.3 | 81.0 | 84.9 | 78.0 |
| horizon-1 | 86.1 | 80.2 | 13.5 | 59.9 |

- **Reference run.** The 0.5 s variant led screening (75.6%). Control won confirmation (**78.0% vs. 59.9%**).
- **Selected checkpoint.** Control seed 503 captured **214/252** on validation.

### Confirmation results depend on the training seed

- **Each thin line** is one training run. **The thick line** averages the three seeds at each checkpoint.
- The table above averages each seed’s **best checkpoint**. Its mean can differ from the last point on the curve.
- The matched settings and disjoint panels keep the model-selection decision separate from the held-out comparison.

<details open>
<summary>Plot confirmation learning curves</summary>

```python
# Plot checkpoint performance separately for each confirmation seed.
history = pd.read_csv(run / "confirm_learning_curves.csv")
# Each saved point is a score on the same 252 confirmation scenarios.
history["setting"] = history["run"].str.rsplit("-", n=2).str[0].str.removeprefix("ppo-")
settings = ["control", next(setting for setting in selection["confirmation"] if setting != "control")]
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.35), layout="constrained", sharey=True)
# Use a shared display scale so the two reward settings can be compared.
for ax, setting, color in zip(axes, settings, ("#126849", "#2563a6"), strict=True):
    points = history.loc[history["setting"].eq(setting)].sort_values("steps")
    for _, trace in points.groupby("run"):
        ax.plot(trace["steps"] / 1_000_000, 100 * trace["capture"], color=color, alpha=0.32)
    average = points.groupby("steps")["capture"].mean()
    ax.plot(average.index / 1_000_000, 100 * average, color=color, marker="o", linewidth=2.5)
    label = "Control" if setting == "control" else f"{protocol['settings'][setting][-1]:g} s forecast reward"
    ax.set(title=label, xlabel="Training transitions (millions)", ylim=(0, 100))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
axes[0].set_ylabel("Validation capture rate (%)")
plt.show()
```

</details>

![Capture rate across six validation checkpoints for control and the half-second reward](readme-assets/confirmation-curve.png)

## 5. PPO caught the evader more often on the locked test

- **Capture rate:** captures ÷ all attempts.
- **Mean and median time:** successful captures only. The median describes a typical success.
- **Paired timing:** compare times only on cases both controllers captured.

<details open>
<summary>Check matched cases and compute overall metrics</summary>

```python
# Check that every controller faced the same 525 test cases before aggregating results.
episodes = pd.read_csv(run / "test_episodes.csv")
case_key = ["behavior", "start_group", "scenario_seed", "pursuer_cap"]
names = ["Greedy", "Predictive", *(Path(folder).name for folder in frozen["models"])]
labels = {name: name for name in names[:2]} | {
    name: f"PPO {name.rsplit('-', 2)[1]}" + (" (selected)" if name == frozen["selected"] else "")
    for name in names[2:]
}
groups = {name: rows.reset_index(drop=True) for name, rows in episodes.groupby("method")}
# Build the complete case key from the sealed test manifest.
manifest_cases = pd.DataFrame(manifest)[["behavior", "start_group", "seed", "pursuer_cap"]]
manifest_cases = manifest_cases.rename(columns={"seed": "scenario_seed"})
assert len(manifest_cases.drop_duplicates()) == len(manifest_cases) == 525
assert set(groups) == set(names)
assert pd.api.types.is_bool_dtype(episodes["captured"])
assert episodes["time"].between(0.05, 50).all()
assert episodes.loc[~episodes["captured"], "time"].eq(50).all()
# Check each controller against the same manifest before combining scores.
for name in names:
    pd.testing.assert_frame_equal(groups[name][case_key], manifest_cases, check_dtype=False)

# Summarize capture counts and timing, with success-only times conditioned on capture.
def results(rows, by):
    totals = rows.groupby(by)["captured"].agg(captures="sum", attempts="size")
    totals["capture_pct"] = 100 * totals["captures"] / totals["attempts"]
    totals["mean_success_s"] = rows.loc[rows["captured"]].groupby(by)["time"].mean()
    totals["median_success_s"] = rows.loc[rows["captured"]].groupby(by)["time"].median()
    return totals

overall = results(episodes, ["method"]).reindex(names)

display(overall.rename(index=labels, columns={
    "captures": "Captures", "attempts": "Attempts", "capture_pct": "Capture (%)",
    "mean_success_s": "Mean successful time (s)",
    "median_success_s": "Median successful time (s)"
}).style.format({"Capture (%)": "{:.1f}", "Mean successful time (s)": "{:.2f}", "Median successful time (s)": "{:.2f}"}, na_rep="—"))
```

</details>

| method | Captures | Attempts | Capture (%) | Mean successful time (s) | Median successful time (s) |
| --- | --- | --- | --- | --- | --- |
| Greedy | 314 | 525 | 59.8 | 18.75 | 17.27 |
| Predictive | 392 | 525 | 74.7 | 12.18 | 11.05 |
| PPO 501 | 394 | 525 | 75.0 | 21.37 | 20.58 |
| PPO 502 | 454 | 525 | 86.5 | 17.75 | 16.75 |
| PPO 503 (selected) | 472 | 525 | 89.9 | 17.19 | 17.10 |

<details open>
<summary>Plot capture rate by speed cap</summary>

```python
# Group test outcomes by speed cap and keep each PPO seed visible.
by_cap = results(episodes, ["method", "pursuer_cap"])["capture_pct"].unstack("method")
colors = ["#64748b", "#2563a6", "#79a88e", "#438a73", "#126849"]
fig, ax = plt.subplots(figsize=(9.5, 3.9), layout="constrained")
# Plot the baseline controllers and the three independently trained PPO policies.
for name, color in zip(names, colors, strict=True):
    emphasized = name in ("Predictive", frozen["selected"])
    ax.plot(by_cap.index, by_cap[name], color=color, label=labels[name], marker="o",
            lw=3 if emphasized else 1.7, linestyle="-" if emphasized else "--")
ax.set(title="Capture rate by pursuer speed cap", xlabel="Pursuer speed cap (units/s)",
       ylabel="Capture rate (%)", ylim=(0, 107), xticks=by_cap.index)
ax.grid(axis="y", alpha=0.22)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", ncol=2, frameon=False, title="175 attempts per cap and controller")
plt.show()
```

</details>

![Test capture rate by pursuer speed cap for all five tested controllers](readme-assets/capture-by-speed-cap.png)

### Behavior and speed breakdowns

- **Behavior:** 105 attempts per controller, across all caps.
- **Speed cap:** 175 attempts per controller. Timing uses successes only.

<details open>
<summary>Summarize behavior and speed conditions</summary>

```python
# Compare the baselines and selected PPO by evader behavior and pursuer speed.
reference_methods = ["Greedy", "Predictive", frozen["selected"]]
reference = episodes.loc[episodes["method"].isin(reference_methods)]


# Pivot one condition at a time so the methods share the same table rows.
def condition_table(group, value):
    stats = results(reference, [group, "method"])
    formatted = {}
    for (condition, method), row in stats.iterrows():
        score = row[value]
        if pd.isna(score):
            metric = "—"
        elif value == "capture_pct":
            metric = f"{score:.1f}%"
        else:
            metric = f"{score:.2f} s"
        count = f"{int(row['captures'])}/{int(row['attempts'])}"
        formatted.setdefault(condition, {})[labels[method]] = f"{metric} ({count})"
    return pd.DataFrame.from_dict(formatted, orient="index").reindex(columns=[labels[m] for m in reference_methods])


by_behavior = condition_table("behavior", "capture_pct").rename(index={"figure-eight": "figure-eight (held out)"})
display(by_behavior.style.set_caption("Capture rate by evader behavior (captures / attempts)"))
by_speed = condition_table("pursuer_cap", "median_success_s").sort_index(ascending=False)
by_speed.index = [f"{speed:.2f} units/s" for speed in by_speed.index]
display(by_speed.style.set_caption("Median successful time by pursuer cap (captures / attempts)"))
```

</details>

**Capture rate by evader behavior (captures / attempts)**

| Condition | Greedy | Predictive | PPO 503 (selected) |
| --- | --- | --- | --- |
| circle | 47.6% (50/105) | 69.5% (73/105) | 84.8% (89/105) |
| directional-weave | 100.0% (105/105) | 100.0% (105/105) | 100.0% (105/105) |
| figure-eight (held out) | 100.0% (105/105) | 100.0% (105/105) | 100.0% (105/105) |
| inner-perimeter | 42.9% (45/105) | 59.0% (62/105) | 79.0% (83/105) |
| smooth-away | 8.6% (9/105) | 44.8% (47/105) | 85.7% (90/105) |

**Median successful time by pursuer cap (captures / attempts)**

| Condition | Greedy | Predictive | PPO 503 (selected) |
| --- | --- | --- | --- |
| 0.20 units/s | 17.35 s (149/175) | 10.82 s (166/175) | 16.07 s (174/175) |
| 0.17 units/s | 17.00 s (89/175) | 11.20 s (124/175) | 17.80 s (175/175) |
| 0.15 units/s | 17.57 s (76/175) | 11.05 s (102/175) | 17.65 s (123/175) |

### The gain depends on what the evader does

- **Smooth-away drove much of the gap.** Selected PPO captured 90 of 105 cases versus predictive’s 47. Taking a shortcut can matter more than matching the target’s speed in a bounded arena.
- **Weave and figure-eight reached a ceiling.** Both methods captured every case on these paths. Figure-eight is useful evidence for one held-out script, with little ability to distinguish capture reliability here.
- **The harder cap exposed seed variation.** At 0.15 units/s, one PPO seed fell below predictive while another beat it by 21 captures. The demo checkpoint is one validated run.

<details open>
<summary>Compare paired captures and times</summary>

```python
# Align predictive and PPO outcomes by scenario before comparing them.
selected = frozen["selected"]
pair = episodes.loc[episodes["method"].isin(["Predictive", selected])]
captures = pair.pivot(index=case_key, columns="method", values="captured")
pred, ppo = captures["Predictive"], captures[selected]
display(pd.DataFrame({
    "Selected PPO captured": [int((pred & ppo).sum()), int((~pred & ppo).sum())],
    "Selected PPO timed out": [int((pred & ~ppo).sum()), int((~pred & ~ppo).sum())]
}, index=["Predictive captured", "Predictive timed out"]))

# Only pairs with two captures contribute a time difference.
times = pair.pivot(index=case_key, columns="method", values="time")
# Measure time differences only on cases that both controllers captured.
delta = (times.loc[pred & ppo, selected] - times.loc[pred & ppo, "Predictive"]).round(9)
print(f"Among {len(delta)} shared captures: predictive faster {(delta > 0).sum()}, "
      f"PPO faster {(delta < 0).sum()}, tied {(delta == 0).sum()}. "
      f"Median PPO minus predictive time: {delta.median():.3f} s.")
```

</details>

| Outcome | Selected PPO captured | Selected PPO timed out |
| --- | --- | --- |
| Predictive captured | 382 | 10 |
| Predictive timed out | 90 | 43 |

```text
Among 382 shared captures: predictive faster 318, PPO faster 63, tied 1. Median PPO minus predictive time: 3.025 s.
```

- **Reliability.** Selected PPO captured 90 cases predictive missed. Predictive captured 10 PPO missed.
- **Speed.** Predictive was faster on 318 of 382 shared captures. Median paired advantage: about **3.0 s**.
- **Variation.** PPO seeds ranged from **75.0% to 89.9%** overall. At 0.15 units/s, PPO ranged from **90 to 123/175**, versus predictive’s **102/175** [9].

## 6. Replay gallery

- Each clip is one chase and loops in its player.
- Playback follows validation at **4×** during capture runs and **16×** in timeout-only segments. The timer shows simulation time.

### Evader behavior

The same PPO seed and speed caps apply to all five chases. The pursuer cap is **0.17 units/s** and the evader cap is **0.20 units/s**. Figure-eight was held out from training.

We use one evader behavior per chase. De Souza Jr. et al.’s fixed-path benchmark [2] inspired our perimeter, circle, and weave scripts. The clips below show the versions we implemented.

![De Souza Jr. et al. Figure 2, three scripted evader paths](CS573_Group2_Submission_Review/presentation-assets/desouza-figure-2.png)

**Inspiration:** Arrows show the direction of travel along the three predefined routes in the authors’ fixed-path benchmark. [De Souza Jr. et al. [2], Section V-A, Fig. 2 (source figure)](https://arxiv.org/html/2010.08193v2#S5.F2).

<details open>
<summary>Smooth-away</summary>

[![Looping preview of Smooth-away](readme-assets/replay-loops/smooth-away.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/smooth-away.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/smooth-away.mp4)

</details>

<details open>
<summary>Inner perimeter</summary>

[![Looping preview of Inner perimeter](readme-assets/replay-loops/inner-perimeter.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/inner-perimeter.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/inner-perimeter.mp4)

</details>

<details open>
<summary>Circle</summary>

[![Looping preview of Circle](readme-assets/replay-loops/circle.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/circle.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/circle.mp4)

</details>

<details open>
<summary>Directional weave</summary>

[![Looping preview of Directional weave](readme-assets/replay-loops/directional-weave.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/directional-weave.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/directional-weave.mp4)

</details>

<details open>
<summary>Figure-eight</summary>

[![Looping preview of Figure-eight](readme-assets/replay-loops/figure-eight.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/figure-eight.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/figure-eight.mp4)

</details>

<details open>
<summary>Notebook replay cell</summary>

```python
# Load local recording metadata and show one replay per evader behavior.
from html import escape
from IPython.display import HTML

gallery = project / "runs/prediction-horizons/replay-gallery"
clips = {clip["file"]: clip for clip in read_json(gallery / "manifest.json")}

replays = (
    ('smooth-away.mp4', 'Smooth-away'),
    ('inner-perimeter.mp4', 'Inner perimeter'),
    ('circle.mp4', 'Circle'),
    ('directional-weave.mp4', 'Directional weave'),
    ('figure-eight.mp4', 'Figure-eight'),
)
for filename, label in replays:
    path = gallery / clips[filename]["file"]
    assert path.is_file(), path
    url = escape(path.relative_to(project).as_posix(), quote=True)
    display(HTML(
        f'<details open><summary>{escape(label)}</summary>'
        f'<video controls autoplay loop muted playsinline preload="auto" src="{url}" '
        'style="width:100%;max-width:600px"></video></details>'
    ))
```

</details>

### Evader speed

All three clips use the same smooth-away start, evader behavior, and PPO checkpoint. The pursuer cap stays at **0.17 units/s**. The evader’s measured peak speeds are **0.10, 0.15, and 0.17 units/s**. The default cap is 0.20 units/s and the script peaks near 0.17 units/s.

<details open>
<summary>Evader cap 0.10 units/s</summary>

[![Looping preview of Evader cap 0.10 units/s](readme-assets/replay-loops/evader-speed-010.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/evader-speed-010.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/evader-speed-010.mp4)

</details>

<details open>
<summary>Evader cap 0.15 units/s</summary>

[![Looping preview of Evader cap 0.15 units/s](readme-assets/replay-loops/evader-speed-015.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/evader-speed-015.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/evader-speed-015.mp4)

</details>

<details open>
<summary>Evader cap 0.20 units/s - default</summary>

[![Looping preview of Evader cap 0.20 units/s - default](readme-assets/replay-loops/evader-speed-020.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/evader-speed-020.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/evader-speed-020.mp4)

</details>

<details open>
<summary>Notebook replay cell</summary>

```python
# Keep the layout and pursuer fixed while showing the three evader speed caps.
replays = (
    ('evader-speed-010.mp4', 'Evader cap 0.10 units/s'),
    ('evader-speed-015.mp4', 'Evader cap 0.15 units/s'),
    ('evader-speed-020.mp4', 'Evader cap 0.20 units/s - default'),
)
for filename, label in replays:
    path = gallery / clips[filename]["file"]
    assert path.is_file(), path
    url = escape(path.relative_to(project).as_posix(), quote=True)
    display(HTML(
        f'<details open><summary>{escape(label)}</summary>'
        f'<video controls autoplay loop muted playsinline preload="auto" src="{url}" '
        'style="width:100%;max-width:600px"></video></details>'
    ))
```

</details>

### PPO reward and checkpoint selection

Each pair uses a matched validation case and seed. These examples show how decisions can differ. Model selection used scores across the full validation panel.

<details open>
<summary>Seed 503 - control reward</summary>

[![Looping preview of Seed 503 - control reward](readme-assets/replay-loops/reward-control.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/reward-control.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/reward-control.mp4)

</details>

<details open>
<summary>Seed 503 - 0.5 s forecast reward</summary>

[![Looping preview of Seed 503 - 0.5 s forecast reward](readme-assets/replay-loops/reward-half-second.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/reward-half-second.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/reward-half-second.mp4)

</details>

<details open>
<summary>Seed 502 - validation-best checkpoint at 1.06M transitions</summary>

[![Looping preview of Seed 502 - validation-best checkpoint at 1.06M transitions](readme-assets/replay-loops/checkpoint-best.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/checkpoint-best.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/checkpoint-best.mp4)

</details>

<details open>
<summary>Seed 502 - final checkpoint at 1.41M transitions</summary>

[![Looping preview of Seed 502 - final checkpoint at 1.41M transitions](readme-assets/replay-loops/checkpoint-last.gif)](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/checkpoint-last.mp4)

[Open MP4](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/checkpoint-last.mp4)

</details>

<details open>
<summary>Notebook replay cell</summary>

```python
# Show matched validation examples for the reward and checkpoint comparisons.
replays = (
    ('reward-control.mp4', 'Seed 503 - control reward'),
    ('reward-half-second.mp4', 'Seed 503 - 0.5 s forecast reward'),
    ('checkpoint-best.mp4', 'Seed 502 - validation-best checkpoint at 1.06M transitions'),
    ('checkpoint-last.mp4', 'Seed 502 - final checkpoint at 1.41M transitions'),
)
for filename, label in replays:
    path = gallery / clips[filename]["file"]
    assert path.is_file(), path
    url = escape(path.relative_to(project).as_posix(), quote=True)
    display(HTML(
        f'<details open><summary>{escape(label)}</summary>'
        f'<video controls autoplay loop muted playsinline preload="auto" src="{url}" '
        'style="width:100%;max-width:600px"></video></details>'
    ))
```

</details>

### Replay files

- [Clip manifest](CS573_Group2_Submission_Review/runs/prediction-horizons/replay-gallery/manifest.json) lists the case, outcome, and checkpoint behind each clip.
- [Curated test recording](CS573_Group2_Submission_Review/runs/prediction-horizons/curated-replay.mp4) and [full validation recording](CS573_Group2_Submission_Review/runs/prediction-horizons/validation-replay.mp4) are available as downloads.

<details open>
<summary>Regenerate the validation recording</summary>

```python
# Regenerate the full validation demo from the saved checkpoint and validation manifest.
if RECORD_FULL:
    run_script("record_full.py", run, "validation", "--replace")
```

</details>

## 7. Capture reliability and capture speed tell different stories

- **PPO caught more often. Predictive usually finished shared captures faster.**
- The extra forecast reward lost confirmation. The shared forecast input remains untested on its own.
- More seeds and held-out behaviors would test repeatability and broader transfer.

### What the experiment can support

| Limitation | Follow-up |
|:--|:--|
| Three independent training seeds give limited evidence about retraining stability. | Repeat the fixed configuration across more seeds at the same budget [9]. |
| One held-out scripted behavior gives narrow evidence about transfer. | Hold out several new path families and test different arena geometry. |
| The half-second observation feature was shared by all settings. | Compare matched training runs with and without that feature. |

- The 525 cases measure performance on this test grid. They do not count as 525 independent training runs.
- The benchmark compares controllers under specified motion limits. It does not establish that PPO always catches faster evaders or wins every chase.

## Appendix A - PPO and forecast equations

```math
\rho_t(\theta)=\frac{\pi_\theta(\mathbf a_t\mid\mathbf o_t)}
{\pi_{\theta_{\mathrm{old}}}(\mathbf a_t\mid\mathbf o_t)},\qquad
L^{\mathrm{CLIP}}=\mathbb E_t\left[
\min\left(\rho_t\widehat A_t,
\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\widehat A_t\right)\right].
```

| Symbol | Meaning |
|:--|:--|
| $`\mathbf o_t,\mathbf a_t`$ | Observation and sampled acceleration |
| $`\theta,\theta_{\mathrm{old}}`$ | Updated and rollout actor parameters |
| $`\pi_\theta,\rho_t`$ | Action density and new-to-old density ratio |
| $`\widehat A_t,\epsilon`$ | Estimated advantage and clip width ($`0.2`$) |

- GAE weights later temporal-difference errors by $`(\gamma\lambda)^\ell`$, with $`\lambda=0.95`$ [3–5].
- Settings: learning rate $`10^{-4}`$, two 128-unit layers per network, entropy $`0.001`$, value-loss weight $`0.5`$, gradient clip $`0.5`$.

```math
\widehat{\mathbf r}_h=\mathbf p_e-\mathbf p_p+h(\mathbf v_e-\mathbf v_p),\qquad
\Phi_h(s)=w\max(0,1-d(s)/0.4)\left(d(s)-\|\widehat{\mathbf r}_h\|_2\right).
```

| Symbol | Meaning |
|:--|:--|
| $`h,\widehat{\mathbf r}_h`$ | Forecast time and projected relative position |
| $`\mathbf v_e-\mathbf v_p`$ | Relative velocity |
| $`w`$ | $`0.4`$ for forecast variants, zero for control |

- Add $`\gamma\Phi_h(s_{t+1})-\Phi_h(s_t)`$ with zero successor potential at termination. The gate reaches zero at a $`0.4`$-unit gap [6,7].

## Appendix B - Supporting results

- [Per-condition results](CS573_Group2_Submission_Review/runs/prediction-horizons/test_by_condition.csv) and [episode data](CS573_Group2_Submission_Review/runs/prediction-horizons/test_episodes.csv), including wall contacts and close passes.

### How to read the implementation

The Python modules live in the **helpers/** folder.

| File | Role in the final pipeline |
|:--|:--|
| **environment.py**, **experiment_env.py**, **train_speed_sweep.py** | Physics, scaled observations, and cap-dependent inputs. |
| **start_scenarios.py**, **scripted_scenarios.py** | Seeded starting layouts, evader behavior, and matched-case simulation. |
| **baselines.py** | Direct chase and constant-velocity interception. |
| **train_final_ppo.py**, **experiment.py** | Training, validation callbacks, checkpoint selection, locked evaluation, and reports. |
| **record_full.py** | Regenerates complete recordings from saved cases and frozen checkpoints. |

<details open>
<summary>Show supporting results</summary>

```python
# Display screening rates and supporting comparisons for questions after the talk.
display(screen.style.format("{:.1f}").set_caption("Screening capture rate (%)"))
compare = results(episodes.loc[episodes["method"].isin(["Predictive", selected])],
                  ["behavior", "method"])
display(compare.rename(index=labels, level="method").round(2))
```

</details>

**Screening capture rate (%)**

| Setting | 401 | 402 | 403 | Mean |
| --- | --- | --- | --- | --- |
| control | 73.2 | 67.3 | 76.8 | 72.4 |
| horizon-1 | 76.8 | 81.0 | 69.0 | 75.6 |
| horizon-2 | 67.9 | 79.2 | 46.4 | 64.5 |
| horizon-3 | 56.5 | 70.2 | 79.2 | 68.7 |
| horizon-4 | 77.4 | 76.2 | 11.9 | 55.2 |

| behavior | method | captures | attempts | capture_pct | mean_success_s | median_success_s |
| --- | --- | --- | --- | --- | --- | --- |
| circle | Predictive | 73 | 105 | 69.52 | 9.89 | 9.50 |
| circle | PPO 503 (selected) | 89 | 105 | 84.76 | 14.28 | 12.35 |
| directional-weave | Predictive | 105 | 105 | 100.00 | 15.05 | 13.25 |
| directional-weave | PPO 503 (selected) | 105 | 105 | 100.00 | 15.70 | 12.90 |
| figure-eight | Predictive | 105 | 105 | 100.00 | 9.87 | 9.45 |
| figure-eight | PPO 503 (selected) | 105 | 105 | 100.00 | 17.37 | 17.05 |
| inner-perimeter | Predictive | 62 | 105 | 59.05 | 10.86 | 9.32 |
| inner-perimeter | PPO 503 (selected) | 83 | 105 | 79.05 | 18.56 | 17.95 |
| smooth-away | Predictive | 47 | 105 | 44.76 | 16.22 | 15.75 |
| smooth-away | PPO 503 (selected) | 90 | 105 | 85.71 | 20.35 | 19.60 |

### Reproduce one matched case

- A matched replay verifies the saved outcomes and times for greedy, predictive, and selected PPO.

<details open>
<summary>Replay one matched case</summary>

```python
# Run the saved controllers on one held-out case as a reproducibility check.
print(verification_summary)

from train_final_ppo import controllers, simulate

demo_names = ["Greedy", "Predictive", frozen["selected"]]
policies = controllers(run, frozen, demo_names)
case = manifest[0]
for name, policy in policies.items():
    actual, _ = simulate(policy, [case])
    expected = groups[name].iloc[0]
    assert actual[0]["captured"] == expected["captured"], name
    assert abs(actual[0]["time"] - expected["time"]) < 1e-8, name
    print(f"{labels[name]}: captured={actual[0]['captured']}, elapsed={actual[0]['time']:.2f} s")
```

</details>

```text
Verified 16 training/evaluation source files, 3 checkpoints, and 525 test scenarios.
Greedy: captured=False, elapsed=50.00 s
Predictive: captured=False, elapsed=50.00 s
PPO 503 (selected): captured=True, elapsed=12.00 s
```

## Members Contribution

The four members shared the simulator, experiments, evaluation, and presentation preparation. These proposed leads divide the presentation in notebook order. The group should agree on the assignments before submission.

| Order | Member | Notebook section and presentation lead |
|---|---|---|
| 1 | CJ Osborne | Section 1 - Simulator physics, observations, starting layouts, and evader behaviors. |
| 2 | Danny Son | Sections 2 and 3 through the PPO method - Greedy and predictive baselines, continuous actions, and PPO training. |
| 3 | Camila Basualdo Cibils | Section 3 on reward design and Section 4 - Forecast-horizon experiment, validation splits, and reward selection. |
| 4 | Kjell Gunnar Trimbo-Forthun | Sections 5 through 7 - Matched test, metrics, baseline comparison, recordings, and conclusions. |

## References

[1] CS373/CS573, “Introduction to RL,” pp. 8, 14–15, 21, “MDP and Bellman Equations,” pp. 13, 18, “Model Evaluation,” p. 5, and “Assignment 3: Reinforcement Learning,” p. 2, course materials, 2026.

[2] C. de Souza Jr., R. Newbury, A. Cosgun, P. Castillo, B. Vidolov, and D. Kulić, “Decentralized multi-agent pursuit using deep reinforcement learning,” *IEEE Robot. Autom. Lett.*, vol. 6, no. 3, pp. 4552–4559, 2021, [doi: 10.1109/LRA.2021.3068952](https://doi.org/10.1109/LRA.2021.3068952).

[3] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal policy optimization algorithms,” [arXiv:1707.06347](https://arxiv.org/abs/1707.06347), 2017.

[4] Stable-Baselines3 contributors, “PPO,” *Stable-Baselines3 Documentation*, ver. 2.6.0. [Online]. Available: [PPO documentation](https://stable-baselines3.readthedocs.io/en/v2.6.0/modules/ppo.html).

[5] J. Schulman, P. Moritz, S. Levine, M. I. Jordan, and P. Abbeel, “High-dimensional continuous control using generalized advantage estimation,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2016. [Online]. Available: [arXiv:1506.02438](https://arxiv.org/abs/1506.02438).

[6] A. Y. Ng, D. Harada, and S. J. Russell, “Policy invariance under reward transformations: Theory and application to reward shaping,” in *Proc. Int. Conf. Mach. Learn. (ICML)*, 1999, pp. 278–287. [Online]. Available: [author-hosted PDF](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf).

[7] Z. Xu, S. Shao, and Z. Han, “A DRL framework for autonomous pursuit-evasion: From multi-spacecraft to multi-drone scenarios,” *Drones*, vol. 9, no. 9, Art. no. 636, 2025, [doi: 10.3390/drones9090636](https://doi.org/10.3390/drones9090636).

[8] T. Eimer, M. Lindauer, and R. Raileanu, “Hyperparameters in reinforcement learning and how to tune them,” in *Proc. Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 202, 2023, pp. 9104–9149. [Online]. Available: [PMLR](https://proceedings.mlr.press/v202/eimer23a.html).

[9] R. Agarwal, M. Schwarzer, P. S. Castro, A. C. Courville, and M. G. Bellemare, “Deep reinforcement learning at the edge of the statistical precipice,” in *Adv. Neural Inf. Process. Syst.*, vol. 34, 2021. [Online]. Available: [arXiv:2108.13264](https://arxiv.org/abs/2108.13264).

[10] A. Bajcsy, A. Loquercio, A. Kumar, and J. Malik, “Learning vision-based pursuit-evasion robot policies,” [arXiv:2308.16185](https://arxiv.org/abs/2308.16185), 2023.

[11] N. A. Shneydor, *Missile Guidance and Pursuit*. Woodhead Publishing, 1998, ch. 3, [doi: 10.1533/9781782420590](https://doi.org/10.1533/9781782420590).
