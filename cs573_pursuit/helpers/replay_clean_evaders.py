"""Make a full accelerated replay of a saved simplified-benchmark split."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from runtime import limit_threads
limit_threads()
import imageio_ffmpeg

from experiment import read
from fast_render import render_trajectories
from scripted_scenarios import play_cases
from train_clean_evaders import models_for, verify_manifests


def render(root, split, *, cases=None, output=None, speed=4, load_models=models_for, simulate=play_cases):
    frozen = read(root / "frozen.json")
    verify_manifests(root, frozen)
    if cases is None:
        cases = (read(root / "development_manifest.json")["checkpoints"] if split == "validation"
             else read(root / "test_manifest.json"))
    if not cases:
        raise ValueError("The replay manifest is empty.")
    print(f"Loading controllers for {len(cases)} {split} scenarios", flush=True)
    models = load_models(root, frozen)
    suffix = "-realtime" if speed == 1 else ""
    output = output or root / f"full-{split}{suffix}.mp4"
    with TemporaryDirectory(prefix=f"{split}-replay-", dir=output.parent) as temp:
        folder = Path(temp)
        clips = []
        completed = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(cases), 24):
                group = cases[start:start + 24]
                print(f"Simulating scenarios {start + 1}-{start + len(group)} of {len(cases)}", flush=True)
                replays = [[] for _ in group]
                for name, model in models.items():
                    results, paths = simulate(model, group, paths=True)
                    family, _, remainder = name.partition("-")
                    seed = remainder.split("-")[0]
                    ppo_labels = {"speed": "Speed-trained PPO", "flat": "Fixed-cap PPO",
                                  "curriculum": "Curriculum PPO"}
                    label = f"{ppo_labels[family]} {seed}" if family in ppo_labels else name
                    for replay, outcome, path in zip(replays, results, paths, strict=True):
                        replay.append((label, outcome, path))
                tasks = []
                for index, (case, trajectories) in enumerate(zip(group, replays, strict=True), start):
                    clip = folder / f"{index:04}.mp4"
                    clips.append(clip)
                    title = case["behavior"]
                    if case.get("start_group"):
                        title += " / Start: " + case["start_group"]
                    if "pursuer_cap" in case:
                        title += f" / chaser cap {case['pursuer_cap']:.2f} u/s"
                    tasks.append(pool.submit(render_trajectories, trajectories, title,
                                             case["seed"], clip, dt=.05, capture_radius=.01,
                                             speed=speed, dpi=84))
                for task in as_completed(tasks):
                    task.result()
                    completed += 1
                    print(f"Rendered {completed}/{len(cases)} {split} scenarios", flush=True)
        print("Joining clips into one MP4", flush=True)
        playlist = folder / "clips.txt"
        playlist.write_text("".join(f"file '{clip.name}'\n" for clip in clips), encoding="ascii")
        combined = folder / "combined.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                        "-f", "concat", "-safe", "0", "-i", str(playlist),
                        "-c", "copy", str(combined)], check=True)
        combined.replace(output)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--speed", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    render(args.root.resolve(), args.split, speed=args.speed)
