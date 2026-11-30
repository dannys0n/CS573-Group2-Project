"""Render frozen checkpoint replays. Accelerated replays omit timeout-only tails."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import imageio_ffmpeg
import numpy as np
import torch
from stable_baselines3 import PPO

from experiment import CLASSICS, batch, digest, play, read, rollout, scenario
from fast_render import render_trajectories

DEMO_CASES = [
    scenario(51, i, behavior)
    for i, behavior in enumerate(("random", "away", "lateral", "burst-and-turn", "dodge"))
]


def render(root, mode):
    speed = {"curated": 1, "full": 4, "realtime": 1}[mode]
    frozen = read(root / "frozen.json")
    cases = DEMO_CASES if mode == "curated" else read(root / "test_manifest.json")
    assert digest(root / "test_manifest.json") == frozen["test_manifest"]
    torch.set_num_threads(1)
    models = {name: batch(controller) for name, controller in CLASSICS.items()}
    seed = 201
    for arm in ("flat", "curriculum"):
        name = f"{arm}-{seed}-{frozen['gamma']}"
        path = root / name / "best.zip"
        assert digest(path) == frozen["models"][name]
        models[f"PPO {arm}"] = partial(play, PPO.load(path, device="cpu"))

    destination = root / f"demo_{mode}.mp4"
    output = destination.with_suffix(".pending.mp4")
    with TemporaryDirectory(prefix="replay-", dir=root) as work:
        folder = Path(work)
        clips = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(cases), 16):
                group = cases[start:start + 16]
                trajectories = [[] for _ in group]
                for name, model in models.items():
                    rows, paths = rollout(model, group, gamma=frozen["gamma"], paths=True)
                    for target, status, track in zip(trajectories, rows, paths):
                        target.append((name, status, (np.asarray(track) + 1) / 2))
                tasks = []
                for i, (case, records) in enumerate(zip(group, trajectories), start):
                    clip = folder / f"{i:04}.mp4"
                    clips.append(clip)
                    tasks.append(pool.submit(render_trajectories, records, case["behavior"],
                                             case["seed"], clip, dt=.05, capture_radius=.03 / 3,
                                             dpi=84, speed=speed))
                for task in tasks:
                    task.result()
        playlist = folder / "clips.txt"
        playlist.write_text("".join(f"file '{p.name}'\n" for p in clips), encoding="utf-8")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                        "-y", "-f", "concat", "-safe", "0", "-i", str(playlist),
                        "-c", "copy", str(output)], check=True)
    output.replace(destination)
    print(destination)
