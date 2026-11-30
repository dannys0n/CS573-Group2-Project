"""Local interactive frontend for the trained pursuit-evasion benchmark."""
import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit
import webbrowser

from runtime import limit_threads
limit_threads()
import numpy as np
import torch
from stable_baselines3 import PPO

from baselines import greedy, predictive
from experiment import digest, read
from experiment_env import ExperimentEnv
from start_scenarios import diverse_case, PERIOD
from train_final_ppo import DiagnosticScenario, TEST_BEHAVIORS
from train_speed_sweep import CAPS, baseline

ROOT = Path(__file__).resolve().parents[1]


class InteractiveScenario(DiagnosticScenario):
    manual = None

    def _evader_action(self):
        return super()._evader_action() if self.manual is None else self.manual


class Simulation:
    def __init__(self, run):
        self.run = run
        frozen = read(run / "frozen.json")
        self.choices = {"Greedy": None, "Predictive": None}
        models = {Path(relative).name: (run / relative / "best.zip", sha)
                  for relative, sha in frozen["models"].items()}
        selected = frozen["selected"]
        if selected not in models:
            raise ValueError("The selected checkpoint is missing from the frozen model list.")
        for name in [selected, *(name for name in models if name != selected)]:
            seed = name.rsplit("-", 2)[1]
            label = f"PPO {frozen['setting']} · seed {seed}"
            if name == selected:
                label += " (selected)"
            self.choices[label] = models[name]
        self.models = {}
        self.env = None

    def reset(self, data):
        behavior, cap, chaser = data["behavior"], float(data["cap"]), data["chaser"]
        if behavior not in TEST_BEHAVIORS or cap not in CAPS or chaser not in self.choices:
            raise ValueError("Choose a listed behavior, speed cap and chaser.")
        case = diverse_case(behavior, 98000000, 0, "center")
        if "positions" in data:
            positions = np.asarray(data["positions"], dtype=float)
            if positions.shape != (2, 2) or not np.isfinite(positions).all() or not ((.05 <= positions) & (positions <= 2.95)).all():
                raise ValueError("Place both agents inside the arena.")
            if np.linalg.norm(positions[0] - positions[1]) <= .03:
                raise ValueError("Separate the starting points by more than the capture radius.")
        else:
            positions = np.asarray([case["pursuer_start"], case["evader_start"]])
        env = InteractiveScenario()
        env.reset(options=dict(case, pursuer_cap=cap))
        if behavior != "smooth-away":
            env.phase = min(np.linspace(0, PERIOD[behavior], 360, endpoint=False),
                            key=lambda phase: np.linalg.norm(env.target(phase - env.phase)[0] - positions[1]))
        self.obs, _ = ExperimentEnv.reset(env, options=dict(case, positions=positions))
        env.manual = None
        if chaser in ("Greedy", "Predictive"):
            action = partial(baseline, greedy if chaser == "Greedy" else predictive, cap)
        else:
            if chaser not in self.models:
                path, sha = self.choices[chaser]
                if digest(path) != sha:
                    raise ValueError(f"Checkpoint hash mismatch: {path.name}")
                self.models[chaser] = PPO.load(path, device="cpu")
            model = self.models[chaser]
            action = lambda obs: model.predict(obs, deterministic=True)[0]
        self.env, self.action = env, action
        self.outcome = "Ready"
        return self.state()

    def step(self, data):
        if self.env is None:
            raise ValueError("Start a scenario first.")
        steps = data.get("steps", 1)
        if type(steps) is not int or not 1 <= steps <= 16:
            raise ValueError("Playback step count must be an integer from 1 to 16.")
        direction = np.asarray(data.get("direction", (0, 0)), dtype=float)
        if direction.shape != (2,) or not np.isfinite(direction).all():
            raise ValueError("Invalid movement direction.")
        self.env.manual = None if data.get("scripted") else direction
        frames = []
        for _ in range(steps):
            if self.env.finished:
                break
            self.obs, _, done, _, info = self.env.step(self.action(self.obs))
            self.outcome = ("Captured" if info["captured"] else "Timed out") if done else "Running"
            frames.append([self.env.p.tolist(), self.env.e.tolist()])
        return dict(self.state(), frames=frames)

    def state(self):
        e = self.env
        return dict(positions=[e.p.tolist(), e.e.tolist()], time=e.steps * e.cfg.dt,
                    gap=float(np.linalg.norm(e.p-e.e)), mouse_speed=float(np.linalg.norm(e.ev)),
                    chaser_speed=float(np.linalg.norm(e.pv)), done=e.finished, outcome=self.outcome)


def serve(sim, port):
    class Handler(BaseHTTPRequestHandler):
        def send_data(self, body, kind, status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.send_data((ROOT / "play_pursuit.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/options":
                self.send_data(json.dumps(dict(behaviors=TEST_BEHAVIORS, caps=CAPS, chasers=list(sim.choices))).encode(),
                               "application/json")
            else:
                self.send_error(404)

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in ("/reset", "/step") or self.headers.get_content_type() != "application/json":
                self.send_error(400)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid request size.")
                data = json.loads(self.rfile.read(length))
                result = sim.reset(data) if path == "/reset" else sim.step(data)
                self.send_data(json.dumps(result).encode(), "application/json")
            except (ValueError, TypeError, KeyError, OSError) as error:
                self.send_data(json.dumps({"error": str(error)}).encode(), "application/json", 400)

        def log_message(self, *_):
            pass

    return HTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "prediction-horizons")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with serve(Simulation(args.run.resolve()), args.port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Interactive pursuit simulator: {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
