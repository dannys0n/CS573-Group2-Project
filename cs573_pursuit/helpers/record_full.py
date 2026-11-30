"""Record current pursuit validation and test chases with persistent progress."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=Path("runs/prediction-horizons"))
    parser.add_argument("split", nargs="?", choices=("all", "validation", "test", "curated"),
                        default="all")
    parser.add_argument("--replace", action="store_true", help="Regenerate an existing MP4.")
    args = parser.parse_args()
    root = args.run.resolve()
    if not (root / "frozen.json").is_file():
        parser.error(f"No frozen run found at {root}")
    splits = ("validation", "test") if args.split == "all" else (args.split,)
    script = Path(__file__).with_name("train_final_ppo.py")
    for split in splits:
        output = root / f"{split}-replay.mp4"
        if output.is_file() and output.stat().st_size > 0 and not args.replace:
            print(f"Using existing recording: {output}", flush=True)
            continue
        log_dir = root / "replay-logs"
        log_dir.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        log = log_dir / f"{split}-{stamp}.log"
        print(f"Recording {split}. Progress log: {log}", flush=True)
        command = [sys.executable, "-u", "-B", str(script), "record", str(root), split]
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        with log.open("w", encoding="utf-8") as stream:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  encoding="utf-8", errors="replace", env=env) as child:
                try:
                    for line in child.stdout:
                        stream.write(line)
                        stream.flush()
                        print(line, end="", flush=True)
                except KeyboardInterrupt:
                    child.terminate()
                    raise
                if child.wait():
                    raise SystemExit(f"Recording failed. See {log}")


if __name__ == "__main__":
    main()
