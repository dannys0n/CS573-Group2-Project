# Learning to Intercept an Evader in 2D - CS573 Group 2

## Run the notebook

1. Extract the submission and open a terminal in this folder. Use Python 3.12.
2. On Windows run `setup.cmd`. On other systems run `python -m venv .venv`, activate it, and run `python -m pip install -r requirements.txt`.
3. Start JupyterLab with `.venv\Scripts\python.exe -m jupyter lab` on Windows or `python -m jupyter lab` in the activated environment. Open [project.ipynb](project.ipynb), select that Python environment as the kernel, and run all cells.
4. The notebook loads the included PPO checkpoints and regenerates the 252-case validation video by default. Set `RECORD_FULL = False` in the setup cell to review the saved video. To rerun training separately, use `python helpers/train_final_ppo.py run runs/new-benchmark --horizon-sweep` in the same environment. The original benchmark and presentation assets remain in the packaged run.

## Submission files

| Item | Location |
|---|---|
| Notebook | [project.ipynb](project.ipynb) |
| Python helpers | [helpers/](helpers/) |
| Data | [Test scenario manifest](runs/prediction-horizons/test_manifest.json), [test episodes](runs/prediction-horizons/test_episodes.csv), [screening scenarios](runs/prediction-horizons/screen/development_manifest.json), [confirmation scenarios](runs/prediction-horizons/confirm/development_manifest.json) |
| Trained checkpoints and protocol | [Frozen run files](runs/prediction-horizons/) |
| Demo video | [Curated five-case replay](runs/prediction-horizons/curated-replay.mp4) |
| Validation video | [Full 252-case replay](runs/prediction-horizons/validation-replay.mp4) |
| Group contribution | [MEMBERS_CONTRIBUTION.md](MEMBERS_CONTRIBUTION.md) |
| IEEE-style references | [REFERENCES.md](REFERENCES.md) |

The simulator generates the training experience. The included data describes the evaluation scenarios and records the episode outcomes and validation history.
