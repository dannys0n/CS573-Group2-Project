# CS573 Group 2 · Learning to Intercept an Evader in 2D

Open project.ipynb as the report and presentation. The current prediction-horizons pipeline compares five PPO reward settings, confirms the top challenger against control, and evaluates the winning setting on a locked test with both baselines.

## Setup and entry points

Run **setup.cmd** once with Python 3.12 or 3.13. Then run **.venv\Scripts\python.exe -m jupyterlab**. On macOS or Linux, create a virtual environment, install requirements.txt, and use its Python executable for the equivalent commands.

| Task | Windows command | Python equivalent |
|---|---|---|
| Train fully into a fresh folder | train_prediction_horizons.cmd runs\new-study | python helpers/train_final_ppo.py run runs/new-study --horizon-sweep |
| Record all validation and test cases | record_full.cmd | python helpers/record_full.py |
| Record a particular run and split | record_full.cmd runs\new-study test | python helpers/record_full.py runs/new-study test |

**Run All** verifies the included run, rebuilds the figures, and checks a matched replay. The notebook can also launch full training and recording. Set RUN_DIRECTORY to an unused path before enabling TRAIN_FROM_SCRATCH. Full training requires 18,284,544 transitions.

Recording reuses existing MP4s by default. Pass --replace to regenerate them. Full validation and test use 4x playback and 16x timeout-only tails. The curated demo plays at 1x. Full-render progress is written to the run's replay-logs directory.

## Submission files

- **project.ipynb** covers methods, figures, results, conclusions, the contribution statement, and AI disclosure.
- **runs/prediction-horizons** contains generated scenario data, results, settings, and all three frozen control checkpoints. The curated MP4 is bundled with the notebook. The full replays can be recreated with record_full.cmd or helpers/record_full.py.
- The notebook checks the manifest, checkpoint hashes, and frozen training and evaluation dependencies.

Before uploading, obtain group agreement on the contribution statement and confirm the AI disclosure and instructor approval for any included AI-generated material.

## Local browser tester

The working project includes play_pursuit.cmd. Run it to open the simulator in the browser, and stop it with Ctrl+C after testing.

Python modules are in **helpers/**. Run the commands above from the project folder.
