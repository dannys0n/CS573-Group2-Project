# CS573 Group 2 · 20-minute presentation plan

Present from **project.ipynb**. The notebook shows the evidence and equations. These checkpoints are for rehearsal and handoffs. Assign speakers with the group so everyone participates.

| Time | Notebook section | What to explain in your own words |
|:--|:--|:--|
| 0:00–1:00 | Opening | Research question. Capture reliability and capture time can lead to different conclusions. |
| 1:00–3:00 | 1 · The chase and data | Show the arena rules, how the simulator generates cases, and how 19 scaled inputs are built. Explain why starts, behaviors, and caps vary. |
| 3:00–5:30 | 2 · Three ways to chase | Walk through the example of a target moving upward. Compare direct chase, projected interception, and learned acceleration. |
| 5:30–9:00 | 3 · PPO and rewards | Describe actor, critic, rollout, and clipped update. Explain the capture bonus, step cost, and worked shaping example. Distinguish forecast input from forecast reward. |
| 9:00–11:30 | 4 · Fresh validation | Explain the screen, fresh confirmation seeds, and locked test. Show the curve spread and explain why the strongest individual challenger run did not win configuration selection. |
| 11:30–14:30 | 5 · Test results | Start with capture counts. Call out smooth-away and the hardest cap. Explain the shared-capture timing result and why missed chases are absent from conditional times. |
| 14:30–18:30 | 6 · Recorded demo | Play the 3:13 curated replay. Use about 47 seconds total for two brief pauses and transitions. Compare predictive and PPO in smooth-away, then point out the PPO-first capture in directional weave. |
| 18:30–20:00 | 7 · Takeaway | Summarize reliability versus speed. Name the limits of three training seeds and one held-out behavior, and propose more seeds and a forecast-input ablation. |

**Q&A follows the 20 minutes.** Appendix A has the full PPO and forecast equations. Appendix B has screening and condition-level evidence, a code map, and a reproducibility check. The longer full validation replay is supplementary. The paced demo uses the curated recording.
