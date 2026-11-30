"""Fixed-budget curriculum shared by every paired PPO training run.

Only the training distribution changes. The benchmark, validation and test
simulators retain their original full-difficulty rules.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Level:
    name: str
    start: float
    separation: tuple[float, float]
    behavior: str
    speed_scale: float


LEVELS = (
    Level('Reach stationary target', 0.0, (.15, .35), 'stationary', 0.0),
    Level('Intercept slow target', .10, (.30, .60), 'straight', .5),
    Level('Intercept full-speed target', .20, (.60, 1.0), 'straight', 1.0),
    Level('Follow random turns', .30, (.60, 1.0), 'random', 1.0),
    Level('Capture escaping target (full task)', .40, (.60, 1.0), 'mixed', 1.0),
)
FULL_LEVEL = len(LEVELS) - 1


def level_at(transitions, total):
    """Select stage at a rollout boundary using the actual rounded budget."""
    if total <= 0:
        raise ValueError('Training budget must be positive.')
    fraction = transitions / total
    return max(i for i, level in enumerate(LEVELS) if fraction >= level.start)


def level_progress(transitions, total, index):
    """Approximate progress within a stage (boundaries round to rollouts)."""
    start = LEVELS[index].start
    end = LEVELS[index+1].start if index < FULL_LEVEL else 1.0
    return max(0., min(1., (transitions / total - start) / (end-start)))
