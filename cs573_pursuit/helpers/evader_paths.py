"""Continuous, time-parameterized evader paths in world units."""
import numpy as np

INSET = .16
CORNER = .28
SPEED = .17
STRAIGHT = 3 - 2 * (INSET + CORNER)
ARC = np.pi * CORNER / 2
QUARTER = STRAIGHT + ARC
PERIMETER_PERIOD = 4 * QUARTER / SPEED
WEAVE_PERIOD = 54.


def perimeter(t):
    distance = (SPEED * t) % (4 * QUARTER)
    side = int(distance // QUARTER)
    along = distance - side * QUARTER
    if along < STRAIGHT:
        point = np.array([INSET + CORNER + along, INSET])
        direction = np.array([1., 0.])
    else:
        angle = (along - STRAIGHT) / CORNER - np.pi / 2
        normal = np.array([np.cos(angle), np.sin(angle)])
        point = np.array([3 - INSET - CORNER, INSET + CORNER]) + CORNER * normal
        direction = np.array([-normal[1], normal[0]])
    angle = side * np.pi / 2
    c, s = round(np.cos(angle)), round(np.sin(angle))
    rotate = np.array([[c, -s], [s, c]])
    return rotate @ (point - 1.5) + 1.5, SPEED * (rotate @ direction)


def directional_weave(t):
    """Sweep side to side while oscillating across the direction of travel."""
    w = 2 * np.pi / WEAVE_PERIOD
    phase = w * t
    # Smooth turnarounds with four lateral oscillations per traverse.
    point = np.array([1.5 - 1.23*np.cos(phase), 1.5 + .12*np.sin(8*phase)])
    velocity = w * np.array([1.23*np.sin(phase), .96*np.cos(8*phase)])
    return point, velocity


FIGURE_EIGHT_PERIOD = 2*np.pi / .12


def figure_eight(t):
    phase = .12 * t
    point = 1.5 + np.array([.85*np.sin(phase), .45*np.sin(2*phase)])
    velocity = .12 * np.array([.85*np.cos(phase), .90*np.cos(2*phase)])
    return point, velocity
