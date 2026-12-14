"""The projectiles used in the stages.

The shell is a generic 155 mm-class boat-tailed shell, not a real product:
its drag is the G7 curve with form factor 1, an assumption stated in the report.
"""
import math

from . import drag
from .model import Projectile

STEEL_DENSITY = 7850.0   # kg/m^3

_d_ball = 0.050
STEEL_BALL = Projectile(
    name="Steel sphere, d = 50 mm",
    mass=STEEL_DENSITY * math.pi / 6 * _d_ball**3,      # 0.514 kg
    diameter=_d_ball,
    cd=drag.constant(0.47),
)

SHELL = Projectile(
    name="Generic 155 mm shell (G7, i = 1)",
    mass=43.0,
    diameter=0.155,
    cd=drag.g7,
)
