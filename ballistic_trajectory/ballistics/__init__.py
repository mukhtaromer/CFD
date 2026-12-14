"""Point-mass exterior ballistics: vacuum, drag, Mach-dependent drag, ISA, extensions."""
from . import atmosphere, drag, integrate
from .model import (Model, Projectile, Trajectory, coriolis_omega, launch_state,
                    optimal_elevation, range_at, simulate)
