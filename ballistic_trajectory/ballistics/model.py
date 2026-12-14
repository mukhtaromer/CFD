"""Point-mass (3-DOF) projectile model.

State vector s = [x, y, z, u, v, w, m]
  x  downrange [m], y up [m], z cross-range, positive to the right [m]
  u, v, w  ground-relative velocity components [m/s]
  m  mass [kg] (changes only while a rocket motor burns)

Forces: gravity, aerodynamic drag on the air-relative velocity, optional
thrust along the air-relative velocity, optional Coriolis acceleration.
"""
import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from . import atmosphere as atm

OMEGA_EARTH = 7.2921159e-5   # Earth's rotation rate [rad/s]


@dataclass
class Projectile:
    name: str
    mass: float                       # launch mass [kg]
    diameter: float                   # reference diameter [m]
    cd: Callable[[float], float]      # C_D as a function of Mach number
    form_factor: float = 1.0          # multiplies cd

    @property
    def area(self):
        return math.pi * self.diameter**2 / 4

    def ballistic_coefficient(self, cd_value):
        """beta = m / (C_D A) [kg/m^2]."""
        return self.mass / (cd_value * self.form_factor * self.area)


def coriolis_omega(latitude_deg, azimuth_deg):
    """Earth's rotation vector in the local firing frame (x downrange, y up, z right).

    azimuth: firing direction, degrees clockwise from north.
    """
    phi = math.radians(latitude_deg)
    A = math.radians(azimuth_deg)
    return (OMEGA_EARTH * math.cos(phi) * math.cos(A),
            OMEGA_EARTH * math.sin(phi),
            -OMEGA_EARTH * math.cos(phi) * math.sin(A))


@dataclass
class Model:
    projectile: Projectile
    atmosphere: Callable[[float], tuple] = atm.constant
    vacuum: bool = False
    g: float = atm.G0
    wind: Sequence[float] = (0.0, 0.0, 0.0)          # ground-relative wind [m/s]
    omega: Optional[Sequence[float]] = None          # rotation vector, local frame
    thrust: Optional[Callable[[float], tuple]] = None   # t -> (thrust N, mdot kg/s)
    drag_factor: Optional[Callable[[float], float]] = None  # t -> multiplier on C_D

    def rhs(self, t, s):
        x, y, z, u, v, w, m = s
        ax, ay, az, dm = 0.0, -self.g, 0.0, 0.0

        ur, vr, wr = u - self.wind[0], v - self.wind[1], w - self.wind[2]
        sp = math.sqrt(ur * ur + vr * vr + wr * wr)

        if not self.vacuum and sp > 0.0:
            rho, a = self.atmosphere(y)
            p = self.projectile
            cd = p.cd(sp / a) * p.form_factor
            if self.drag_factor is not None:
                cd *= self.drag_factor(t)
            k = 0.5 * rho * cd * p.area * sp / m
            ax -= k * ur
            ay -= k * vr
            az -= k * wr

        if self.thrust is not None:
            T, mdot = self.thrust(t)
            if T > 0.0 and sp > 0.0:
                ax += T / m * ur / sp
                ay += T / m * vr / sp
                az += T / m * wr / sp
            dm = -mdot

        if self.omega is not None:          # a_c = -2 Omega x V
            ox, oy, oz = self.omega
            ax -= 2 * (oy * w - oz * v)
            ay -= 2 * (oz * u - ox * w)
            az -= 2 * (ox * v - oy * u)

        return [u, v, w, ax, ay, az, dm]

    def mach(self, s):
        """Mach number for each column of a state array (7 x N)."""
        ur = s[3] - self.wind[0]
        vr = s[4] - self.wind[1]
        wr = s[5] - self.wind[2]
        sp = np.sqrt(ur**2 + vr**2 + wr**2)
        a = np.array([self.atmosphere(h)[1] for h in s[1]])
        return sp / a


def launch_state(v0, elevation_deg, mass, height=0.0):
    th = math.radians(elevation_deg)
    return [0.0, height, 0.0, v0 * math.cos(th), v0 * math.sin(th), 0.0, mass]


def _ground(t, s):
    return s[1]


_ground.terminal = True
_ground.direction = -1


@dataclass
class Trajectory:
    t: np.ndarray          # times, sampled for plotting
    s: np.ndarray          # states, 7 x N
    t_impact: float
    impact: np.ndarray     # state at impact

    @property
    def range(self):
        return self.impact[0]

    @property
    def drift(self):
        return self.impact[2]

    @property
    def apex(self):
        return self.s[1].max()


def simulate(model, s0, t_max=2000.0, rtol=1e-10, atol=1e-9, n_out=1500):
    """Fly until ground impact using SciPy's 8th-order Dormand-Prince (DOP853)."""
    sol = solve_ivp(model.rhs, (0.0, t_max), s0, method="DOP853",
                    rtol=rtol, atol=atol, events=_ground, dense_output=True)
    if sol.t_events[0].size:
        t_imp = sol.t_events[0][0]
        s_imp = sol.y_events[0][0]
    else:
        t_imp, s_imp = sol.t[-1], sol.y[:, -1]
    t = np.linspace(0.0, t_imp, n_out)
    s = sol.sol(t)
    s[:, -1] = s_imp
    return Trajectory(t, s, t_imp, s_imp)


def range_at(model, v0, elevation_deg, **kw):
    p = model.projectile
    return simulate(model, launch_state(v0, elevation_deg, p.mass), n_out=2, **kw).range


def optimal_elevation(model, v0, bounds=(20.0, 70.0), **kw):
    """Elevation [deg] that gives maximum range, and that range [m]."""
    res = minimize_scalar(lambda th: -range_at(model, v0, th, rtol=1e-9, **kw),
                          bounds=bounds, method="bounded",
                          options={"xatol": 1e-3})
    return res.x, -res.fun
