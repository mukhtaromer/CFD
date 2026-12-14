"""A hand-written classical Runge-Kutta (RK4) integrator with ground-impact detection.

The impact point is found with cubic Hermite interpolation between the last
two steps. Hermite interpolation uses the state and its derivative at both
ends of the step and is fourth-order accurate, so locating the impact does
not spoil the overall fourth-order accuracy of RK4.
"""
import numpy as np
from scipy.optimize import brentq


def rk4_step(f, t, y, h):
    k1 = np.asarray(f(t, y))
    k2 = np.asarray(f(t + h / 2, y + h / 2 * k1))
    k3 = np.asarray(f(t + h / 2, y + h / 2 * k2))
    k4 = np.asarray(f(t + h, y + h * k3))
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4_fixed(f, y0, t_end, h):
    """Integrate from t = 0 to t_end (a whole number of steps of size ~h)."""
    n = max(1, int(round(t_end / h)))
    h = t_end / n
    y = np.asarray(y0, dtype=float)
    for k in range(n):
        y = rk4_step(f, k * h, y, h)
    return y


def _hermite(s, h, y0, y1, f0, f1):
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    return h00 * y0 + h10 * h * f0 + h01 * y1 + h11 * h * f1


def rk4_trajectory(f, y0, h, t_max=1e4, ground=1):
    """Integrate with fixed step h until state[ground] crosses zero going down.

    Returns (t, Y): times and states (rows), with the impact point as the last row.
    """
    y = np.asarray(y0, dtype=float)
    t = 0.0
    ts, ys = [t], [y]
    while t < t_max:
        y_new = rk4_step(f, t, y, h)
        if y_new[ground] < 0.0 <= y[ground]:
            f0 = np.asarray(f(t, y))
            f1 = np.asarray(f(t + h, y_new))
            s = brentq(lambda s: _hermite(s, h, y[ground], y_new[ground],
                                          f0[ground], f1[ground]), 0.0, 1.0,
                       xtol=1e-15)
            ts.append(t + s * h)
            ys.append(_hermite(s, h, y, y_new, f0, f1))
            break
        t += h
        y = y_new
        ts.append(t)
        ys.append(y)
    return np.array(ts), np.array(ys)
