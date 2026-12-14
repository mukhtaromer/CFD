"""Stage 1: flight in a vacuum.

Checks: own RK4 and SciPy against the exact solution, optimum angle = 45 deg.
"""
import math

import numpy as np
import matplotlib.pyplot as plt

from ballistics import Model, launch_state, simulate
from ballistics.integrate import rk4_trajectory
from ballistics.output import save, store
from ballistics.projectiles import STEEL_BALL

G = 9.80665
V0 = 100.0
THETA = 30.0


def exact(v0, th_deg):
    th = math.radians(th_deg)
    R = v0**2 * math.sin(2 * th) / G
    T = 2 * v0 * math.sin(th) / G
    H = (v0 * math.sin(th))**2 / (2 * G)
    return R, T, H


def run():
    m = Model(STEEL_BALL, vacuum=True, g=G)
    R_ex, T_ex, H_ex = exact(V0, THETA)
    s0 = launch_state(V0, THETA, STEEL_BALL.mass)

    # Own RK4 with impact found by Hermite interpolation
    t_rk, Y_rk = rk4_trajectory(m.rhs, s0, h=0.05)
    R_rk, T_rk = Y_rk[-1, 0], t_rk[-1]
    # SciPy DOP853 with an event function
    tr = simulate(m, s0)

    # Range vs elevation, numerical vs exact
    angles = np.arange(5.0, 86.0, 1.0)
    R_num = np.array([simulate(m, launch_state(V0, a, 1.0), n_out=2).range for a in angles])
    R_exa = np.array([exact(V0, a)[0] for a in angles])
    best = angles[np.argmax(R_num)]

    # Figure: trajectories
    fig, ax = plt.subplots()
    for a in (15, 30, 45, 60, 75):
        tr_a = simulate(m, launch_state(V0, a, 1.0))
        ax.plot(tr_a.s[0], tr_a.s[1], label=f"{a}°")
    ax.set_xlabel("Downrange x [m]")
    ax.set_ylabel("Height y [m]")
    ax.set_title(f"Vacuum trajectories, $v_0$ = {V0:.0f} m/s")
    ax.set_aspect("equal")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, "s1_vacuum_trajectories")

    # Figure: range vs angle
    fig, ax = plt.subplots()
    ax.plot(angles, R_exa, "k-", lw=2.5, alpha=0.35, label=r"Exact $v_0^2\sin 2\theta/g$")
    ax.plot(angles, R_num, "o", ms=3, label="Simulation (DOP853)")
    ax.axvline(45, ls=":", c="grey")
    ax.set_xlabel(r"Elevation $\theta$ [deg]")
    ax.set_ylabel("Range [m]")
    ax.legend()
    save(fig, "s1_range_vs_angle")

    res = dict(
        v0=V0, theta=THETA, R_exact=R_ex, T_exact=T_ex, H_exact=H_ex,
        R_rk4=R_rk, T_rk4=T_rk, err_R_rk4=abs(R_rk - R_ex), h_rk4=0.05,
        R_scipy=tr.range, err_R_scipy=abs(tr.range - R_ex),
        best_angle=float(best),
        max_err_sweep=float(np.max(np.abs(R_num - R_exa))),
    )
    store("stage1", res)
    return res


if __name__ == "__main__":
    for k, v in run().items():
        print(f"{k:16s} {v}")
