"""Stage 2: constant drag coefficient (steel sphere, C_D = 0.47, sea-level air).

Results: drag vs vacuum, optimum elevation below 45 deg, terminal velocity,
ballistic-coefficient similarity, RK4 convergence order.
"""
import math

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from ballistics import Model, Projectile, drag, launch_state, optimal_elevation, simulate
from ballistics.atmosphere import RHO0
from ballistics.integrate import rk4_fixed, rk4_trajectory
from ballistics.output import save, store
from ballistics.projectiles import STEEL_BALL

V0 = 150.0
THETA = 45.0
CD = 0.47


def run():
    p = STEEL_BALL
    m_drag = Model(p)
    m_vac = Model(p, vacuum=True)
    s0 = launch_state(V0, THETA, p.mass)
    tr_d = simulate(m_drag, s0)
    tr_v = simulate(m_vac, s0)

    # --- Trajectories with and without drag
    fig, ax = plt.subplots()
    ax.plot(tr_v.s[0], tr_v.s[1], "--", label="Vacuum")
    ax.plot(tr_d.s[0], tr_d.s[1], label=r"Drag, $C_D$ = 0.47")
    ax.set_xlabel("Downrange x [m]")
    ax.set_ylabel("Height y [m]")
    ax.set_title(f"{p.name}, $v_0$ = {V0:.0f} m/s, θ = {THETA:.0f}°")
    ax.set_aspect("equal")
    ax.legend()
    save(fig, "s2_drag_vs_vacuum")

    # --- Optimum elevation vs muzzle velocity
    v0s = np.array([20, 40, 60, 80, 100, 125, 150, 175, 200], float)
    opt = np.array([optimal_elevation(m_drag, v, bounds=(25, 50))[0] for v in v0s])
    th_opt150, R_opt150 = optimal_elevation(m_drag, V0, bounds=(25, 50))
    fig, ax = plt.subplots()
    ax.plot(v0s, opt, "o-")
    ax.axhline(45, ls=":", c="grey")
    ax.set_xlabel("Muzzle velocity $v_0$ [m/s]")
    ax.set_ylabel("Elevation for max range [deg]")
    save(fig, "s2_optimal_angle")

    # --- Terminal velocity: drop from rest, exact v(t) = v_t tanh(g t / v_t)
    g = m_drag.g
    vt = math.sqrt(2 * p.mass * g / (RHO0 * CD * p.area))
    tr_fall = simulate(m_drag, [0, 3000.0, 0, 0, 0, 0, p.mass])
    v_num = -tr_fall.s[4]
    v_ex = vt * np.tanh(g * tr_fall.t / vt)
    fig, ax = plt.subplots()
    ax.plot(tr_fall.t, v_ex, "k-", lw=2.5, alpha=0.35, label=r"Exact $v_t\tanh(gt/v_t)$")
    ax.plot(tr_fall.t[::40], v_num[::40], "o", ms=3, label="Simulation")
    ax.axhline(vt, ls=":", c="grey")
    ax.text(1, vt + 2, f"$v_t$ = {vt:.1f} m/s")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Fall speed [m/s]")
    ax.legend(loc="lower right")
    save(fig, "s2_terminal_velocity")

    # --- Ballistic coefficient: same beta, different mass and size
    q = Projectile("Twice the mass, twice the area", 2 * p.mass, p.diameter * math.sqrt(2),
                   drag.constant(CD))
    tr_q = simulate(Model(q), launch_state(V0, THETA, q.mass))
    beta_p, beta_q = p.ballistic_coefficient(CD), q.ballistic_coefficient(CD)

    # --- RK4 convergence (drag makes the solution non-polynomial)
    T_END = 5.0
    ref = solve_ivp(m_drag.rhs, (0, T_END), s0, method="DOP853",
                    rtol=1e-13, atol=1e-13).y[:, -1]
    hs = np.array([0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625])
    err = np.array([np.linalg.norm(rk4_fixed(m_drag.rhs, s0, T_END, h)[:2] - ref[:2])
                    for h in hs])
    order = np.log2(err[:-1] / err[1:])
    R_ref = simulate(m_drag, s0, rtol=1e-13, atol=1e-12, n_out=2).range
    err_R = np.array([abs(rk4_trajectory(m_drag.rhs, s0, h)[1][-1, 0] - R_ref) for h in hs])

    fig, ax = plt.subplots()
    ax.loglog(hs, err, "o-", label="Position error at t = 5 s")
    ax.loglog(hs, err_R, "s-", label="Range error (Hermite impact)")
    ax.loglog(hs, err[0] * (hs / hs[0])**4, "k:", label="Slope 4")
    ax.set_xlabel("Time step h [s]")
    ax.set_ylabel("Error [m]")
    ax.legend()
    save(fig, "s2_rk4_convergence")

    res = dict(
        v0=V0, theta=THETA, cd=CD, mass=p.mass, diameter=p.diameter,
        R_vac=tr_v.range, R_drag=tr_d.range, H_vac=tr_v.apex, H_drag=tr_d.apex,
        T_drag=tr_d.t_impact, v_impact=float(np.hypot(tr_d.impact[3], tr_d.impact[4])),
        theta_opt=th_opt150, R_opt=R_opt150,
        opt_table=[[float(a), float(b)] for a, b in zip(v0s, opt)],
        vt=vt, vt_num_end=float(v_num[-1]),
        vt_max_err=float(np.max(np.abs(v_num - v_ex))),
        beta=beta_p, beta_q=beta_q,
        beta_max_diff=float(np.max(np.abs(tr_q.s[:2] - tr_d.s[:2]))),
        R_q=tr_q.range,
        conv_h=hs.tolist(), conv_err=err.tolist(), conv_order=order.tolist(),
        conv_err_R=err_R.tolist(),
    )
    store("stage2", res)
    return res


if __name__ == "__main__":
    for k, v in run().items():
        print(f"{k:16s} {v}")
