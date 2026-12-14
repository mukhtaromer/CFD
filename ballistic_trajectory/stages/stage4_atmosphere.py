"""Stage 4: International Standard Atmosphere and high-altitude shots.

Experiment: raise the muzzle velocity and compare the maximum range in
constant sea-level air with the range in the ISA, where air thins with height.
"""
import numpy as np
import matplotlib.pyplot as plt

from ballistics import Model, atmosphere as atm, launch_state, optimal_elevation, simulate
from ballistics.output import save, store
from ballistics.projectiles import SHELL

V0S = [300, 500, 700, 900, 1100, 1300, 1500, 1700]
V0_DEMO = 1500.0


def run():
    # --- Atmosphere profile
    h = np.linspace(0, 100e3, 1001)
    st = np.array([atm.isa_state(x) for x in h])
    fig, axs = plt.subplots(1, 3, figsize=(7.5, 3.6), sharey=True)
    axs[0].plot(st[:, 0], h / 1e3)
    axs[0].set_xlabel("Temperature [K]")
    axs[1].semilogx(st[:, 2], h / 1e3)
    axs[1].set_xlabel(r"Density [kg/m$^3$]")
    axs[2].plot(st[:, 3], h / 1e3)
    axs[2].set_xlabel("Speed of sound [m/s]")
    axs[0].set_ylabel("Height [km]")
    fig.suptitle("International Standard Atmosphere")
    save(fig, "s4_isa_profile")

    m_const = Model(SHELL, atmosphere=atm.constant)
    m_isa = Model(SHELL, atmosphere=atm.isa)

    # --- Maximum range vs muzzle velocity
    rows = []
    for v0 in V0S:
        th_c, R_c = optimal_elevation(m_const, v0, bounds=(25, 60))
        th_i, R_i = optimal_elevation(m_isa, v0, bounds=(30, 70))
        tr_i = simulate(m_isa, launch_state(v0, th_i, SHELL.mass))
        rows.append(dict(v0=v0, theta_const=th_c, R_const=R_c,
                         theta_isa=th_i, R_isa=R_i, apex_isa=tr_i.apex,
                         T_isa=tr_i.t_impact))
    v0 = np.array([r["v0"] for r in rows])
    fig, ax = plt.subplots()
    ax.plot(v0, [r["R_const"] / 1e3 for r in rows], "o-", label="Constant sea-level air")
    ax.plot(v0, [r["R_isa"] / 1e3 for r in rows], "s-", label="ISA")
    ax.set_xlabel("Muzzle velocity $v_0$ [m/s]")
    ax.set_ylabel("Maximum range [km]")
    ax.legend()
    save(fig, "s4_max_range_vs_v0")

    fig, ax = plt.subplots()
    ax.plot(v0, [r["theta_const"] for r in rows], "o-", label="Constant sea-level air")
    ax.plot(v0, [r["theta_isa"] for r in rows], "s-", label="ISA")
    ax.axhline(45, ls=":", c="grey")
    ax.set_xlabel("Muzzle velocity $v_0$ [m/s]")
    ax.set_ylabel("Elevation for max range [deg]")
    ax.legend()
    save(fig, "s4_optimal_angle")

    # --- One high-velocity shot in both atmospheres
    demo = next(r for r in rows if r["v0"] == V0_DEMO)
    th = demo["theta_isa"]
    s0 = launch_state(V0_DEMO, th, SHELL.mass)
    tr_c = simulate(m_const, s0)
    tr_i = simulate(m_isa, s0)
    fig, ax = plt.subplots()
    ax.plot(tr_c.s[0] / 1e3, tr_c.s[1] / 1e3, label="Constant sea-level air")
    ax.plot(tr_i.s[0] / 1e3, tr_i.s[1] / 1e3, label="ISA")
    ax.set_xlabel("Downrange [km]")
    ax.set_ylabel("Height [km]")
    ax.set_title(f"$v_0$ = {V0_DEMO:.0f} m/s, θ = {th:.1f}°")
    ax.set_aspect("equal")
    ax.legend()
    save(fig, "s4_high_altitude_shot")

    # Drag deceleration along the ISA shot, as a fraction of g
    rho = np.array([m_isa.atmosphere(y)[0] for y in tr_i.s[1]])
    M = m_isa.mach(tr_i.s)
    sp = np.hypot(tr_i.s[3], tr_i.s[4])
    cd = np.array([SHELL.cd(x) for x in M])
    a_drag = 0.5 * rho * cd * SHELL.area * sp**2 / SHELL.mass / m_isa.g
    fig, ax = plt.subplots()
    ax.semilogy(tr_i.t, a_drag)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Drag deceleration / g")
    ax.set_title("ISA shot: drag almost vanishes in thin air")
    save(fig, "s4_drag_along_flight")

    res = dict(
        rows=rows, v0_demo=V0_DEMO, theta_demo=th,
        R_demo_const=tr_c.range, R_demo_isa=tr_i.range,
        apex_demo_const=tr_c.apex, apex_demo_isa=tr_i.apex,
        T_demo_isa=tr_i.t_impact,
        drag_max_g=float(a_drag.max()), drag_min_g=float(a_drag.min()),
        rho_apex=float(m_isa.atmosphere(tr_i.apex)[0]),
    )
    store("stage4", res)
    return res


if __name__ == "__main__":
    r = run()
    for row in r.pop("rows"):
        print({k: round(v, 1) for k, v in row.items()})
    for k, v in r.items():
        print(f"{k:16s} {v}")
