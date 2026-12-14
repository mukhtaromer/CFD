"""Stage 3: Mach-dependent drag (G7) for a 155 mm-class shell, sea-level air everywhere.

Results: C_D(M) curve, Mach number along the flight, where the shell goes
subsonic, and the error from using a constant C_D instead.
"""
import numpy as np
import matplotlib.pyplot as plt

from ballistics import Model, Projectile, drag, launch_state, simulate
from ballistics.atmosphere import A0
from ballistics.output import save, store
from ballistics.projectiles import SHELL

V0 = 800.0
THETA = 45.0


def crossings(t, x, M):
    """Times and downrange positions where M crosses 1."""
    out = []
    for i in range(len(M) - 1):
        if (M[i] - 1) * (M[i + 1] - 1) < 0:
            f = (1 - M[i]) / (M[i + 1] - M[i])
            out.append((t[i] + f * (t[i + 1] - t[i]), x[i] + f * (x[i + 1] - x[i]),
                        "down" if M[i] > 1 else "up"))
    return out


def run():
    s0 = launch_state(V0, THETA, SHELL.mass)
    m = Model(SHELL)
    tr = simulate(m, s0)
    M = m.mach(tr.s)
    cross = crossings(tr.t, tr.s[0], M)

    M0 = V0 / A0
    cd_muzzle = drag.g7(M0)
    cd_sub = drag.g7(0.5)
    variants = {
        "G7 (Mach dependent)": tr,
        f"Constant C_D = {cd_muzzle:.3f} (muzzle)": simulate(
            Model(Projectile("", SHELL.mass, SHELL.diameter, drag.constant(cd_muzzle))), s0),
        f"Constant C_D = {cd_sub:.3f} (subsonic)": simulate(
            Model(Projectile("", SHELL.mass, SHELL.diameter, drag.constant(cd_sub))), s0),
    }
    vac = simulate(Model(SHELL, vacuum=True), s0)

    # --- C_D(M)
    Ms = np.linspace(0, 4, 400)
    fig, ax = plt.subplots()
    ax.plot(Ms, [drag.g7(x) for x in Ms])
    ax.plot(drag.G7_MACH, drag.G7_CD, ".", ms=3, c="k", alpha=0.5, label="Table points")
    ax.axvline(1, ls=":", c="grey")
    ax.set_xlim(0, 4)
    ax.set_xlabel("Mach number M")
    ax.set_ylabel("$C_D$")
    ax.set_title("G7 standard drag function")
    ax.legend()
    save(fig, "s3_cd_g7")

    # --- Mach along the flight
    fig, ax = plt.subplots()
    ax.plot(tr.t, M)
    ax.axhline(1, ls=":", c="grey")
    for tc, xc, d in cross:
        ax.plot(tc, 1, "o", c="C3")
        ax.annotate(f"{'super→sub' if d == 'down' else 'sub→super'}\nt = {tc:.1f} s",
                    (tc, 1), xytext=(8, 12), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Mach number")
    ax.set_title(f"155 mm shell, $v_0$ = {V0:.0f} m/s, θ = {THETA:.0f}°, sea-level air")
    save(fig, "s3_mach_along_flight")

    # --- Trajectories
    fig, ax = plt.subplots()
    for lab, t_ in variants.items():
        ax.plot(t_.s[0] / 1e3, t_.s[1] / 1e3, label=lab.replace("C_D", "$C_D$"))
    for tc, xc, d in cross:
        y = np.interp(tc, tr.t, tr.s[1])
        ax.plot(xc / 1e3, y / 1e3, "o", c="C3", ms=5)
    ax.set_xlabel("Downrange [km]")
    ax.set_ylabel("Height [km]")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "s3_trajectories")

    names = list(variants)
    res = dict(
        v0=V0, theta=THETA, mass=SHELL.mass, diameter=SHELL.diameter, M0=M0,
        cd_muzzle=cd_muzzle, cd_sub=cd_sub,
        R_g7=tr.range, H_g7=tr.apex, T_g7=tr.t_impact,
        R_cd_muzzle=variants[names[1]].range, R_cd_sub=variants[names[2]].range,
        R_vac=vac.range,
        M_min=float(M.min()), M_impact=float(M[-1]),
        crossings=[dict(t=float(c[0]), x=float(c[1]), kind=c[2]) for c in cross],
    )
    res["err_cd_muzzle"] = (res["R_cd_muzzle"] - res["R_g7"]) / res["R_g7"]
    res["err_cd_sub"] = (res["R_cd_sub"] - res["R_g7"]) / res["R_g7"]
    store("stage3", res)
    return res


if __name__ == "__main__":
    for k, v in run().items():
        print(f"{k:16s} {v}")
