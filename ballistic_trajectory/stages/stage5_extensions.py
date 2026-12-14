"""Stage 5: extensions on the 155 mm shell in the ISA.

a) Wind: head, tail and cross wind.
b) Earth's rotation (Coriolis) at Raufoss, 60.7 deg N, for four firing directions.
c) Range extension: rocket assist and a simple base-bleed drag reduction.
d) Fire control: the two elevations that hit a target at a given distance.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from ballistics import (Model, atmosphere as atm, coriolis_omega, launch_state,
                        optimal_elevation, range_at, simulate)
from ballistics.output import save, store
from ballistics.projectiles import SHELL

V0 = 800.0
THETA = 45.0
LAT_RAUFOSS = 60.7
TARGET = 20000.0

# Rocket assist: 4 kg propellant burnt between t = 3 s and 7 s, specific impulse 2000 N s/kg
RAP_START, RAP_BURN, RAP_PROP, RAP_ISP = 3.0, 4.0, 4.0, 2000.0
# Base bleed: C_D reduced by 20 % for the first 30 s (crude: real base bleed acts on base drag)
BB_FACTOR, BB_TIME = 0.8, 30.0


def rap_thrust(t):
    if RAP_START <= t < RAP_START + RAP_BURN:
        mdot = RAP_PROP / RAP_BURN
        return RAP_ISP * mdot, mdot
    return 0.0, 0.0


def base_bleed(t):
    return BB_FACTOR if t < BB_TIME else 1.0


def run():
    s0 = launch_state(V0, THETA, SHELL.mass)
    base = simulate(Model(SHELL, atmosphere=atm.isa), s0)

    # --- a) Wind (10 m/s)
    winds = {"No wind": (0, 0, 0), "Head wind 10 m/s": (-10, 0, 0),
             "Tail wind 10 m/s": (10, 0, 0), "Cross wind 10 m/s (from left)": (0, 0, 10)}
    wind_res = {}
    for name, W in winds.items():
        tr = simulate(Model(SHELL, atmosphere=atm.isa, wind=W), s0)
        wind_res[name] = dict(range=tr.range, drift=tr.drift)

    # --- b) Coriolis at Raufoss
    cor_res = {}
    for name, az in (("North", 0.0), ("East", 90.0), ("South", 180.0), ("West", 270.0)):
        tr = simulate(Model(SHELL, atmosphere=atm.isa,
                            omega=coriolis_omega(LAT_RAUFOSS, az)), s0)
        cor_res[name] = dict(azimuth=az, range=tr.range,
                             d_range=tr.range - base.range, drift=tr.drift)

    # --- c) Range extension
    tr_rap = simulate(Model(SHELL, atmosphere=atm.isa, thrust=rap_thrust), s0)
    tr_bb = simulate(Model(SHELL, atmosphere=atm.isa, drag_factor=base_bleed), s0)
    fig, ax = plt.subplots()
    ax.plot(base.s[0] / 1e3, base.s[1] / 1e3, label=f"Standard shell: {base.range/1e3:.1f} km")
    ax.plot(tr_rap.s[0] / 1e3, tr_rap.s[1] / 1e3,
            label=f"Rocket assist: {tr_rap.range/1e3:.1f} km")
    ax.plot(tr_bb.s[0] / 1e3, tr_bb.s[1] / 1e3,
            label=f"Base bleed (−20 % $C_D$): {tr_bb.range/1e3:.1f} km")
    ax.set_xlabel("Downrange [km]")
    ax.set_ylabel("Height [km]")
    ax.set_title(f"Range extension, $v_0$ = {V0:.0f} m/s, θ = {THETA:.0f}°, ISA")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    save(fig, "s5_range_extension")

    # --- d) Fire control: hit a target at TARGET metres
    m = Model(SHELL, atmosphere=atm.isa)
    th_max, R_max = optimal_elevation(m, V0, bounds=(30, 65))

    def miss(th):
        return range_at(m, V0, th) - TARGET

    th_low = brentq(miss, 5.0, th_max, xtol=1e-6)
    th_high = brentq(miss, th_max, 85.0, xtol=1e-6)
    tr_low = simulate(m, launch_state(V0, th_low, SHELL.mass))
    tr_high = simulate(m, launch_state(V0, th_high, SHELL.mass))
    fig, ax = plt.subplots()
    ax.plot(tr_low.s[0] / 1e3, tr_low.s[1] / 1e3,
            label=f"Low angle {th_low:.2f}°, {tr_low.t_impact:.0f} s")
    ax.plot(tr_high.s[0] / 1e3, tr_high.s[1] / 1e3,
            label=f"High angle {th_high:.2f}°, {tr_high.t_impact:.0f} s")
    ax.plot(TARGET / 1e3, 0, "rv", ms=9, label="Target")
    ax.set_xlabel("Downrange [km]")
    ax.set_ylabel("Height [km]")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    save(fig, "s5_fire_control")

    res = dict(
        v0=V0, theta=THETA, R_base=base.range, T_base=base.t_impact, wind=wind_res, coriolis=cor_res,
        lat=LAT_RAUFOSS,
        R_rap=tr_rap.range, gain_rap=tr_rap.range / base.range - 1,
        rap=dict(start=RAP_START, burn=RAP_BURN, prop=RAP_PROP, isp=RAP_ISP,
                 thrust=RAP_ISP * RAP_PROP / RAP_BURN),
        R_bb=tr_bb.range, gain_bb=tr_bb.range / base.range - 1,
        bb=dict(factor=BB_FACTOR, time=BB_TIME),
        target=TARGET, theta_max=th_max, R_max=R_max,
        theta_low=th_low, theta_high=th_high,
        T_low=tr_low.t_impact, T_high=tr_high.t_impact,
        hit_low=tr_low.range, hit_high=tr_high.range,
    )
    store("stage5", res)
    return res


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1))
