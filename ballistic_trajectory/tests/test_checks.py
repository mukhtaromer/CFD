"""The verification checks from the project plan, as automated tests.

    python -m pytest
"""
import math

import numpy as np
import pytest

from ballistics import Model, Projectile, atmosphere as atm, drag, launch_state, simulate
from ballistics.integrate import rk4_fixed, rk4_trajectory
from ballistics.projectiles import SHELL, STEEL_BALL
from scipy.integrate import solve_ivp

G = atm.G0


def test_vacuum_range_matches_exact():
    m = Model(STEEL_BALL, vacuum=True)
    for th in (15, 30, 45, 60):
        v = 100.0
        R = simulate(m, launch_state(v, th, 1.0)).range
        assert R == pytest.approx(v**2 * math.sin(math.radians(2 * th)) / G, abs=1e-8)


def test_own_rk4_matches_exact_in_vacuum():
    m = Model(STEEL_BALL, vacuum=True)
    t, Y = rk4_trajectory(m.rhs, launch_state(100.0, 30.0, 1.0), h=0.1)
    assert Y[-1, 0] == pytest.approx(100.0**2 * math.sin(math.radians(60)) / G, abs=1e-8)


def test_terminal_velocity():
    p = STEEL_BALL
    vt = math.sqrt(2 * p.mass * G / (atm.RHO0 * 0.47 * p.area))
    tr = simulate(Model(p), [0, 3000.0, 0, 0, 0, 0, p.mass])
    v_exact = vt * np.tanh(G * tr.t / vt)
    assert np.max(np.abs(-tr.s[4] - v_exact)) < 1e-6


def test_same_ballistic_coefficient_same_trajectory():
    p = STEEL_BALL
    q = Projectile("q", 3 * p.mass, p.diameter * math.sqrt(3), drag.constant(0.47))
    a = simulate(Model(p), launch_state(150, 40, p.mass))
    b = simulate(Model(q), launch_state(150, 40, q.mass))
    assert a.range == pytest.approx(b.range, rel=1e-10)


def test_rk4_is_fourth_order():
    m = Model(STEEL_BALL)
    s0 = launch_state(150, 45, STEEL_BALL.mass)
    ref = solve_ivp(m.rhs, (0, 5), s0, method="DOP853", rtol=1e-13, atol=1e-13).y[:, -1]
    e1 = np.linalg.norm(rk4_fixed(m.rhs, s0, 5.0, 0.05)[:2] - ref[:2])
    e2 = np.linalg.norm(rk4_fixed(m.rhs, s0, 5.0, 0.025)[:2] - ref[:2])
    assert math.log2(e1 / e2) == pytest.approx(4.0, abs=0.1)


@pytest.mark.parametrize("h,T,p", [(0, 288.15, 101325.0), (11000, 216.65, 22632.06),
                                   (20000, 216.65, 5474.89), (32000, 228.65, 868.019)])
def test_isa_reference_values(h, T, p):
    T_, p_, _, _ = atm.isa_state(h)
    assert T_ == pytest.approx(T, abs=0.01)
    assert p_ == pytest.approx(p, rel=1e-4)


def test_g7_reproduces_table_points():
    for M, cd in zip(drag.G7_MACH, drag.G7_CD):
        assert drag.g7(M) == pytest.approx(cd)


def test_coriolis_deflects_right_in_northern_hemisphere():
    from ballistics import coriolis_omega
    for az in (0, 90, 180, 270):
        m = Model(SHELL, atmosphere=atm.isa, omega=coriolis_omega(60.7, az))
        assert simulate(m, launch_state(800, 45, SHELL.mass)).drift > 0
