"""Atmosphere models.

Each model is a function h -> (rho, a): air density [kg/m^3] and speed of sound
[m/s] at geometric height h [m].

isa()      International Standard Atmosphere (ICAO / US 1976) up to 84.852 km,
           isothermal above that.
constant() Sea-level ISA values at every height. Used in Stages 2-3 to isolate
           the effect of drag from the effect of thin air.
"""
import math

G0 = 9.80665          # standard gravity [m/s^2]
R_AIR = 287.05287     # specific gas constant of dry air [J/(kg K)]
GAMMA = 1.4           # ratio of specific heats for air
T0 = 288.15           # sea-level temperature [K]
P0 = 101325.0         # sea-level pressure [Pa]
RHO0 = P0 / (R_AIR * T0)            # 1.225 kg/m^3
A0 = math.sqrt(GAMMA * R_AIR * T0)  # 340.29 m/s

# Layer base heights [m] and temperature lapse rates [K/m]
_H = [0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0, 84852.0]
_L = [-0.0065, 0.0, 0.001, 0.0028, 0.0, -0.0028, -0.002]


def _pressure(Tb, pb, L, dh):
    """Hydrostatic balance + ideal gas within one layer."""
    if L == 0.0:
        return pb * math.exp(-G0 * dh / (R_AIR * Tb))
    return pb * ((Tb + L * dh) / Tb) ** (-G0 / (L * R_AIR))


# Temperature and pressure at the base of every layer
_TB = [T0]
_PB = [P0]
for _i in range(len(_L)):
    _dh = _H[_i + 1] - _H[_i]
    _PB.append(_pressure(_TB[_i], _PB[_i], _L[_i], _dh))
    _TB.append(_TB[_i] + _L[_i] * _dh)


def isa_state(h):
    """Return (T, p, rho, a) of the ISA at height h [m]."""
    if h >= _H[-1]:                       # above 84.852 km: isothermal
        T = _TB[-1]
        p = _pressure(T, _PB[-1], 0.0, h - _H[-1])
    else:
        i = 0
        while i < len(_L) - 1 and h >= _H[i + 1]:
            i += 1
        dh = h - _H[i]                    # negative h falls in layer 0: fine
        T = _TB[i] + _L[i] * dh
        p = _pressure(_TB[i], _PB[i], _L[i], dh)
    rho = p / (R_AIR * T)
    return T, p, rho, math.sqrt(GAMMA * R_AIR * T)


def isa(h):
    _, _, rho, a = isa_state(h)
    return rho, a


def constant(h):
    return RHO0, A0
