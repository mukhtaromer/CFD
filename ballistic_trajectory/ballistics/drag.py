"""Drag coefficient models: functions M -> C_D.

G7 is the standard drag function for a long boat-tailed projectile, the shape
of modern rifle bullets and long-range shells. The table below lists the
published G7 drag coefficients versus Mach number, as used in point-mass
ballistic calculators. A real projectile is described by a form factor
i = C_D,real / C_D,G7, set on the Projectile.
"""
from bisect import bisect_right

G7_MACH = [
    0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.725, 0.75, 0.775, 0.80, 0.825, 0.85, 0.875, 0.90,
    0.925, 0.95, 0.975, 1.00, 1.025, 1.05, 1.075, 1.10, 1.125, 1.15, 1.20,
    1.25, 1.30, 1.35, 1.40, 1.50, 1.55, 1.60, 1.65, 1.70, 1.75, 1.80, 1.85,
    1.90, 1.95, 2.00, 2.05, 2.10, 2.15, 2.20, 2.25, 2.30, 2.35, 2.40, 2.45,
    2.50, 2.55, 2.60, 2.65, 2.70, 2.75, 2.80, 2.85, 2.90, 2.95, 3.00, 3.10,
    3.20, 3.30, 3.40, 3.50, 3.60, 3.70, 3.80, 3.90, 4.00, 4.20, 4.40, 4.60,
    4.80, 5.00,
]
G7_CD = [
    0.1198, 0.1197, 0.1196, 0.1194, 0.1193, 0.1194, 0.1194, 0.1194, 0.1193,
    0.1193, 0.1194, 0.1193, 0.1194, 0.1197, 0.1202, 0.1207, 0.1215, 0.1226,
    0.1242, 0.1266, 0.1306, 0.1368, 0.1464, 0.1660, 0.2054, 0.2993, 0.3803,
    0.4015, 0.4043, 0.4034, 0.4014, 0.3987, 0.3955, 0.3884, 0.3810, 0.3732,
    0.3657, 0.3580, 0.3440, 0.3376, 0.3315, 0.3260, 0.3209, 0.3160, 0.3117,
    0.3078, 0.3042, 0.3010, 0.2980, 0.2951, 0.2922, 0.2892, 0.2864, 0.2835,
    0.2807, 0.2779, 0.2752, 0.2725, 0.2697, 0.2670, 0.2643, 0.2615, 0.2588,
    0.2561, 0.2533, 0.2506, 0.2479, 0.2451, 0.2424, 0.2368, 0.2313, 0.2258,
    0.2205, 0.2154, 0.2106, 0.2060, 0.2017, 0.1975, 0.1935, 0.1861, 0.1793,
    0.1730, 0.1672, 0.1618,
]
assert len(G7_MACH) == len(G7_CD)


def g7(M):
    """G7 drag coefficient, linear interpolation, held constant outside the table."""
    if M <= G7_MACH[0]:
        return G7_CD[0]
    if M >= G7_MACH[-1]:
        return G7_CD[-1]
    i = bisect_right(G7_MACH, M) - 1
    s = (M - G7_MACH[i]) / (G7_MACH[i + 1] - G7_MACH[i])
    return G7_CD[i] + s * (G7_CD[i + 1] - G7_CD[i])


def constant(cd):
    """A Mach-independent drag coefficient."""
    def f(M):
        return cd
    f.__name__ = f"constant_{cd}"
    return f
