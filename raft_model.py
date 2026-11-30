"""
Geometry / hydrostatics model for a square-ring floating raft.

Raft model
----------
* Four tubes of circular cross-section, radius r, arranged in a square.
* l = side length of the square measured along the tube CENTRELINES.
* Corners treated as mitred joints, so displaced volume = (section area) x (4 l)
  exactly, and the waterplane is a clean square annulus.
  (Your CAD has rounded corner caps - the difference is small while r << l.)
* Tubes are hollow shells of wall thickness t made of a material with density
  rho_mat. Tower, nacelle, rotor, hub and spokes are lumped into one
  "payload" mass.

Waterplane
----------
With the tubes immersed to a draft d (0 <= d <= 2r, measured from the tube
bottom), each tube cuts the waterline in a strip of half-width

        b(d) = sqrt(d (2r - d))          (b = r at d = r, the tube axis)

so the waterplane is a square annulus: outer side l + 2b, inner side l - 2b.

        A_wp = (l+2b)^2 - (l-2b)^2         = 8 l b
        I_wp = [(l+2b)^4 - (l-2b)^4] / 12   = (4/3) l^3 b + (16/3) l b^3

I_wp is about a centroidal axis parallel to a side. For a square annulus
Ixx = Iyy and Ixy = 0, so I is the SAME about every horizontal axis through
the centre (including the diagonal) - roll and pitch stiffness are identical.

Metacentric radius BM = I_wp / V_displaced.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import brentq

RHO_SEAWATER = 1025.0   # kg/m^3
RHO_FRESH = 1000.0      # kg/m^3
G = 9.81

# Typical tube materials (kg/m^3) - edit freely
MATERIALS = {
    "HDPE": 950.0,
    "PVC": 1400.0,
    "PVC_polyester": 1300.0,   # PVC-coated polyester fabric (inflatables), ~1.0-1.4 kg/m^2 at ~1 mm
    "GFRP": 1900.0,
    "Aluminium": 2700.0,
    "Steel": 7850.0,
}


@dataclass
class Raft:
    l: float = 1.2              # centreline side length [m]
    r: float = 0.10             # tube outer radius [m]
    t: float = 0.005            # wall thickness [m]
    rho_mat: float = 950.0      # tube material density [kg/m^3]
    payload: float = 15.0       # tower + turbine + hub + spokes [kg]
    rho_w: float = RHO_SEAWATER

    def with_(self, **kw):
        return replace(self, **kw)


# ---------------------------------------------------------------- geometry
def half_width(r, d):
    """Half-width of the waterline cut through a tube of radius r at draft d."""
    d = np.clip(d, 0.0, 2 * r)
    return np.sqrt(np.maximum(d * (2 * r - d), 0.0))


def segment_area(r, d):
    """Immersed area of a circle of radius r at draft d (circular segment)."""
    d = np.clip(d, 0.0, 2 * r)
    h = r - d
    return r**2 * np.arccos(np.clip(h / r, -1, 1)) - h * np.sqrt(np.maximum(r**2 - h**2, 0))


def waterplane_area(l, r, d=None):
    d = r if d is None else d
    return 8 * l * half_width(r, d)


def waterplane_I(l, r, d=None):
    """Second moment of waterplane area [m^4]. Default draft d = r (max)."""
    d = r if d is None else d
    b = half_width(r, d)
    return (4 / 3) * l**3 * b + (16 / 3) * l * b**3


def displaced_volume(l, r, d):
    return 4 * l * segment_area(r, d)


def max_volume(l, r):
    return 4 * l * np.pi * r**2


def centroid_height_KB(r, d):
    """Height of centre of buoyancy above tube bottom for draft d."""
    d = np.clip(d, 1e-12, 2 * r)
    h = r - d                         # chord distance below centre (negative => above)
    A = segment_area(r, d)
    # centroid of segment below the chord, measured from circle centre (downward +)
    yb = (2 / 3) * (r**2 - h**2) ** 1.5 / A
    return r - yb


# ---------------------------------------------------------------- masses
def shell_mass(raft: Raft):
    """Mass of the hollow tube ring (thin-walled: area x t x rho)."""
    r_in = max(raft.r - raft.t, 0.0)
    return raft.rho_mat * 4 * raft.l * np.pi * (raft.r**2 - r_in**2)


def total_mass(raft: Raft):
    return shell_mass(raft) + raft.payload


def max_buoyancy_mass(raft: Raft):
    """Mass the raft can carry fully submerged (kg)."""
    return raft.rho_w * max_volume(raft.l, raft.r)


# ---------------------------------------------------------------- equilibrium
def equilibrium_draft(raft: Raft):
    """Draft d at which buoyancy = weight. NaN if the raft would sink."""
    m = total_mass(raft)
    if m >= max_buoyancy_mass(raft):
        return np.nan
    f = lambda d: raft.rho_w * displaced_volume(raft.l, raft.r, d) - m
    return brentq(f, 0.0, 2 * raft.r)


def reserve_buoyancy(raft: Raft):
    """Fraction of total buoyancy NOT used to support the weight (0..1, <0 sinks)."""
    return 1 - total_mass(raft) / max_buoyancy_mass(raft)


def hydrostatics(raft: Raft):
    """Summary dict of the floating condition."""
    d = equilibrium_draft(raft)
    out = dict(
        shell_mass=shell_mass(raft),
        total_mass=total_mass(raft),
        max_buoyancy_kg=max_buoyancy_mass(raft),
        reserve=reserve_buoyancy(raft),
        draft=d,
    )
    if np.isnan(d):
        out.update(freeboard=np.nan, A_wp=np.nan, I_wp=np.nan, BM=np.nan, KB=np.nan)
        return out
    V = displaced_volume(raft.l, raft.r, d)
    I = waterplane_I(raft.l, raft.r, d)
    out.update(
        freeboard=2 * raft.r - d,
        A_wp=waterplane_area(raft.l, raft.r, d),
        I_wp=I,
        BM=I / V,
        KB=centroid_height_KB(raft.r, d),
    )
    return out


if __name__ == "__main__":
    rf = Raft()
    print(rf)
    for k, v in hydrostatics(rf).items():
        print(f"  {k:16s} {v:10.4f}")
    # sanity check of closed-form I against brute-force annulus formula
    l, r = rf.l, rf.r
    brute = ((l + 2 * r) ** 4 - (l - 2 * r) ** 4) / 12
    assert np.isclose(brute, waterplane_I(l, r)), "I_wp formula mismatch"
    print("I_wp closed form check: OK")
