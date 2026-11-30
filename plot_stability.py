"""
Intact stability of the square-ring raft + turbine.

Computes
  * KG from a simple mass breakdown (tubes, hub/spokes deck, tower, rotor-nacelle, optional ballast)
  * GM = KB + BM - KG  (small-angle)
  * Static heel under rated rotor thrust
  * Full large-angle righting-arm (GZ) curve by direct volume integration, about a side axis
    AND a diagonal axis - the linear GM picture breaks down as soon as a tube lifts out
  * Undamped natural periods in heave and roll/pitch (no added mass, no mooring)
  * Maps of GM and static heel over (l, r)

    python plot_stability.py
    python plot_stability.py --l 1.5 --r 0.12 --H 1.6 --m_rna 6 --ballast 5 --z_ballast -0.4
Heights are measured up from the bottom of the tubes (keel, K).
"""
import argparse, os
import numpy as np
import matplotlib.pyplot as plt
import raft_model as rm
import plot_style as ps

ps.apply()
p = argparse.ArgumentParser()
p.add_argument("--l", type=float, default=1.2, help="centreline side length [m]")
p.add_argument("--r", type=float, default=0.10, help="tube radius [m]")
p.add_argument("--t", type=float, default=0.005, help="tube wall thickness [m]")
p.add_argument("--material", default="HDPE", choices=list(rm.MATERIALS))
p.add_argument("--m_deck", type=float, default=6.0, help="hub plate + spokes [kg]")
p.add_argument("--z_deck", type=float, default=None, help="deck CoG height [m] (default 2r)")
p.add_argument("--m_tower", type=float, default=4.0, help="tower mass [kg]")
p.add_argument("--H", type=float, default=1.4, help="tower height above deck = hub height above deck [m]")
p.add_argument("--m_rna", type=float, default=5.0, help="rotor + nacelle mass [kg]")
p.add_argument("--D", type=float, default=1.0, help="rotor diameter [m]")
p.add_argument("--U", type=float, default=10.0, help="rated wind speed [m/s]")
p.add_argument("--Ct", type=float, default=0.8, help="thrust coefficient at rated")
p.add_argument("--thrust", type=float, default=None, help="rotor thrust [N]; overrides D/U/Ct calculation")
p.add_argument("--ballast", type=float, default=0.0, help="ballast mass [kg]")
p.add_argument("--z_ballast", type=float, default=0.0, help="ballast height [m] (negative = hung below keel)")
p.add_argument("--fresh", action="store_true")
p.add_argument("--out", default="out")
a, _ = p.parse_known_args()   # known-args so other scripts can import this one
os.makedirs(a.out, exist_ok=True)
RHO_AIR = 1.225
rho_w = rm.RHO_FRESH if a.fresh else rm.RHO_SEAWATER


# ------------------------------------------------------------------ mass model
def components(l, r):
    """List of (name, mass, z) - all on the centreline except the tubes (ring)."""
    z_deck = 2 * r if a.z_deck is None else a.z_deck
    shell = rm.shell_mass(rm.Raft(l=l, r=r, t=a.t, rho_mat=rm.MATERIALS[a.material]))
    c = [("tubes", shell, r), ("deck/spokes", a.m_deck, z_deck),
         ("tower", a.m_tower, z_deck + a.H / 2), ("rotor+nacelle", a.m_rna, z_deck + a.H)]
    if a.ballast > 0:
        c.append(("ballast", a.ballast, a.z_ballast))
    return c, z_deck


def mass_props(l, r):
    c, z_deck = components(l, r)
    m = sum(x[1] for x in c)
    KG = sum(x[1] * x[2] for x in c) / m
    # roll/pitch inertia about G (axis parallel to a side)
    shell = c[0][1]
    I = shell / 2 * (l / 2) ** 2 + 2 * (shell / 4) * l**2 / 12      # ring, horizontal part
    I += sum(mi * (zi - KG) ** 2 for _, mi, zi in c)                  # vertical offsets
    I += a.m_tower * a.H**2 / 12                                      # tower as a rod
    return m, KG, I, z_deck


def thrust():
    if a.thrust is not None:
        return a.thrust
    return 0.5 * RHO_AIR * np.pi * (a.D / 2) ** 2 * a.Ct * a.U**2


def small_angle(l, r):
    m, KG, Ixx, z_deck = mass_props(l, r)
    if m >= rho_w * rm.max_volume(l, r):
        return None
    from scipy.optimize import brentq
    d = brentq(lambda d: rho_w * rm.displaced_volume(l, r, d) - m, 0, 2 * r)
    V = rm.displaced_volume(l, r, d)
    KB = rm.centroid_height_KB(r, d)
    BM = rm.waterplane_I(l, r, d) / V
    GM = KB + BM - KG
    lever = z_deck + a.H - d / 2                   # thrust arm about ~centre of lateral resistance
    M = thrust() * lever
    C44 = rho_w * rm.G * V * GM
    heel = np.degrees(M / C44) if GM > 0 else np.nan
    Awp = rm.waterplane_area(l, r, d)
    return dict(m=m, KG=KG, Ixx=Ixx, d=d, V=V, KB=KB, BM=BM, GM=GM, C44=C44, heel=heel,
                M=M, lever=lever, Awp=Awp, z_deck=z_deck)


# ------------------------------------------------------------------ large-angle GZ (exact slice integration)
def _tube_slices(l, r, n=400):
    """Centreline points (3, 4n), in-plane horizontal unit vectors e1, slice length ds."""
    s = (np.arange(n) + 0.5) / n * l - l / 2
    C, E = [], []
    for k in range(4):
        c, sn = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)
        x0, y0 = s, np.full(n, l / 2)
        C.append(np.stack([c * x0 - sn * y0, sn * x0 + c * y0, np.full(n, r)]))
        E.append(np.tile([[-sn], [c], [0.0]], n))          # outward normal of this side
    return np.concatenate(C, 1), np.concatenate(E, 1), l / n


def _immersion(C, E, r, ds, n_up, h):
    """Submerged volume and its centroid for water level h along n_up (body frame)."""
    n1 = n_up @ E                                           # component in e1 direction
    n2 = n_up[2]                                            # component in e2 = z
    nd = np.sqrt(n1**2 + n2**2)
    q = (h - n_up @ C) / nd                                 # chord position along unit n_d
    d = np.clip(q + r, 0, 2 * r)
    A = rm.segment_area(r, d)
    hh = r - d
    with np.errstate(invalid="ignore", divide="ignore"):
        yb = np.where(A > 0, (2 / 3) * np.maximum(r**2 - hh**2, 0) ** 1.5 / A, 0)
    # centroid offset = -yb along unit n_d (in disc plane)
    off = -(yb / nd)
    cen = C + off * (n1 * E + n2 * np.array([[0], [0], [1.0]]))
    V = (A * ds).sum()
    return V, (cen * A * ds).sum(1) / max(V, 1e-12)


def gz_curve(l, r, m, KG, axis_deg, angles):
    from scipy.optimize import brentq
    C, E, ds = _tube_slices(l, r)
    phi = np.radians(axis_deg)
    perp = np.array([-np.sin(phi), np.cos(phi), 0.0])
    zhat = np.array([0, 0, 1.0])
    Vt = m / rho_w
    out = []
    for th in np.radians(angles):
        n_up = perp * np.sin(th) + zhat * np.cos(th)
        eY = perp * np.cos(th) - zhat * np.sin(th)
        hs = n_up @ C
        lo, hi = hs.min() - r - 1e-6, hs.max() + r + 1e-6
        if _immersion(C, E, r, ds, n_up, hi)[0] < Vt:
            out.append(np.nan); continue
        h = brentq(lambda h: _immersion(C, E, r, ds, n_up, h)[0] - Vt, lo, hi, xtol=1e-10)
        B = _immersion(C, E, r, ds, n_up, h)[1]
        out.append(-KG * np.sin(th) - B @ eY)          # GZ = Y_G - Y_B
    return np.array(out)


if __name__ == "__main__":
    # ------------------------------------------------------------------ design point
    s = small_angle(a.l, a.r)
    if s is None:
        raise SystemExit("Raft sinks at this design point - increase l or r.")
    T = thrust()
    ang = np.linspace(0, 60, 121)
    gz_side = gz_curve(a.l, a.r, s["m"], s["KG"], 0, ang)
    gz_diag = gz_curve(a.l, a.r, s["m"], s["KG"], 45, ang)
    heel_arm = T * s["lever"] * np.cos(np.radians(ang)) ** 2 / (s["m"] * rm.G)
    fb = 2 * a.r - s["d"]
    emerge_side = np.degrees(np.arctan(min(s["d"], fb) / (a.l / 2)))
    emerge_diag = np.degrees(np.arctan(min(s["d"], fb) / (a.l / np.sqrt(2) + a.r)))
    T_heave = 2 * np.pi * np.sqrt(s["m"] / (rho_w * rm.G * s["Awp"]))
    T_roll = 2 * np.pi * np.sqrt(s["Ixx"] / s["C44"]) if s["GM"] > 0 else np.nan

    # ------------------------------------------------------------------ fig 1: GZ curve
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(ang, gz_side * 1000, color=ps.SERIES[0], label="GZ – heel about side axis")
    ax.plot(ang, gz_diag * 1000, color=ps.SERIES[2], label="GZ – heel about diagonal")
    ax.plot(ang, np.degrees(0) + s["GM"] * np.radians(ang) * 1000, color="#bbbbbb", lw=1, ls=":",
            label="small-angle GM·θ")
    ax.plot(ang, heel_arm * 1000, color=ps.SERIES[1], ls="--", label=f"rotor thrust heeling arm ({T:.0f} N)")
    ax.axhline(0, color="#999999", lw=0.8)
    ymax = np.nanmax(gz_side) * 1000
    ax.set(xlabel="Heel / pitch angle [deg]", ylabel="Lever arm [mm]", xlim=(0, 60),
           ylim=(min(-ymax * 0.15, np.nanmin(gz_side) * 1000 * 1.1), ymax * 1.45),
           title=f"Righting arm curve  (GM = {s['GM']:.2f} m, KG = {s['KG']:.2f} m)")
    for e, lab in [(emerge_side, "tube lifts out (side)"), (emerge_diag, "corner lifts out (diag)")]:
        ax.axvline(e, color="#dddddd", lw=1, zorder=0)
        ax.text(e + 0.4, ymax * 1.4, lab, rotation=90, va="top", fontsize=8, color=ps.INK2)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.savefig(f"{a.out}/stab_GZ_curve.png")

    # ------------------------------------------------------------------ fig 2: GM & heel maps over (l, r)
    L = np.linspace(0.6, max(3.0, 1.25 * a.l), 90); R = np.linspace(0.04, max(0.30, 1.25 * a.r), 90)
    GMm = np.full((R.size, L.size), np.nan); HE = GMm.copy()
    for i, r in enumerate(R):
        for j, l in enumerate(L):
            if l > 2 * r:
                q = small_angle(l, r)
                if q:
                    GMm[i, j], HE[i, j] = q["GM"], q["heel"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    cf = a1.contourf(L, R * 1000, GMm, levels=30, cmap=ps.BLUES)
    c = a1.contour(L, R * 1000, GMm, levels=[0, 0.5, 1, 2, 5, 10], colors="white", linewidths=0.8)
    a1.clabel(c, fmt=lambda v: f"{v:g} m", fontsize=8)
    fig.colorbar(cf, ax=a1, label="GM [m]")
    a1.set(title="Metacentric height GM", xlabel="Side length l [m]", ylabel="Tube radius r [mm]")
    HEc = np.clip(HE, 0, 20)
    cf2 = a2.contourf(L, R * 1000, HEc, levels=np.linspace(0, 20, 21), cmap=ps.BLUES)
    c2 = a2.contour(L, R * 1000, HE, levels=[2, 5, 10], colors=[ps.INK], linewidths=[0.8, 1.2, 1.2],
                    linestyles=[":", "--", "-"])
    a2.clabel(c2, fmt=lambda v: f"{v:g}°", fontsize=8)
    fig.colorbar(cf2, ax=a2, label="Static heel at rated thrust [deg] (capped 20)")
    a2.set(title=f"Static heel under rated thrust ({T:.0f} N)", xlabel="Side length l [m]")
    for axx in (a1, a2):
        axx.plot(a.l, a.r * 1000, "o", ms=8, mfc=ps.SERIES[1], mec="white", mew=2); axx.grid(False)
    fig.tight_layout()
    fig.savefig(f"{a.out}/stab_GM_heel_maps.png")

    # ------------------------------------------------------------------ summary
    c, _ = components(a.l, a.r)
    print("\nMass breakdown (z above keel):")
    for n, mi, zi in c:
        print(f"  {n:15s} {mi:7.2f} kg   z = {zi:6.3f} m")
    print(f"  {'TOTAL':15s} {s['m']:7.2f} kg   KG = {s['KG']:.3f} m\n")
    rows = [("draft d", s["d"], "m"), ("freeboard", fb, "m"), ("KB", s["KB"], "m"), ("BM", s["BM"], "m"),
            ("KG", s["KG"], "m"), ("GM", s["GM"], "m"), ("roll stiffness C44", s["C44"], "N·m/rad"),
            ("rated thrust", T, "N"), ("heeling moment", s["M"], "N·m"), ("static heel (linear)", s["heel"], "deg"),
            ("tube emergence (side)", emerge_side, "deg"), ("corner emergence (diag)", emerge_diag, "deg"),
            ("max GZ side / diag", np.nanmax(gz_side) * 1000, f"/ {np.nanmax(gz_diag)*1000:.0f} mm"),
            ("heave period*", T_heave, "s"), ("roll/pitch period*", T_roll, "s")]
    for n, v, u in rows:
        print(f"  {n:24s} {v:10.3f} {u}")
    print("  * undamped, no added mass or mooring - real periods will be longer")
    # numerical check: GZ slope at origin should equal GM
    slope = (gz_side[2] - gz_side[0]) / np.radians(ang[2] - ang[0])
    print(f"\nCheck: dGZ/dθ at 0 = {slope:.3f} m  vs  GM = {s['GM']:.3f} m  (GZ model drops the mitred corner pieces, ~2% lower BM)")
    print(f"Figures saved to {a.out}/")
