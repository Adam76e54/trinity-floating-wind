"""
Waterplane second moment of area I_wp vs raft dimensions (l, r) and draft.

    python plot_waterplane.py                       # defaults
    python plot_waterplane.py --l 1.5 --r 0.12 --lmax 3 --rmax 0.3
Figures are written to ./out/
"""
import argparse, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import raft_model as rm
import plot_style as ps

ps.apply()
p = argparse.ArgumentParser()
p.add_argument("--l", type=float, default=rm.Raft.l, help="design side length [m]")
p.add_argument("--r", type=float, default=rm.Raft.r, help="design tube radius [m]")
p.add_argument("--lmin", type=float, default=0.5); p.add_argument("--lmax", type=float, default=3.0)
p.add_argument("--rmin", type=float, default=0.03); p.add_argument("--rmax", type=float, default=0.30)
p.add_argument("--out", default="out")
a = p.parse_args()
a.lmax = max(a.lmax, 1.25 * a.l); a.rmax = max(a.rmax, 1.25 * a.r)   # keep design point on the maps
os.makedirs(a.out, exist_ok=True)

L = np.linspace(a.lmin, a.lmax, 300)
R = np.linspace(a.rmin, a.rmax, 300)
LL, RR = np.meshgrid(L, R)
valid = LL > 2 * RR                     # inner hole must stay open

# ---------------------------------------------------------------- 1. contour map
I = np.where(valid, rm.waterplane_I(LL, RR), np.nan)
fig, ax = plt.subplots(figsize=(7.5, 5.5))
lv = np.logspace(np.log10(np.nanmin(I)), np.log10(np.nanmax(I)), 40)
cf = ax.contourf(LL, RR * 1000, I, levels=lv, cmap=ps.BLUES, norm=LogNorm())
cs = ax.contour(LL, RR * 1000, I, levels=[0.01, 0.03, 0.1, 0.3, 1, 3, 10],
                colors="white", linewidths=0.8)
ax.clabel(cs, fmt=lambda v: f"{v:g} m⁴", fontsize=8)
ax.plot(a.l, a.r * 1000, "o", ms=8, mfc=ps.SERIES[1], mec="white", mew=2)
ax.annotate(f"design  I = {rm.waterplane_I(a.l, a.r):.3g} m⁴", (a.l, a.r * 1000),
            xytext=(8, 8), textcoords="offset points", fontsize=9)
fig.colorbar(cf, ax=ax, label="I_wp  [m⁴]  (log scale)", ticks=[0.001, 0.01, 0.1, 1, 10])
ax.set(xlabel="Side length l (centreline) [m]", ylabel="Tube radius r [mm]",
       title="Waterplane second moment of area (draft = r)")
ax.grid(False)
fig.savefig(f"{a.out}/wp_I_contour.png")

# ---------------------------------------------------------------- 2. sensitivities
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
for r in [0.05, 0.10, 0.15, 0.20]:
    m = L > 2 * r
    a1.plot(L[m], rm.waterplane_I(L[m], r), label=f"r = {r*1000:.0f} mm")
a1.set(xlabel="Side length l [m]", ylabel="I_wp [m⁴]", title="I_wp vs side length  (∝ l³)")
a1.legend()
for l in [0.75, 1.2, 2.0, 3.0]:
    m = R < l / 2
    a2.plot(R[m] * 1000, rm.waterplane_I(l, R[m]), label=f"l = {l:g} m")
a2.set(xlabel="Tube radius r [mm]", ylabel="I_wp [m⁴]", title="I_wp vs tube radius  (≈ ∝ r)")
a2.legend()
fig.tight_layout()
fig.savefig(f"{a.out}/wp_I_sensitivity.png")

# ---------------------------------------------------------------- 3. vs draft
d = np.linspace(0, 2 * a.r, 300)
Id = rm.waterplane_I(a.l, a.r, d)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(d / (2 * a.r) * 100, Id, color=ps.SERIES[0])
ax.axvline(50, color="#bbbbbb", lw=1, ls="--")
ax.text(51, Id.max() * 0.05, "tube axis at waterline\n(max I_wp)", fontsize=8, color=ps.INK2)
ax.set(xlabel="Immersion d / 2r  [%]", ylabel="I_wp [m⁴]",
       title=f"I_wp vs immersion  (l = {a.l:g} m, r = {a.r*1000:.0f} mm)")
fig.savefig(f"{a.out}/wp_I_vs_draft.png")

# ---------------------------------------------------------------- table
print(f"\nI_wp at draft = r  [m^4]")
ls_ = [0.75, 1.0, 1.5, 2.0, 3.0]; rs_ = [0.05, 0.10, 0.15, 0.20]
print("r [mm] \\ l [m] " + "".join(f"{l:>10g}" for l in ls_))
for r in rs_:
    print(f"{r*1000:>14.0f} " + "".join(f"{rm.waterplane_I(l, r):10.4f}" for l in ls_))
# elasticities: % change in I per % change in dimension at design point
b = a.r
el_l = (3 * (4/3) * a.l**3 * b + (16/3) * a.l * b**3) / rm.waterplane_I(a.l, a.r)
el_r = 1 + 2 * ((16/3) * a.l * b**3) / rm.waterplane_I(a.l, a.r)
print(f"\nAt design point: 1% more l -> {el_l:.2f}% more I;  1% more r -> {el_r:.2f}% more I")
print(f"Figures saved to {a.out}/")
