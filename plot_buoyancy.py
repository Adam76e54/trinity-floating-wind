"""
Buoyancy vs raft dimensions and material mass.

    python plot_buoyancy.py
    python plot_buoyancy.py --l 1.5 --r 0.12 --t 0.004 --payload 25 --material PVC
    python plot_buoyancy.py --fresh          # freshwater (tank testing)
Figures are written to ./out/
"""
import argparse, os
import numpy as np
import matplotlib.pyplot as plt
import raft_model as rm
import plot_style as ps

ps.apply()
p = argparse.ArgumentParser()
p.add_argument("--l", type=float, default=rm.Raft.l)
p.add_argument("--r", type=float, default=rm.Raft.r)
p.add_argument("--t", type=float, default=rm.Raft.t, help="wall thickness [m]")
p.add_argument("--payload", type=float, default=rm.Raft.payload, help="tower+turbine+spokes [kg]")
p.add_argument("--material", default="HDPE", choices=list(rm.MATERIALS))
p.add_argument("--fresh", action="store_true")
p.add_argument("--out", default="out")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

base = rm.Raft(l=a.l, r=a.r, t=a.t, payload=a.payload, rho_mat=rm.MATERIALS[a.material],
               rho_w=rm.RHO_FRESH if a.fresh else rm.RHO_SEAWATER)
water = "fresh water" if a.fresh else "seawater"

# ---------------------------------------------------------------- 1. buoyancy vs draft
d = np.linspace(0, 2 * base.r, 300)
B = base.rho_w * rm.displaced_volume(base.l, base.r, d)
h = rm.hydrostatics(base)
fig, ax = plt.subplots(figsize=(7, 4.3))
ax.plot(d * 1000, B, color=ps.SERIES[0], label="buoyancy")
ax.axhline(h["total_mass"], color=ps.SERIES[1], lw=2, ls="--", label="total mass")
if not np.isnan(h["draft"]):
    ax.plot(h["draft"] * 1000, h["total_mass"], "o", ms=8, mfc=ps.SERIES[1], mec="white", mew=2)
    ax.annotate(f"floats at d = {h['draft']*1000:.0f} mm\nfreeboard {h['freeboard']*1000:.0f} mm",
                (h["draft"] * 1000, h["total_mass"]), xytext=(10, -30), textcoords="offset points", fontsize=9)
ax.set(xlabel="Draft d [mm]", ylabel="Buoyancy [kg]",
       title=f"Buoyancy curve  (l = {base.l:g} m, r = {base.r*1000:.0f} mm, {water})")
ax.legend(loc="upper left")
fig.savefig(f"{a.out}/buoy_vs_draft.png")

# ---------------------------------------------------------------- 2. max buoyancy map
L = np.linspace(0.5, max(3.0, 1.25 * base.l), 250); R = np.linspace(0.03, max(0.30, 1.25 * base.r), 250)
LL, RR = np.meshgrid(L, R)
valid = LL > 2 * RR
Bmax = np.where(valid, base.rho_w * rm.max_volume(LL, RR), np.nan)
fig, ax = plt.subplots(figsize=(7.5, 5.5))
cf = ax.contourf(LL, RR * 1000, Bmax, levels=30, cmap=ps.BLUES)
cs = ax.contour(LL, RR * 1000, Bmax, levels=[10, 25, 50, 100, 250, 500, 1000, 2000],
                colors="white", linewidths=0.8)
ax.clabel(cs, fmt=lambda v: f"{v:g} kg", fontsize=8)
ax.plot(base.l, base.r * 1000, "o", ms=8, mfc=ps.SERIES[1], mec="white", mew=2)
fig.colorbar(cf, ax=ax, label="Max buoyancy (fully submerged) [kg]")
ax.set(xlabel="Side length l [m]", ylabel="Tube radius r [mm]",
       title="Maximum buoyancy  ∝ l·r²")
ax.grid(False)
fig.savefig(f"{a.out}/buoy_max_contour.png")

# ---------------------------------------------------------------- 3. draft vs material density
rho = np.linspace(500, 8000, 300)
fig, ax = plt.subplots(figsize=(8, 4.6))
for t in [0.002, 0.004, 0.006, 0.010]:
    frac = [rm.equilibrium_draft(base.with_(rho_mat=x, t=t)) / (2 * base.r) * 100 for x in rho]
    ax.plot(rho, frac, label=f"t = {t*1000:.0f} mm")
dens = sorted(rm.MATERIALS.values())
for name, x in rm.MATERIALS.items():
    ax.axvline(x, color="#dddddd", lw=1, zorder=0)
    crowded = any(0 < y - x < 300 for y in dens)            # neighbour just to the right -> label on left
    ax.text(x - 40 if crowded else x + 40, 97, name.replace("_", "-"), rotation=90, va="top",
            ha="right" if crowded else "left", fontsize=8, color=ps.INK2)
ax.set(xlabel="Tube material density [kg/m³]", ylabel="Immersion d / 2r [%]", ylim=(0, 100),
       title=f"Equilibrium immersion vs material  (payload {base.payload:g} kg)")
ax.text(0.99, 0.02, "curve ends = raft sinks", transform=ax.transAxes, ha="right", fontsize=8, color=ps.INK2)
ax.legend(loc="lower right", bbox_to_anchor=(1, 0.08))
fig.tight_layout()
fig.savefig(f"{a.out}/buoy_draft_vs_material.png")

# ---------------------------------------------------------------- 4. reserve buoyancy map per material
mats = list(rm.MATERIALS)                                    # every material in raft_model.MATERIALS
ncol = 3
nrow = int(np.ceil(len(mats) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(14, 4.2 * nrow), sharex=True, sharey=True, squeeze=False)
for ax in axs.flat[len(mats):]:
    ax.set_visible(False)
levels = np.linspace(-100, 100, 21)
from matplotlib.colors import LinearSegmentedColormap
div = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f18a59", "#efefef", "#6aabf1", "#1757ac"])
for ax, mname in zip(axs.flat, mats):
    rb = np.full_like(LL, np.nan)
    for i in range(LL.shape[0]):
        for j in range(LL.shape[1]):
            if valid[i, j]:
                rb[i, j] = rm.reserve_buoyancy(base.with_(l=LL[i, j], r=RR[i, j],
                                                          rho_mat=rm.MATERIALS[mname])) * 100
    cf = ax.contourf(LL, RR * 1000, np.clip(rb, -100, 100), levels=levels, cmap=div)
    c = ax.contour(LL, RR * 1000, rb, levels=[0, 50, 75], colors=[ps.INK, ps.INK, ps.INK],
                   linestyles=["-", "--", ":"], linewidths=[1, 1, 1.4])
    ax.clabel(c, fmt={0: "sinks", 50: "50 %", 75: "75 %"}, fontsize=8)
    ax.plot(base.l, base.r * 1000, "o", ms=7, mfc=ps.SERIES[1], mec="white", mew=2)
    ax.set_title(f"{mname.replace('_', '-')}  (ρ = {rm.MATERIALS[mname]:g})", fontsize=11)
    ax.grid(False)
for ax in axs[-1]: ax.set_xlabel("Side length l [m]")
for ax in axs[:, 0]: ax.set_ylabel("Tube radius r [mm]")
fig.colorbar(cf, ax=axs, label="Reserve buoyancy [%]  (1 − weight / max buoyancy)", shrink=0.8)
fig.suptitle(f"Reserve buoyancy by material  (t = {base.t*1000:g} mm, payload {base.payload:g} kg, {water})",
             fontweight="bold")
fig.savefig(f"{a.out}/buoy_reserve_by_material.png")

# ---------------------------------------------------------------- summary
print(f"\nDesign point: {base}")
for k, v in h.items():
    unit = {"shell_mass": "kg", "total_mass": "kg", "max_buoyancy_kg": "kg", "reserve": "-",
            "draft": "m", "freeboard": "m", "A_wp": "m^2", "I_wp": "m^4", "BM": "m", "KB": "m"}[k]
    print(f"  {k:16s} {v:10.4f} {unit}")
print("\nGM = KB + BM - KG  (supply KG from your CAD mass properties)")
print(f"Figures saved to {a.out}/")
