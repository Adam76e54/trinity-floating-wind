"""
Natural periods in heave and roll/pitch vs raft size, compared with wave periods.

    T_heave = 2*pi*sqrt( (m + a33) / (rho g A_wp) )
    T_pitch = 2*pi*sqrt( (I_G + a55) / (rho g V GM) )      (roll = pitch for a square ring)

Added mass is a rough estimate: a33 = Ca * rho * V (Ca ~ 0.5-1.5 for part-submerged
horizontal tubes, frequency dependent), and a55 = a33 spread over the ring = Ca*rho*V*l^2/6.
Use --Ca to see the sensitivity. No mooring, no damping.

Takes all the same options as plot_stability.py, plus:
    python plot_periods.py --H 1.5 --Ca 1.0
    python plot_periods.py --H 1.5 --scale 30     # also print full-scale periods for a 1:30 model
"""
import argparse, os
import numpy as np
import matplotlib.pyplot as plt
import plot_stability as st          # reuses the mass model and the command-line options
import raft_model as rm
import plot_style as ps

q = argparse.ArgumentParser()
q.add_argument("--Ca", type=float, default=1.0, help="added-mass coefficient (x displaced mass)")
q.add_argument("--scale", type=float, default=None, help="Froude scale factor of the model, e.g. 30")
b, _ = q.parse_known_args()
a = st.a
ps.apply()


def periods(l, r, Ca=b.Ca):
    s = st.small_angle(l, r)
    if s is None or s["GM"] <= 0:
        return np.nan, np.nan
    rho = st.rho_w
    a33 = Ca * rho * s["V"]
    a55 = a33 * l**2 / 6
    Th = 2 * np.pi * np.sqrt((s["m"] + a33) / (rho * rm.G * s["Awp"]))
    Tp = 2 * np.pi * np.sqrt((s["Ixx"] + a55) / s["C44"])
    return Th, Tp


LMAX = max(3.0, 1.25 * a.l)
L = np.linspace(0.6, LMAX, 60)
radii = sorted(set([0.05, 0.10, 0.20] + [round(a.r, 4)]))     # always include the design radius
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
bands = [(0.5, 3.0, "typical test-tank waves", "#fdecc8"), (4.0, 20.0, "ocean waves (wind sea + swell)", "#dbe9fb")]
for ax, k, title in zip(axs, [0, 1], ["Heave natural period", "Roll / pitch natural period"]):
    for lo, hi, lab, col in bands:
        ax.axhspan(lo, hi, color=col, zorder=0)
        ax.text(LMAX, hi * 0.92, lab, ha="right", va="top", fontsize=8, color=ps.INK2)
    for i, r in enumerate(radii):
        T = np.array([periods(l, r)[k] if l > 2 * r else np.nan for l in L])
        lo_ = np.array([periods(l, r, 0.5)[k] if l > 2 * r else np.nan for l in L])
        hi_ = np.array([periods(l, r, 1.5)[k] if l > 2 * r else np.nan for l in L])
        ax.fill_between(L, lo_, hi_, color=ps.SERIES[i], alpha=0.15, lw=0)
        ax.plot(L, T, color=ps.SERIES[i], label=f"r = {r*1000:.0f} mm")
    Td = periods(a.l, a.r)[k]
    ax.plot(a.l, Td, "o", ms=8, mfc=ps.SERIES[1], mec="white", mew=2, zorder=5)
    ax.annotate(f"design {Td:.2f} s", (a.l, Td), xytext=(8, -14), textcoords="offset points", fontsize=9)
    ax.set(yscale="log", xlabel="Side length l [m]", title=title, xlim=(0.6, LMAX), ylim=(0.1, 30))
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20]); ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10", "20"])
axs[0].set_ylabel("Natural period [s]  (log scale)")
axs[1].legend(loc="lower left", fontsize=8.5, ncol=2)
fig.suptitle(f"Natural periods  (tower {a.H:g} m, Ca = {b.Ca:g}; shaded = Ca 0.5–1.5)", fontweight="bold")
fig.tight_layout()
fig.savefig(f"{a.out}/periods_vs_size.png")

# ------------------------------------------------------------------ summary
Th, Tp = periods(a.l, a.r)
Th0, Tp0 = periods(a.l, a.r, 0.0)
print(f"\nDesign point l = {a.l} m, r = {a.r*1000:.0f} mm, tower {a.H} m")
print(f"  heave period       {Th:6.2f} s   (no added mass: {Th0:.2f} s)")
print(f"  roll/pitch period  {Tp:6.2f} s   (no added mass: {Tp0:.2f} s)")
if b.scale:
    f = np.sqrt(b.scale)
    print(f"  full scale (1:{b.scale:g}, Froude x{f:.2f}):  heave {Th*f:.1f} s, pitch {Tp*f:.1f} s")
print(f"Figure saved to {a.out}/periods_vs_size.png")
