"""
Run every analysis script with one shared set of design parameters.

    python run_all.py

Edit the DESIGN block below, then rerun. All figures go to OUT.
"""
import subprocess, sys, os

OUT = "out"

DESIGN = dict(
    l=1.2,                    # centreline side length [m]
    r=0.1,                    # tube radius [m]
    t=0.0005,                  # wall thickness [m]
    material="PVC_polyester", # any key in raft_model.MATERIALS
    H=1.5,                    # tower height above deck [m]
    D=1.194,                  # rotor diameter [m] (47 in)
    thrust=100,               # ultimate rotor thrust [N]
    m_deck=6.0,               # hub plate + spokes [kg]
    m_tower=4.0,              # tower [kg]
    m_rna=5.0,                # rotor + nacelle [kg]   (deck + tower + rna = 15 kg payload)
    ballast=40.0,              # [kg]
    z_ballast=-1,            # [m] negative = hung below keel
    Ca=1.0,                   # added-mass coefficient for natural periods
)
FRESH_WATER = False           # False = seawater (ocean)

payload = DESIGN["m_deck"] + DESIGN["m_tower"] + DESIGN["m_rna"]
water = ["--fresh"] if FRESH_WATER else []


def args(*keys, **extra):
    out = []
    for k in keys:
        out += [f"--{k}", str(DESIGN[k])]
    for k, v in extra.items():
        out += [f"--{k}", str(v)]
    return out


runs = [
    ("raft_model.py", []),
    ("plot_waterplane.py", args("l", "r")),
    ("plot_buoyancy.py", args("l", "r", "t", "material", payload=payload) + water),
    ("plot_stability.py", args("l", "r", "t", "material", "H", "D", "thrust",
                               "m_deck", "m_tower", "m_rna", "ballast", "z_ballast") + water),
    ("plot_periods.py", args("l", "r", "t", "material", "H", "D", "thrust",
                             "m_deck", "m_tower", "m_rna", "ballast", "z_ballast", "Ca") + water),
]

here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(here, OUT), exist_ok=True)
for script, a in runs:
    cmd = [sys.executable, script] + a + ([] if script == "raft_model.py" else ["--out", OUT])
    print("\n" + "=" * 70 + f"\n{' '.join(cmd[1:])}\n" + "=" * 70, flush=True)
    res = subprocess.run(cmd, cwd=here)
    if res.returncode != 0:
        sys.exit(f"\n{script} failed - stopping.")
print(f"\nAll done. Figures in {os.path.join(here, OUT)}")
