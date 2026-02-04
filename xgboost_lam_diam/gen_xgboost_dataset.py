import numpy as np
import pmcx
import jdata as jd
import sys
from pathlib import Path

# Ensure project root is on sys.path so we can import the shared data package
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import calculate_optical_properties

# Define simulation parameters
x, y, z = 500, 500, 500
lam = [660, 730, 810, 850, 930, 970]  # nm
sat = np.linspace(0, 1, 10)  # StO2
c_hem = np.linspace(100, 200, 10)  # g/L
nphoton = 1e8


for s in sat:
    for c in c_hem:
        output = np.array([]).reshape(
            0, (x) // 10, (y) // 10
        )  # to store results for all wavelenghts
        for l in lam:
            print(f"StO2: {s}, c_hem: {c} g/L, wavelength: {l} nm")
            # Calculate optical properties for different skin layers
            corn = list(calculate_optical_properties(l, s, c, "corn"))
            epi = list(calculate_optical_properties(l, s, c, "epi"))
            pap = list(calculate_optical_properties(l, s, c, "pap"))
            ubn = list(calculate_optical_properties(l, s, c, "ubn"))
            # ret = list(calculate_optical_properties(l, s, c, "ret"))
            # dbn = list(calculate_optical_properties(l, s, c, "dbn"))
            # hypo = list(calculate_optical_properties(l, s, c, "hypo"))

            # Configure simulation settings
            cfg = {
                "nphoton": nphoton,
                "vol": np.zeros((x, y, z), dtype=np.uint8),
                "srctype": "pencil",
                "srcpos": [x // 2, y // 2, 0],
                "srcdir": [0, 0, 1],
                # "srcparam1": [10, 0, 0, 0],
                "unitinmm": 1e-3,
                "tstart": 0,
                "tend": 5e-8,
                "tstep": 5e-8,
                "issrcfrom0": 1,
                "prop": [
                    [0, 1, 0, 1],
                    corn,
                    epi,
                    pap,
                    ubn,
                    # ret,
                    # dbn,
                    # hypo,
                ],
                "detpos": [
                    [a, b, 9, 5]
                    for a in np.linspace(5, x - 5, (x) // 10, dtype=int)
                    for b in np.linspace(5, y - 5, (y) // 10, dtype=int)
                ],  # prop + detpos <= 4000
                # "savedetflag": "dpv",
                # "issaveref": 1,
                "flog": 0,
                "debuglevel": "p",
                "maxdetphoton": nphoton,
                # "seed": int(s * 1e4) * 1_000_000
                # + int(c) * 1000
                # + int(l),  # ensure different seeds
            }

            shapes = [
                {
                    "ZLayers": [
                        [10, 20, 1],  # corn
                        [20, 100, 2],  # epi
                        [100, 260, 3],  # pap
                        [260, 360, 4],  # ubn
                        # [360, 1760, 5],  # ret
                        # [1760, 1860, 6],  # dbn
                        # [1860, z, 7],  # hypo
                    ]
                }
            ]
            cfg["shapes"] = jd.show({"Shapes": shapes}, {"string": True})

            # Run the Monte Carlo simulation
            res = pmcx.mcxlab(cfg)

            # Process and analyze the results
            det_count = np.array(
                [
                    np.float64(np.count_nonzero(res["detp"]["detid"] == x + 1))
                    for x in range(len(cfg["detpos"]))
                ]
            ).reshape((x) // 10, (y) // 10)

            output = np.vstack((output, det_count[np.newaxis, :, :]))

        # Save the output for the current sto2 and c_hem combination
        np.save(
            f"xgboost_lam_diam/xgboost_training_dataset/sto_{s}_c_{c}.npy",
            output / nphoton,
        )
