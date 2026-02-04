import numpy as np
import pmcx
import matplotlib.pyplot as plt
import jdata as jd
from data.dataset import calculate_optical_properties
from pathlib import Path


def get_deepest_photon(res, tol: float = 0.0) -> tuple[int, int, int] | None:
    """Return deepest (x, y, z) index with flux above tol."""
    flux = res.get("flux")
    if flux is None:
        return None
    mask = flux > tol
    if not np.any(mask):
        return None
    deepest_x = int(np.max(np.nonzero(mask)[0]))
    deepest_y = int(np.max(np.nonzero(mask)[1]))
    deepest_z = int(np.max(np.nonzero(mask)[2]))
    return deepest_x, deepest_y, deepest_z


x, y, z = 500, 500, 500
sat = 0.9  # StO2
c_hem = 150  # g/L
lam = [660, 730, 810, 850, 930, 970]  # nm
nphoton = 1e8

# for l in lam:
l = 800
corn = list(calculate_optical_properties(l, sat, c_hem, "corn"))
epi = list(calculate_optical_properties(l, sat, c_hem, "epi"))
pap = list(calculate_optical_properties(l, sat, c_hem, "pap"))
ubn = list(calculate_optical_properties(l, sat, c_hem, "ubn"))
# ret = list(calculate_optical_properties(lam, sat, c_hem, "ret"))
# dbn = list(calculate_optical_properties(lam, sat, c_hem, "dbn"))
# hypo = list(calculate_optical_properties(lam, sat, c_hem, "hypo"))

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
        [a, b, 9, 1]
        for a in np.linspace(0, x - 1, 60, dtype=int)
        for b in np.linspace(0, y - 1, 60, dtype=int)
    ],  # prop + detpos <= 4000
    # "savedetflag": "dpv",
    # "issaveref": 1,
    "flog": 0,
    "debuglevel": "p",
    "maxdetphoton": nphoton,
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

res = pmcx.mcxlab(cfg)
det_count = np.log10(
    np.array(
        [
            np.float64(np.count_nonzero(res["detp"]["detid"] == x + 1))
            for x in range(len(cfg["detpos"]))
        ]
    )
)

print(res["detp"].keys())

# Plot detector counts as heatmap
x_det = len(np.linspace(0, x - 1, 60, dtype=int))
y_det = len(np.linspace(0, y - 1, 60, dtype=int))
det_grid = det_count.reshape((x_det, y_det)).T
# Mask non-finite values (e.g., log10(0) -> -inf) so they render as a distinct color
det_grid_masked = np.ma.masked_invalid(det_grid)
cmap_det = plt.cm.get_cmap("hot").copy()
cmap_det.set_bad(color="black")
finite_vals = det_grid[np.isfinite(det_grid)]
vmin_det = finite_vals.min() if finite_vals.size else None

# Visualize detector counts and flux views in one window
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

im_det = axes[0].imshow(
    det_grid_masked,
    aspect="auto",
    origin="lower",
    cmap=cmap_det,
    vmin=vmin_det,
)
axes[0].set_title("Detector Counts")
axes[0].set_xlabel("X")
axes[0].set_ylabel("Y")
fig.colorbar(im_det, ax=axes[0], fraction=0.046, pad=0.04, label="Photon Count")

im_depth = axes[1].imshow(np.log10(res["flux"][x // 2, :, :300]), aspect="auto")
axes[1].axvline(x=10, color="black", linestyle="-", linewidth=0.8, alpha=0.6)
axes[1].axvline(x=20, color="black", linestyle="-", linewidth=0.8, alpha=0.6)
axes[1].axvline(x=100, color="black", linestyle="-", linewidth=0.8, alpha=0.6)
axes[1].axvline(x=260, color="black", linestyle="-", linewidth=0.8, alpha=0.6)
axes[1].set_title("Flux vs depth (x=center slice)")
fig.colorbar(im_depth, ax=axes[1], fraction=0.046, pad=0.04)

im_slice = axes[2].imshow(np.log10(res["flux"][:, :, 9]), aspect="auto")
axes[2].set_title("Flux slice at z=9")
fig.colorbar(im_slice, ax=axes[2], fraction=0.046, pad=0.04)

deepest_coords = get_deepest_photon(res)
if deepest_coords is None:
    depth_text = "Deepest non-zero flux: none"
else:
    depth_text = f"Deepest non-zero flux at (x,y,z)=({deepest_coords[0]}, {deepest_coords[1]}, {deepest_coords[2]})"
    print(depth_text)
plt.suptitle(depth_text)

plt.tight_layout(rect=[0, 0, 1, 0.95])
output_path = Path(f"figures/skin_sim_{l}.png")
output_path.parent.mkdir(parents=True, exist_ok=True)
plt.show()
plt.savefig(output_path, dpi=200)
plt.close(fig)
print(f"Saved visualization to {output_path}")
