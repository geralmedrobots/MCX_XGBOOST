import numpy as np

# Relevant wavelengths
LAM = [660.0, 730.0, 810.0, 850.0, 930.0, 970.0]  # (nm)


# Calculate optical properties for all combinations of parameters
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data.deoxy_hemoglobin_extinction as dhe
import data.oxy_hemoglobin_extinction as ohe
import data.water_absorption as wa
import data.lipid_absorption as la


class Layer:
    def __init__(
        self,
        a: int,
        n: float,
        c_blood: float,
        r: float,
        c_water: float,
        c_fat: float,
        c_mel: dict[str, float] | float,
    ):
        self.a = a
        self.n = n
        self.c_blood = c_blood
        self.r = r
        self.c_water = c_water
        self.c_fat = c_fat
        self.c_mel = c_mel


layers = {
    "corn": Layer(a=100, n=1.5, c_blood=0, r=0, c_water=0.05, c_fat=0, c_mel=0),
    "epi": Layer(
        a=45,
        n=1.34,
        c_blood=0,
        r=0,
        c_water=0.2,
        c_fat=0,
        c_mel={"cauc": 0.02, "asi": 0.13, "afr": 0.3},
    ),
    "pap": Layer(a=30, n=1.4, c_blood=0.04, r=0.1114, c_water=0.5, c_fat=0, c_mel=0),
    "ubn": Layer(a=35, n=1.34, c_blood=0.3, r=0.1114, c_water=0.6, c_fat=0, c_mel=0),
    "ret": Layer(a=25, n=1.4, c_blood=0.04, r=0.1114, c_water=0.7, c_fat=0, c_mel=0),
    "dbn": Layer(a=30, n=1.38, c_blood=0.1, r=0.1114, c_water=0.7, c_fat=0, c_mel=0),
    "hypo": Layer(a=1, n=1.44, c_blood=0.05, r=0.1114, c_water=0.7, c_fat=0.6, c_mel=0),
}


def calculate_optical_properties_all_var(
    lam: float,
    sto: float,
    chb: float,
    layer: str,
    skin: str = "cauc",
    blood: float | None = None,
    r: float | None = None,
    water: float | None = None,
    fat: float | None = None,
    mel: float | None = None,
) -> tuple[float, float, float, float]:
    """Calculate the optical properties (mus, g, mua, n) for each layer of the skin"""

    layer_data = layers[layer]
    a = layer_data.a
    n = layer_data.n

    if blood is not None:
        c_blood = blood
    else:
        c_blood = layer_data.c_blood

    if r is None:
        r = layer_data.r

    if water is not None:
        c_water = water
    else:
        c_water = layer_data.c_water

    if fat is not None:
        c_fat = fat
    else:
        c_fat = layer_data.c_fat

    if mel is not None:
        c_mel = mel
    else:
        if layer == "epi":
            c_mel = layer_data.c_mel[skin]  # type: ignore
        else:
            c_mel = layer_data.c_mel

    mw_hem = 64458
    ext_base = 7.84e8 * lam**-3.255

    g = 0.62 + lam * 0.29e-3
    mus = (
        a
        * 10  # mm-1 to cm-1
        * (
            1.1e12
            * lam**-4
            / (1.1e12 * lam**-4 + 73.7 * lam**-0.22)
            * (lam / 633) ** -4
            + 73.7
            * lam**-0.22
            / (1.1e12 * lam**-4 + 73.7 * lam**-0.22)
            * (lam / 633) ** -0.22
        )
        # / (1 - g) # a is not reduced scattering coefficient, so we do not divide by (1 - g)
    )

    ext_water = wa.get_water_absorption_extinction_coefficient(lam)
    ext_fat = la.get_lipid_extinction_coefficient(lam)
    ext_mel = 1.7e12 * (lam**-3.48)  # eumelanin linear approximation
    ext_hbo = ohe.get_oxyhemo_extinction_coefficient(lam)
    ext_hb = dhe.get_deoxy_hemoglobin_extinction(lam)

    if layer == "corn":
        mua = (1 - 3e-4 * lam + 0.125 * ext_base) * 0.95 + ext_water * 0.05
    else:
        mua = (
            2.303 * ext_hbo * sto * (chb * c_blood / mw_hem)
            + 2.303 * ext_hb * (1 - sto) * (chb * c_blood / mw_hem)
            + ext_mel * c_mel
            + ext_water * c_water * (1 - r * c_blood)
            + ext_fat * c_fat * (1 - r * c_blood)
            + ext_base * (1 - c_blood - c_fat - c_mel) * (1 - r * c_blood)  # type: ignore
        )

    return mus, g, mua, n


# Quantum Efficiency-based correction for detector sensitivity
def apply_qe_correction(det_counts: np.ndarray, lam: float) -> np.ndarray:
    # Load QE data
    qe_data = np.loadtxt("data/qe.csv", delimiter=",", skiprows=1)
    wavelengths = qe_data[:, 0]
    qe_values = qe_data[:, 1]/100.0  # convert percentage to fraction

    # Interpolate QE for the given wavelength
    if lam < wavelengths[0] or lam > wavelengths[-1]:
        raise ValueError(f"Wavelength {lam} nm is out of QE data range.")
    qe_interp = np.interp(lam, wavelengths, qe_values)

    # Apply correction (avoid division by zero)
    if qe_interp <= 0:
        raise ValueError(f"QE value for wavelength {lam} nm is non-positive.")
    corrected_counts = det_counts * qe_interp
    return corrected_counts


# LHS sampling for parameter combinations
from scipy.stats import qmc


def sample_sim_parameters(n_samples: int = 1000) -> np.ndarray:

    # Independent variables
    # 1. StO2: 0.4 to 1.0
    # 2. cHb: 70 to 200 g/L
    # 3. ublood: 0.0 to 0.5 (fraction of blood in ubn)
    # 4. mel: 0.0 to 0.4 (fraction of melanin in epidermis)
    vars = np.array(
        [
            [0.4, 1.0],  # StO2
            [70.0, 200.0],  # cHb (g/L)
            [0.0, 0.5],  # ublood (fraction of blood in ubn)
            [0.0, 0.4],  # mel (fraction of melanin in epidermis)
            [0.0, 0.1],  # fraction of blood in pap
            [
                0.0,
                1.0,
            ],  # fraction of water in layer X (5 layers: corn, epi, pap, ubn, ret)
            [
                0.0,
                1.0,
            ],  # fraction of water in layer X (5 layers: corn, epi, pap, ubn, ret)
            [
                0.0,
                1.0,
            ],  # fraction of water in layer X (5 layers: corn, epi, pap, ubn, ret)
            [
                0.0,
                1.0,
            ],  # fraction of water in layer X (5 layers: corn, epi, pap, ubn, ret)
            [
                0.0,
                1.0,
            ],  # fraction of water in layer X (5 layers: corn, epi, pap, ubn, ret)
            # [0.0, 1.0],  # fraction of fat in layer X (5 layers: corn, epi, pap, ubn, ret)
        ]
    )
    sampler = qmc.LatinHypercube(d=vars.shape[0])

    diff = vars[:, 1] - vars[:, 0]
    rng_var = sampler.random(n=n_samples) * diff + vars[:, 0]
    return rng_var


# MCX configuration
import pmcx
import jdata as jd

rng_var = sample_sim_parameters(n_samples=100)

X, Y, Z = 500, 500, 500  # voxels
NPHOTON = 1e8

DET_R = 1
DET_X = np.linspace(0, X - 1, 60, dtype=int)
DET_Y = np.linspace(0, Y - 1, 60, dtype=int)


for s, c, b, m, p, w1, w2, w3, w4, w5 in rng_var:
    output = np.zeros((0, len(DET_X), len(DET_Y)), dtype=np.float64)
    for l in LAM:
        corn = list(calculate_optical_properties_all_var(l, s, c, "corn", water=w1))
        epi = list(
            calculate_optical_properties_all_var(l, s, c, "epi", mel=m, water=w2)
        )
        pap = list(
            calculate_optical_properties_all_var(l, s, c, "pap", blood=p, water=w3)
        )
        ubn = list(
            calculate_optical_properties_all_var(l, s, c, "ubn", blood=b, water=w4)
        )
        ret = list(calculate_optical_properties_all_var(l, s, c, "ret", water=w5))

        CFG = {
            "nphoton": NPHOTON,
            "vol": np.zeros((X, Y, Z), dtype=np.uint8),
            "srctype": "pencil",
            "srcpos": [X // 2, Y // 2, 0],
            "srcdir": [0, 0, 1],
            "unitinmm": 1e-3,
            "tstart": 0,
            "tend": 5e-8,
            "tstep": 5e-8,
            "issrcfrom0": 1,
            # "srcparam1": [10, 0, 0, 0],
            "prop": [
                [0, 1, 0, 1],
                corn,
                epi,
                pap,
                ubn,
                ret,
                # dbn,
                # hypo,
            ],
            "detpos": [
                [a, b, 9, DET_R] for a in DET_X for b in DET_Y
            ],  # prop + detpos <= 4000
            "savedetflag": "dpv",
            "issaveref": 1,
            # "seed": int(s * 1e4) * 1_000_000
            # + int(c) * 1000
            # + int(l),  # ensure different seeds
            "shapes": jd.show(
                {
                    "Shapes": [
                        {
                            "ZLayers": [
                                [10, 20, 1],  # corn
                                [20, 100, 2],  # epi
                                [100, 260, 3],  # pap
                                [260, 360, 4],  # ubn
                                [360, 1760, 5],  # ret
                                # [1760, 1860, 6],  # dbn
                                # [1860, Z, 7],  # hypo
                            ]
                        }
                    ]
                },
                {"string": True},
            ),
            "flog": 0,
            "debuglevel": "p",
        }

        res = pmcx.mcxlab(CFG)
        DET_COUNT = apply_qe_correction(np.array(
            [
                np.float64(np.count_nonzero(res["detp"]["detid"] == x + 1))
                for x in range(len(CFG["detpos"]))
            ]), l
        ).reshape(len(DET_X), len(DET_Y))
        output = np.vstack((output, DET_COUNT[np.newaxis, :, :]))

    np.save(
        f"xgboost_skin/qe_samples/s_{s:.04f}_c_{c:.04f}_b_{b:.04f}_m_{m:.04f}_p_{p:.04f}_w1_{w1:.04f}_w2_{w2:.04f}_w3_{w3:.04f}_w4_{w4:.04f}_w5_{w5:.04f}.npy",
        output / NPHOTON,
    )
