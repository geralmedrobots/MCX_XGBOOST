# Ensure project root is on sys.path so we can import the shared data package
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data.deoxy_hemoglobin_extinction as dhe
import data.oxy_hemoglobin_extinction as ohe
import data.water_absorption as wa
import data.lipid_absorption as la
import data.pheomelanin_extinction as pme


class Layer:
    def __init__(
        self,
        a: int,
        n: float,
        c_blood: float,
        r: float,
        c_water: float,
        c_fat: float,
        c_mel: float,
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


def calculate_optical_properties(
    lam: float, sat: float, c_hem: float, layer: str, skin: str = "cauc"
) -> tuple[float, float, float, float]:
    """
    Calculate the optical properties (mus, g, mua, n) for each layer of the skin.

    Args:
        lam (float): Wavelength in nm
        sat (float): StO2 value (0 to 1)
        c_hem (float): Concentration of hemoglobin in g/L
        layer (str): Layer name ("corn", "epi", "pap", "ubn", "ret", "dbn", "hypo")
        skin (str): Description of skin type ("cauc", "asi", "afr")

    Returns:
        Properties (tuple[float, float, float, float]): Tuple containing mus, g, mua, and n
    """

    layer_data = layers[layer]
    a = layer_data.a
    n = layer_data.n
    c_blood = layer_data.c_blood
    r = layer_data.r
    c_water = layer_data.c_water
    c_fat = layer_data.c_fat
    if layer == "epi":
        c_mel = layer_data.c_mel[skin]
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
            2.303 * ext_hbo * sat * (c_hem * c_blood / mw_hem)
            + 2.303 * ext_hb * (1 - sat) * (c_hem * c_blood / mw_hem)
            + ext_mel * c_mel
            + ext_water * c_water * (1 - r * c_blood)
            + ext_fat * c_fat * (1 - r * c_blood)
            + ext_base * (1 - c_blood - c_fat - c_mel) * (1 - r * c_blood)
        )

    return mus, g, mua, n


if __name__ == "__main__":
    lam = 570  # nm
    sat = 0.9  # StO2
    c_hem = 150  # g/L

    for layer in layers.keys():
        mus, g, mua, n = calculate_optical_properties(lam, sat, c_hem, layer, "asi")
        print(
            f"Layer: {layer:<10} | mus: {mus:<10.2f} cm^-1 | g: {g:<10.4f} | mua: {mua:<10.4f} cm^-1 | n: {n:<10.2f}"
        )
