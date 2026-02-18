from scipy.stats import qmc
import numpy as np

sampler = qmc.LatinHypercube(d=11)

# Independent variables
# 1. StO2: 0.4 to 1.0
# 2. cHb: 70 to 200 g/L
# 3. mel: 0.0 to 0.4 (fraction of melanin in epidermis)
# 4. pblood: 0.0 to 0.1 (fraction of blood in pap)
# 5. ublood: 0.0 to 0.5 (fraction of blood in ubn)
# 6. Xwater: 0.0 to 1.0 (fraction of water in layer X) (5 layers: corn, epi, pap, ubn, ret)
# 7. fat: 0.0 to 1.0 (fraction of fat in hypo)

sample = sampler.random(n=3)  # 5000 samples

# Relevant wavelengths
LAM = [660.0, 730.0, 810.0, 850.0, 930.0, 970.0]  # (nm)

# Critical values for simulation
STO = (0.4, 1.0)  # StO2
CHB = (70.0, 200.0)  # HbT (g/L)
MEL = (0.0, 0.4)  # fraction of melanin in epidermis
PBLOOD = (0.0, 0.1)  # fraction of blood in pap
UBLOOD = (0.0, 0.5)  # fraction of blood in ubn
WATER = (0.0, 1.0)  # fraction of water in layer X (5 layers: corn, epi, pap, ubn, ret)
FAT = (0.0, 1.0)  # fraction of fat in hypo

var_z_array = np.array(
    [
        STO[0],
        CHB[0],
        MEL[0],
        PBLOOD[0],
        UBLOOD[0],
        WATER[0],
        WATER[0],
        WATER[0],
        WATER[0],
        WATER[0],
        FAT[0],
    ]
)
var_array = np.array(
    [
        STO[1] - STO[0],
        CHB[1] - CHB[0],
        MEL[1] - MEL[0],
        PBLOOD[1] - PBLOOD[0],
        UBLOOD[1] - UBLOOD[0],
        WATER[1] - WATER[0],
        WATER[1] - WATER[0],
        WATER[1] - WATER[0],
        WATER[1] - WATER[0],
        WATER[1] - WATER[0],
        FAT[1] - FAT[0],
    ]
)
rng_var = sample * var_array + var_z_array
print(rng_var)
