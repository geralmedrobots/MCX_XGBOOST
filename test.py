import numpy as np

X, Y, Z = 500, 500, 500  # voxels
NPHOTON = 1e8

DET_R = 1
DET_X = np.linspace(0, X - 1, 60, dtype=int)
DET_Y = np.linspace(0, Y - 1, 60, dtype=int)

print(DET_X)