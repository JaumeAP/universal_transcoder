"""Matriu 16 objectes fixos -> 10 aguts. Posicions d'exemple, no mesurades."""

from pathlib import Path

import numpy as np

from universal_transcoder.auxiliars.my_coordinates import MyCoordinates
from universal_transcoder.calculations.optimization import optimize

# (azimut, elevacio) en graus, azimut positiu = esquerra
AGUTS = [(30, 0), (-30, 0), (90, 0), (-90, 0), (150, 0), (-150, 0),
         (45, 35), (-45, 35), (135, 35), (-135, 35)]
OBJECTES = [(0, 0), (30, 0), (-30, 0), (70, 0), (-70, 0), (110, 0), (-110, 0),
            (150, 0), (-150, 0), (180, 0), (45, 35), (-45, 35), (90, 35),
            (-90, 35), (135, 35), (-135, 35)]


def coords(positions):
    return MyCoordinates.mult_points(np.array([(a, e, 1.0) for a, e in positions]))


np.random.seed(0)
T = optimize({
    "input_matrix_optimization": np.identity(len(OBJECTES)),
    "cloud_optimization": coords(OBJECTES),
    "output_layout": coords(AGUTS),
    "coefficients": {
        "energy": 5, "radial_intensity": 2, "transverse_intensity": 1,
        "pressure": 0, "radial_velocity": 0, "transverse_velocity": 0,
        "in_phase_quad": 10000, "symmetry_quad": 2, "in_phase_lin": 0,
        "symmetry_lin": 0, "total_gains_lin": 0, "total_gains_quad": 0,
    },
    "directional_weights": 1,
    "show_results": False,
    "save_results": False,
    "results_file_name": None,
})

header = "agut," + ",".join(f"obj{i + 1}({a}/{e})" for i, (a, e) in enumerate(OBJECTES))
rows = [f"spk{i + 1}({a}/{e})," + ",".join(f"{g:.4f}" for g in T[i])
        for i, (a, e) in enumerate(AGUTS)]
out = Path(__file__).with_name("matriu_16x10.csv")
out.write_text("\n".join([header, *rows]) + "\n")

energy = (T**2).sum(axis=0)
print("shape", T.shape, "min", T.min().round(4), "max", T.max().round(4))
print("energia per objecte dB", np.round(10 * np.log10(energy), 2))
for j, (a, e) in enumerate(OBJECTES):
    print(f"obj{j+1}({a}/{e})", {f"spk{i+1}": float(round(T[i, j], 2)) for i in range(10) if abs(T[i, j]) > 0.1})
