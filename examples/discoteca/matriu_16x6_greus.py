"""Matriu 16 objectes fixos -> 6 greus. Posicions d'exemple, no mesurades.

Optimitza pressio i velocitat (suma coherent), no energia, perque en greus
els altaveus sumen en fase. Els objectes elevats es projecten a elevacio 0.
"""

from pathlib import Path

import numpy as np

from posicions import GREUS, OBJECTES
from universal_transcoder.auxiliars.my_coordinates import MyCoordinates
from universal_transcoder.calculations.optimization import optimize


def coords(positions):
    return MyCoordinates.mult_points(np.array([(a, e, 1.0) for a, e in positions]))


np.random.seed(0)
T = optimize({
    "input_matrix_optimization": np.identity(len(OBJECTES)),
    "cloud_optimization": coords([(a, 0) for a, _ in OBJECTES]),
    "output_layout": coords(GREUS),
    "coefficients": {
        "energy": 0, "radial_intensity": 0, "transverse_intensity": 0,
        "pressure": 5, "radial_velocity": 2, "transverse_velocity": 1,
        "in_phase_quad": 10000, "symmetry_quad": 2, "in_phase_lin": 0,
        "symmetry_lin": 0, "total_gains_lin": 0, "total_gains_quad": 0,
    },
    "directional_weights": 1,
    "show_results": False,
    "save_results": False,
    "results_file_name": None,
})

header = "greu," + ",".join(f"obj{i + 1}({a}/{e})" for i, (a, e) in enumerate(OBJECTES))
rows = [f"spk{i + 1}({a}/{e})," + ",".join(f"{g:.4f}" for g in T[i])
        for i, (a, e) in enumerate(GREUS)]
out = Path(__file__).with_name("matriu_16x6_greus.csv")
out.write_text("\n".join([header, *rows]) + "\n")

pressure = T.sum(axis=0)
print("shape", T.shape, "min", T.min().round(4), "max", T.max().round(4))
print("pressio per objecte dB", np.round(20 * np.log10(pressure), 2))
for j, (a, e) in enumerate(OBJECTES):
    print(f"obj{j+1}({a}/{e})", {f"spk{i+1}": float(round(T[i, j], 2)) for i in range(len(GREUS)) if abs(T[i, j]) > 0.1})
