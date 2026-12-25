"""
Copyright (c) 2024 Dolby Laboratories and contributors
Copyright (c) 2023 Dolby Laboratories

Redistribution and use in source and binary forms, with or without modification, are permitted 
provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions 
and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions
and the following disclaimer in the documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or 
promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY EXPRESS OR IMPLIED 
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A 
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR 
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED 
TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING 
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE 
POSSIBILITY OF SUCH DAMAGE.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from universal_transcoder.auxiliars.get_cloud_points import (
    get_equi_circumference_points,
)
from universal_transcoder.auxiliars.get_input_channels import (
    get_input_channels_vbap,
)
from universal_transcoder.auxiliars.my_coordinates import MyCoordinates
from universal_transcoder.calculations import optimization
from universal_transcoder.calculations.optimization import optimize


def _info_2D(name):
    """Small 2D case: every point of the cloud and every speaker at elevation 0"""
    input_layout = MyCoordinates.mult_points(
        np.array([(-30.0, 0, 1), (30.0, 0, 1), (0.0, 0, 1), (-110.0, 0, 1), (110.0, 0, 1)])
    )
    output_layout = MyCoordinates.mult_points(
        np.array([(-45.0, 0, 1), (45.0, 0, 1), (180.0, 0, 1)])
    )
    cloud = get_equi_circumference_points(12, plot_show=False)
    coefficients = dict.fromkeys(
        [
            "radial_intensity",
            "transverse_intensity",
            "pressure",
            "radial_velocity",
            "transverse_velocity",
            "in_phase_quad",
            "symmetry_quad",
            "in_phase_lin",
            "symmetry_lin",
            "total_gains_lin",
            "total_gains_quad",
            "sparsity_quad",
            "sparsity_lin",
        ],
        0,
    )
    coefficients["energy"] = 1
    return {
        "input_matrix_optimization": get_input_channels_vbap(cloud, input_layout),
        "cloud_optimization": cloud,
        "output_layout": output_layout,
        "coefficients": coefficients,
        "directional_weights": 1,
        "show_results": False,
        "save_results": True,
        "results_file_name": name,
    }


@pytest.fixture
def in_tmp_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield tmp_path
    plt.close("all")


# A 2D case must save its matrix, log and plots without failing
def test_optimize_2D_saves_results(in_tmp_dir):
    T = optimize(_info_2D("case_2D"))
    folder = in_tmp_dir / "saved_results" / "case_2D"
    assert T.shape == (3, 5)
    np.testing.assert_allclose(np.load(folder / "case_2D.npy"), T)
    assert (folder / "optimization_log.json").exists()
    assert (folder / "optimization_plots.png").exists()


# The matrix must be on disk before any log or plot is produced
def test_matrix_saved_before_logs_and_plots(in_tmp_dir, monkeypatch):
    def failing_log(*args, **kwargs):
        raise RuntimeError("log failed")

    monkeypatch.setattr(optimization, "write_optimization_log", failing_log)
    with pytest.raises(RuntimeError, match="log failed"):
        optimize(_info_2D("case_fail"))
    saved = np.load(in_tmp_dir / "saved_results" / "case_fail" / "case_fail.npy")
    assert saved.shape == (3, 5)
    assert np.all(np.isfinite(saved))
