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
import warnings
from types import SimpleNamespace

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


def _info():
    input_layout = MyCoordinates.mult_points(
        np.array([(-30.0, 0, 1), (30.0, 0, 1), (0.0, 0, 1)])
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
        "save_results": False,
        "results_file_name": None,
    }


def _fake_minimize(success, message):
    def minimize(fun, x0, jac=None, **kwargs):
        x0 = np.asarray(x0, dtype=float)
        return SimpleNamespace(
            x=x0,
            fun=float(fun(x0)),
            jac=np.full(x0.shape, 0.5),
            nit=7,
            success=success,
            status=0 if success else 2,
            message=message,
        )

    return minimize


# The caller must be told when BFGS stops without reaching its tolerance
def test_optimize_warns_when_not_converged(monkeypatch):
    message = "Desired error not necessarily achieved due to precision loss."
    monkeypatch.setattr(optimization, "minimize", _fake_minimize(False, message))
    with pytest.warns(RuntimeWarning, match="precision loss") as record:
        T = optimize(_info())
    assert T.shape == (3, 3)
    text = str([w for w in record if w.category is RuntimeWarning][0].message)
    assert "7 iterations" in text
    assert "gradient norm" in text


def test_optimize_silent_when_converged(monkeypatch):
    monkeypatch.setattr(optimization, "minimize", _fake_minimize(True, "ok"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        optimize(_info())
