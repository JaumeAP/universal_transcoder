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
import jax
import numpy as np
import pytest

from universal_transcoder.auxiliars.get_cloud_points import (
    get_equi_circumference_points,
)
from universal_transcoder.auxiliars.get_input_channels import (
    get_input_channels_vbap,
)
from universal_transcoder.auxiliars.my_coordinates import MyCoordinates
from universal_transcoder.calculations.set_up_system import set_up_general

THRESHOLD = 10 ** (3.0 / 20)  # +3 dB


def _state(T_initial, total_gains_lin=0, total_gains_quad=0):
    layout = MyCoordinates.mult_points(
        np.array([(-45.0, 0, 1), (45.0, 0, 1), (180.0, 0, 1)])
    )
    cloud = get_equi_circumference_points(12, plot_show=False)
    coefficients = dict.fromkeys(
        [
            "energy",
            "radial_intensity",
            "transverse_intensity",
            "pressure",
            "radial_velocity",
            "transverse_velocity",
            "in_phase_quad",
            "symmetry_quad",
            "in_phase_lin",
            "symmetry_lin",
            "sparsity_quad",
            "sparsity_lin",
        ],
        0,
    )
    coefficients["total_gains_lin"] = total_gains_lin
    coefficients["total_gains_quad"] = total_gains_quad
    info = {
        "input_matrix_optimization": get_input_channels_vbap(cloud, layout),
        "cloud_optimization": cloud,
        "output_layout": layout,
        "coefficients": coefficients,
        "directional_weights": 1,
        "T_initial": np.asarray(T_initial, dtype=float),
    }
    state, T_flatten = set_up_general(info)
    return state, np.asarray(T_flatten, dtype=float)


def _matrix(value):
    """3x3 matrix with one gain equal to 'value' and the rest well below +3 dB"""
    T = np.full((3, 3), 0.5)
    T[1, 2] = value
    return T


@pytest.mark.parametrize("term", ["total_gains_lin", "total_gains_quad"])
def test_no_cost_below_threshold(term):
    state, T = _state(_matrix(-0.9 * THRESHOLD), **{term: 1})
    assert float(state.cost_function(T)) == 0
    np.testing.assert_array_equal(np.array(jax.grad(state.cost_function)(T)), 0)


# A gain above +3 dB must cost something and the gradient must pull it back
@pytest.mark.parametrize("term", ["total_gains_lin", "total_gains_quad"])
@pytest.mark.parametrize("sign", [1, -1])
def test_gradient_pulls_gain_back(term, sign):
    state, T = _state(_matrix(sign * 2 * THRESHOLD), **{term: 1})
    gradient = np.array(jax.grad(state.cost_function)(T))
    position = 1 * 3 + 2
    assert float(state.cost_function(T)) > 0
    assert sign * gradient[position] > 0
    assert np.count_nonzero(gradient) == 1


@pytest.mark.parametrize("term", ["total_gains_lin", "total_gains_quad"])
def test_cost_grows_with_the_excess(term):
    costs = []
    for factor in (1.2, 1.5, 2.0):
        state, T = _state(_matrix(factor * THRESHOLD), **{term: 1})
        costs.append(float(state.cost_function(T)))
    assert costs[0] < costs[1] < costs[2]


@pytest.mark.parametrize("term", ["total_gains_lin", "total_gains_quad"])
def test_gradient_matches_finite_differences(term):
    state, T = _state(_matrix(1.7 * THRESHOLD), **{term: 1})
    gradient = np.array(jax.grad(state.cost_function)(T), dtype=float)
    h = 1e-3
    finite = np.array(
        [
            (float(state.cost_function(T + h * e)) - float(state.cost_function(T - h * e)))
            / (2 * h)
            for e in np.eye(T.size)
        ]
    )
    np.testing.assert_allclose(gradient, finite, atol=1e-3)
