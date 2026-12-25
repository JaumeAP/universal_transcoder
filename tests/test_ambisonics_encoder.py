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

import math

import numpy as np
from scipy.special import lpmv

from universal_transcoder.auxiliars.my_coordinates import MyCoordinates
from universal_transcoder.encoders.ambisonics_encoder import ambisonics_encoder


def test_ambisonics_encoder1():
    virtual = MyCoordinates.point(0, 0)
    n = 1
    wxyz = ambisonics_encoder(virtual, n)
    expected = np.array([1, 0, 0, 1])
    np.testing.assert_allclose(wxyz, expected, atol=1e-15)


def test_ambisonics_encoder2():
    virtual = MyCoordinates.point(90, 0)
    n = 2
    wxyz = ambisonics_encoder(virtual, n)
    expected = np.array([1, 1, 0, 0, 0, 0, -0.5, 0, -0.8660254038])
    np.testing.assert_allclose(wxyz, expected, atol=1e-15)  # rtol=1e-07


def test_ambisonics_encoder3():
    virtual = MyCoordinates.point(90, 0)
    n = 4
    size = ambisonics_encoder(virtual, n).size
    expected = (n + 1) ** 2
    np.testing.assert_allclose(size, expected, atol=1e-15)  # rtol=1e-07


def test_ambisonics_encoder4():
    virtual = MyCoordinates.point(90, 0)
    n = 5
    size = ambisonics_encoder(virtual, n).size
    expected = (n + 1) ** 2
    np.testing.assert_allclose(size, expected, atol=1e-15)  # rtol=1e-07


def _sn3d_reference(azimuth_deg, elevation_deg, order):
    """ACN/SN3D real spherical harmonics from the definition, with scipy's
    associated Legendre functions (independent of the encoder's formulas)."""
    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(elevation_deg)
    out = []
    for n in range(order + 1):
        for m in range(-n, n + 1):
            abs_m = abs(m)
            norm = math.sqrt(
                (1 if m == 0 else 2)
                * math.factorial(n - abs_m)
                / math.factorial(n + abs_m)
            )
            # (-1)^abs_m removes the Condon-Shortley phase that lpmv includes
            legendre = (-1) ** abs_m * lpmv(abs_m, n, math.sin(elevation))
            if m < 0:
                trig = math.sin(abs_m * azimuth)
            else:
                trig = math.cos(abs_m * azimuth)
            out.append(norm * legendre * trig)
    return np.array(out)


_MAX_ORDER = 5
_DIRECTIONS = [
    (0, 0),
    (90, 0),
    (30, 20),
    (-45, 35),
    (110, -60),
    (-160, 75),
    (17, -8),
    (0, 90),
    (0, -90),
]


def test_ambisonics_encoder_matches_sn3d_definition():
    for azimuth, elevation in _DIRECTIONS:
        point = MyCoordinates.point(azimuth, elevation)
        gains = ambisonics_encoder(point, _MAX_ORDER)
        expected = _sn3d_reference(azimuth, elevation, _MAX_ORDER)
        np.testing.assert_allclose(
            gains,
            expected,
            rtol=0,
            atol=1e-12,
            err_msg=f"azimuth={azimuth}, elevation={elevation}",
        )


def test_ambisonics_encoder_sn3d_addition_theorem():
    # In SN3D the squared gains of one order sum to 1 in every direction
    orders = range(_MAX_ORDER + 1)
    for azimuth, elevation in _DIRECTIONS:
        point = MyCoordinates.point(azimuth, elevation)
        gains = ambisonics_encoder(point, _MAX_ORDER)
        per_order = [np.sum(gains[n**2 : (n + 1) ** 2] ** 2) for n in orders]
        np.testing.assert_allclose(
            per_order,
            np.ones(_MAX_ORDER + 1),
            rtol=0,
            atol=1e-12,
            err_msg=f"azimuth={azimuth}, elevation={elevation}",
        )
