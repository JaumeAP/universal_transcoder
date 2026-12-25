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
import subprocess
import sys

import jax.numpy as jnp
import numpy as np

from universal_transcoder.calculations.energy_intensity import energy_calculation
from universal_transcoder.calculations.pressure_velocity import pressure_calculation


# The flag must be set by the package itself, whatever the import order
def test_x64_enabled_on_import():
    code = (
        "import jax\n"
        "import universal_transcoder.calculations.energy_intensity\n"
        "import jax.numpy as jnp\n"
        "assert jax.config.jax_enable_x64\n"
        "assert jnp.ones(1).dtype == jnp.float64\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_energy_and_pressure_keep_float64():
    speaker_signals = jnp.array(np.array([[1.0, 1e-9], [0.5, 0.25]]))
    assert energy_calculation(speaker_signals).dtype == jnp.float64
    assert pressure_calculation(speaker_signals).dtype == jnp.float64
    # 1 + 1e-9 is not representable in float32
    assert float(pressure_calculation(speaker_signals)[0]) - 1.0 > 0
