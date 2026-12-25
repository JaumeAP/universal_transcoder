# Repository audit

Author: Jaume Puig

Date: 2026-12-25. Audited revision: `72c739e` (branch `main`, identical to
`upstream/main`).

This is a read-only audit. No source file was changed. Every finding says
whether it was confirmed by running code or only by reading it.

## 1. What the repository does

USAT (Universal Spatial Audio Transcoder, AES 156th Convention 2024, arXiv
2405.04471) computes an N x M transcoding matrix `T` between two spatial
audio formats. `optimize()` minimises, with BFGS (`scipy.optimize.minimize`,
gradients from JAX), a weighted sum of psychoacoustic terms evaluated on a
cloud of directions: energy, radial and transverse intensity, pressure,
radial and transverse velocity, in-phase, symmetry, sparsity and total
gain. An optional static decoder `Dspk` lets the output be a
layout-independent format such as Ambisonics.

1. `universal_transcoder/calculations/`: optimisation, cost function,
   system set-up, energy/intensity and pressure/velocity.
2. `universal_transcoder/encoders/`: Ambisonics (ACN/SN3D, up to order 5),
   VBAP 2D/3D, VBIP.
3. `universal_transcoder/auxiliars/`: clouds of points, decoder and input
   matrices, coordinates, left-right pairs, N3D/SN3D adapter.
4. `universal_transcoder/plots_and_logs/`: plots, logs, AllRAD import.
5. `paper/`: the four examples of the paper and the scripts for its figures.
6. `tests/`: 4 files, 37 tests.

## 2. Environment used

The pinned requirements cannot be installed as written on macOS arm64 with
Python 3.11 (`jaxlib==0.4.13` has no wheel). The checks ran with Python
3.11, jax and jaxlib 0.4.18, numpy 1.26.4, scipy 1.13.1, ml-dtypes 0.3.2,
matplotlib 3.7.1, cartopy 0.22.0, pyfar 0.5.3, `MPLBACKEND=Agg`.

`pytest tests`: 37 passed.

## 3. Findings confirmed by running code

### 3.1 Ambisonics encoder, orders 4 and 5 are wrong

`universal_transcoder/encoders/ambisonics_encoder.py:109-252`, compared with
an independent ACN/SN3D reference built on `scipy.special.lpmv`.

1. Orders 0 to 3 (16 channels): correct, error 0.
2. Orders 4 and 5: all 20 channels are wrong.
   1. 14 channels have the right shape and the wrong scale: x2.1213 at
      order 4, x2.3452 at order 5, x3.3166 for channel 30.
   2. Channel 20 (degree 4, order 0) has the sign inverted and scale x3.
   3. Channels 18, 22, 27, 29, 31 and 33 have the wrong shape (correlation
      with the reference: 0.741, 0.741, 0.770, 0.466, 0.466, 0.770).
3. Independent check: in SN3D the squares of the channels of one order sum
   to 1. The code gives 1 up to order 3, 3.87 to 9.04 at order 4 and 4.97 to
   23.0 at order 5.
4. The tests only check the vector length for orders 4 and 5
   (`tests/test_ambisonics_encoder.py:49-62`).

Impact on example 1 of the paper (5OA to 7.0.4, upper hemisphere,
cosine-weighted):

| Case | Energy dB (std) | Radial intensity | Transverse intensity | Angular error |
|---|---|---|---|---|
| AllRAD max-rE, repository encoder | -0.21 (0.59) | 0.824 | 0.106 | 7.5 deg |
| AllRAD max-rE, correct SN3D | -0.06 (0.50) | 0.834 | 0.091 | 6.4 deg |
| USAT, repository encoder | 0.01 (0.18) | 0.857 | 0.110 | 7.6 deg |
| Repository USAT matrix fed with correct SN3D | -0.17 (0.51) | 0.848 | 0.116 | 8.1 deg |
| USAT re-optimised with correct SN3D | 0.01 (0.22) | 0.857 | 0.111 | 7.6 deg |

USAT adapts to whatever encoder it is given, so its own metrics do not
change. The AllRAD baseline is penalised by the wrong encoder: with correct
SN3D the angular-error advantage of USAT disappears (6.4 against 7.6
degrees). A matrix optimised with this code is not valid for real 5OA
signals.

### 3.2 VBAP 2D selects the wrong speaker pair

`universal_transcoder/encoders/vbap_encoder.py:47-48` compares the source
azimuth in -180..180 with speaker azimuths in 0..360. With speakers at -30,
+30, -110, +110:

1. Azimuth 20: speakers [0, 1] chosen, expected 1 and 3.
2. Azimuth -160: speakers [0, 1] chosen, expected 3 and 2.
3. Azimuth 60 and -10: correct (the second only through the fallback).

### 3.3 64-bit mode of JAX is never enabled

`optimization.py:52` and `get_decoder_matrices.py:39` set
`JAX_ENABLE_X64` after `import jax` (`:32`, `:30`). Measured:
`jax_enable_x64 = False`, default dtype float32.

Consequence seen in the paper examples: the three optimisations that finish
end with `success=False` and `Desired error not necessarily achieved due to
precision loss.` `optimize()` does not report it.

### 3.4 The wheel is empty

`pyproject.toml:14` has `packages = ["universal_transcoder"]`. The built
wheel contains only `universal_transcoder/__init__.py`; subpackages and data
files are missing. An editable install works.

### 3.5 `paper/ex4_ObjectTo50.py` crashes

After 187 s of optimisation: `numpy.linalg.LinAlgError: Singular matrix` at
`plots_and_logs/write_logs.py:239` (`plt.savefig`, cartopy gridliner on a
Robinson axes when every point has elevation 0).

1. The matrix is lost, because `np.save` comes later (`optimization.py:131`).
2. It affects any 2D case with `save_results` or `show_results`.
3. Verified with cartopy 0.22.0 only.

### 3.6 Paper examples 1 to 3

| Script | Exit | Time | Iterations | Final cost |
|---|---|---|---|---|
| `ex1_5OAto704.py` | 0 | 742 s | 1420 | 0.3104 |
| `ex2_704to5OA.py` | 0 | 616 s | 246 | 0.1569 |
| `ex3_502to301irr.py` | 0 | 354 s | 54 | 0.665 |

1. With a corrected encoder: example 1 gives 786 iterations and cost
   0.3103, example 2 gives 446 iterations and cost 0.1416.
2. Example 2: the energy at the virtual speakers is very large (median
   7115, maximum 122263; with the corrected encoder, median 675, maximum
   5530), because the energy coefficient is 0 and `Dspk` is a
   pseudo-inverse.

### 3.7 Blocking plot by default

`auxiliars/get_cloud_points.py` has `plot_show=True` by default and calls
`plt.show()` (`:124` and others), which blocks a script on an interactive
backend.

### 3.8 Dependencies

1. The pins in `requirements.txt` are not installable as written (section 2).
2. numpy, scipy, pandas and seaborn are imported and not declared.
3. Importing `optimization.py` requires cartopy through its import chain.
4. numpy 2 breaks pyfar 0.5.3; a newer matplotlib breaks it too.

### 3.9 Plots

1. The regenerated maps of examples 1 and 2 match the committed PNG files
   qualitatively. The committed files predate the change to Cartopy and
   were not regenerated (different grid style; hemisphere maps are now
   cropped).
2. `plot_speaker_gains_2D.png`: the horizon mask
   (`speakers_plots.py:65`) takes two rows of the cloud (plus and minus 0.5
   degrees), so each curve is drawn twice with a straight return line; the
   legend is empty (`:110`, called before plotting); the axis is in radians;
   `log10` of negative gains gives NaN, silenced at `:37`.

## 4. Findings from reading the code (not executed)

1. `cost_function.py:144-151`: the total-gain terms are boolean counts, so
   their gradient is zero; the threshold is `10^(3/20)` while the comment
   says +6 dB.
2. `optimization.py:196-197`: the callback recomputes the cost without JIT.
3. `my_coordinates.py:76-78`: `mult_points` mutates the caller's array.
4. `vbap_encoder.py:120-124`: comment and condition disagree.
5. `e_i_plots.py:126` and `p_v_plots.py:67` use different horizon masks.
6. `e_i_plots.py:60` uses `PolarAxes | None`, which needs Python 3.10; the
   README says 3.8.
7. `write_logs.py:104-107`: `import_dict_json` reads the keys
   `input_matrix` and `cloud`; `generate_json` writes
   `input_matrix_optimization` and `cloud_optimization`.
8. `ex3_502to301irr.py`: four weights for three clouds (`:92`);
   `directional_weights: 1` discards the computed weights (`:124`);
   `T_initial` uses unseeded random noise (`:101`); wrong, unused t-design
   path (`:80-83`).
9. `ex2_704to5OA.py:116`: the key `ambisonics_encoding_order` is never read.
10. `paper/plots_paper/physics_boxplots.py`: wrong `saved_results` path
    (`:26`); the result of `filter_elevation` is discarded (`:95`, `:98`);
    pressure in dB uses `10*log10` (`:72`); `delta` in the
    energy/intensity plot comes from the velocity (`:134`).
11. `paper/plots_paper/physics_mollweide.py:7`: hard-coded path
    `/Users/dscai/src/pdfcrop/pdfcrop.pl`.
12. `.gitignore` excludes `*.txt`, `*.json` and `*npy`, so the data the
    README places in `paper/saved_results` is not in the repository; only
    the PNG files are.
13. `README.md`: stale references (`auxiliars/get_input_channels.m`, line
    131; a broken import line, 140).
14. `optimization.py` saves under a `saved_results/` folder relative to the
    current directory.

## 5. Test coverage

The 37 tests cover the Ambisonics encoder (orders 4 and 5 by length only),
the VBAP encoders, the decoder matrices and energy, intensity, pressure and
velocity. Nothing covers the optimisation, the cost function, the system
set-up, the left-right pairs, the clouds, the input channels, the logs or
the plots.

## 6. Not checked

1. The scripts in `paper/plots_paper/` were not run (they need LaTeX, R and
   `signal_data.txt`).
2. The plots of example 4 were not produced, because of the crash.
3. The crash of example 4 was not tested with other cartopy versions.
