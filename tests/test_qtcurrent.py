"""Test the qmix.qtcurrent module.

This is the module that calculates the quasiparticle tunneling currents.

This is the most difficult module to test because there are no "known" values
to compare against.

"""

import os
import warnings

import pytest
import numpy as np
from scipy.special import jv

import qmix
from qmix.qtcurrent import qtcurrent, interpolate_respfn, calculate_phase_factor_coeff, suggest_num_b, qtcurrent_derivatives
from qmix.qtcurrent import FourierResp, NumBWarning, _candidate_tuples, _matching_tuples
from qmix.circuit import EmbeddingCircuit


RESP = qmix.respfn.RespFnPolynomial(50)  # response function for testing
VBIAS = np.linspace(0, 2, 101)           # bias voltage for testing


def test_compare_qtcurrent_to_tucker_theory():
    """This test will compare the quasiparticle tunneling currents that are
    calculated by qmix.qtcurrent to results calculated from Tucker theory 
    (Tucker & Feldman, 1985). Tucker theory uses much simpler equations to 
    calculate the tunneling currents, so it is easier to be sure that the 
    Tucker functions are working properly. The functions that are used 
    calculate the currents from Tucker theory are found at the bottom of this 
    file.

    Note: The Tucker theory functions that are included within this file only 
    work for a single tone/single harmonic simulation."""

    # Build embedding circuit
    cct = EmbeddingCircuit(1, 1, vb_min=0, vb_npts=101)
    freq = 0.33
    cct.freq[1] = freq

    # Set voltage across junction to Vph * 0.8
    alpha = 0.8
    vj = cct.initialize_vj()
    vj[1, 1, :] = cct.freq[1] * alpha

    # Calculate QTC using QMix
    idc_qmix = qtcurrent(vj, cct, RESP, 0.)  # DC
    iac_qmix = qtcurrent(vj, cct, RESP, cct.freq[1])  # AC

    # Calculate QTC using Tucker theory
    idc_tucker = _tucker_dc_current(VBIAS, RESP, alpha, freq)  # DC
    iac_tucker = _tucker_ac_current(VBIAS, RESP, alpha, freq)  # AC

    # Compare methods
    np.testing.assert_almost_equal(idc_qmix, idc_tucker, decimal=15)
    np.testing.assert_almost_equal(iac_qmix, iac_tucker, decimal=15)

    # Note: All arrays in my software use data type 'complex128'. This gives
    # 64 bits to the floating point real number and 64 bits to the floating 
    # point imaginary number. Each floating point number then gets:
    #    - 1 sign bit
    #    - 11 exponent bits 
    #    - 52 mantissa bits
    # 52 mantissa bits gives roughly 15-17 significant figure accuracy in 
    # decimal notation. Therefore, if the average absolute error is on the 
    # order of 1e-15 to 1e-17, the comparison should be considered a success.


def test_effect_of_adding_more_tones():
    """This function simulates the QTCs using a 1 tone/1 harmonic simulation. 
    Then, more and more tones are added except only the first tone is
    ever excited. This should result in the same tunnelling currents being
    calculated in each simulation.

    Note: The summation order differs with the number of tones, so the
    results are compared to within rounding error."""

    num_b = (9, 2, 2, 2, 2)

    alpha1 = 0.8  # drive level, tone 1
    freq1 = 0.33  # frequency, tone 1

    # Setup 1st tone for comparison ------------------------------------------

    num_f = 1
    num_p = 1
    cct1 = EmbeddingCircuit(num_f, num_p)

    cct1.freq[1] = freq1
    vj = cct1.initialize_vj()
    vj[1, 1, :] = cct1.freq[1] * alpha1

    i1 = qtcurrent(vj, cct1, RESP, cct1.freq, num_b)
    idc1 = np.real(i1[0, :])
    iac1 = i1[1, :]

    # 2 tones ----------------------------------------------------------------

    num_f = 2
    cct = EmbeddingCircuit(num_f, num_p)

    cct.freq[1] = cct1.freq[1]
    cct.freq[2] = cct1.freq[1] + 0.05
    vj = cct.initialize_vj()
    vj[1, 1, :] = cct1.freq[1] * alpha1

    i2 = qtcurrent(vj, cct, RESP, cct.freq, num_b)
    idc2 = np.real(i2[0, :])
    iac2 = i2[1, :]

    # 3 tones ----------------------------------------------------------------

    num_f = 3
    cct = EmbeddingCircuit(num_f, num_p)

    cct.freq[1] = cct1.freq[1]
    cct.freq[2] = cct1.freq[1] + 0.05
    cct.freq[3] = cct1.freq[1] + 0.10
    vj = cct.initialize_vj()
    vj[1, 1, :] = cct1.freq[1] * alpha1

    i3 = qtcurrent(vj, cct, RESP, cct.freq, num_b)
    idc3 = np.real(i3[0, :])
    iac3 = i3[1, :]

    # 4 tones ----------------------------------------------------------------

    num_f = 4
    cct = EmbeddingCircuit(num_f, num_p)

    cct.freq[1] = cct1.freq[1]
    cct.freq[2] = cct1.freq[1] + 0.05
    cct.freq[3] = cct1.freq[1] + 0.10
    cct.freq[4] = cct1.freq[1] + 0.15

    vj = cct.initialize_vj()
    vj[1, 1, :] = cct.freq[1] * alpha1

    i4 = qtcurrent(vj, cct, RESP, cct.freq, num_b)
    idc4 = np.real(i4[0, :])
    iac4 = i4[1, :]

    # 5 tones ----------------------------------------------------------------

    num_f = 5
    cct = EmbeddingCircuit(num_f, num_p)

    cct.freq[1] = cct1.freq[1]
    cct.freq[2] = cct1.freq[1] + 0.05
    cct.freq[3] = cct1.freq[1] + 0.10
    cct.freq[4] = cct1.freq[1] + 0.15
    cct.freq[5] = cct1.freq[1] + 0.20

    vj = cct.initialize_vj()
    vj[1, 1, :] = cct.freq[1] * alpha1

    i5 = qtcurrent(vj, cct, RESP, cct.freq, num_b)
    idc5 = np.real(i5[0, :])
    iac5 = i5[1, :]

    # Compare results --------------------------------------------------------

    # Compare methods
    # dc
    np.testing.assert_allclose(idc2, idc1, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(idc3, idc1, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(idc4, idc1, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(idc5, idc1, rtol=1e-13, atol=1e-16)
    # ac
    np.testing.assert_allclose(iac2, iac1, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(iac3, iac1, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(iac4, iac1, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(iac5, iac1, rtol=1e-13, atol=1e-16)
    # ensure all other tones are zero
    np.testing.assert_equal(i2[2, :], np.zeros_like(i2[2, :]))
    np.testing.assert_equal(i3[2, :], np.zeros_like(i3[2, :]))
    np.testing.assert_equal(i3[3, :], np.zeros_like(i3[3, :]))
    np.testing.assert_equal(i4[2, :], np.zeros_like(i4[2, :]))
    np.testing.assert_equal(i4[3, :], np.zeros_like(i4[3, :]))
    np.testing.assert_equal(i4[4, :], np.zeros_like(i4[4, :]))
    np.testing.assert_equal(i5[2:, :], np.zeros_like(i5[2:, :]))


def test_effect_of_adding_more_harmonics():
    """This test calculates the QTCs using a 1 tone/1 harmonic simulation. 
    Then, more and more harmonics are added except only the first 
    harmonic is ever excited. This should result in the same tunnelling
    currents being calculated in each simulation."""

    num_b = 9

    alpha1 = 0.8  # drive level, harmonic 1
    freq1 = 0.33   # frequency, harmonic 1

    # Setup 1st tone for comparison ------------------------------------------

    num_f = 1
    num_p = 1
    cct1 = EmbeddingCircuit(num_f, num_p)

    cct1.freq[1] = freq1
    vj = cct1.initialize_vj()
    vj[1, 1, :] = cct1.freq[1] * alpha1

    freq_list = [0, freq1]
    i1 = qtcurrent(vj, cct1, RESP, freq_list, num_b)
    idc1 = i1[0, :].real

    # 2 harmonics ------------------------------------------------------------

    num_p = 2
    cct = EmbeddingCircuit(num_f, num_p)

    cct.freq[1] = cct1.freq[1]
    vj = cct.initialize_vj()
    vj[1, 1, :] = cct1.freq[1] * alpha1

    freq_list = [0, freq1, freq1*2]
    i2 = qtcurrent(vj, cct, RESP, freq_list, num_b)
    idc2 = i2[0, :].real

    # 3 harmonics ------------------------------------------------------------

    num_p = 3
    cct = EmbeddingCircuit(num_f, num_p)

    cct.freq[1] = cct1.freq[1]
    vj = cct.initialize_vj()
    vj[1, 1, :] = cct1.freq[1] * alpha1

    freq_list = [0, freq1, freq1*2, freq1*3]
    i3 = qtcurrent(vj, cct, RESP, freq_list, num_b)
    idc3 = i3[0, :].real

    # 4 harmonics ------------------------------------------------------------

    num_p = 4
    cct = EmbeddingCircuit(num_f, num_p)

    cct.freq[1] = cct1.freq[1]
    vj = cct.initialize_vj()
    vj[1, 1, :] = cct1.freq[1] * alpha1

    freq_list = [0, freq1, freq1*2, freq1*3, freq1*4]
    i4 = qtcurrent(vj, cct, RESP, freq_list, num_b)
    idc4 = i4[0, :].real

    # Compare results --------------------------------------------------------

    # Compare methods
    # dc
    np.testing.assert_equal(idc1, idc2)
    np.testing.assert_equal(idc1, idc3)
    np.testing.assert_equal(idc1, idc4)
    # ac at fundamental
    np.testing.assert_equal(i1[1, :], i2[1, :])
    np.testing.assert_equal(i1[1, :], i3[1, :])
    np.testing.assert_equal(i1[1, :], i4[1, :])
    # ac at 2nd harmonic
    np.testing.assert_equal(i2[2, :], i3[2, :])
    np.testing.assert_equal(i2[2, :], i4[2, :])
    # ac at 3rd harmonic
    np.testing.assert_equal(i3[3, :], i4[3, :])


def test_setting_up_simulation_using_different_harmonic():
    """Simulate the QTCs using a one tone/one harmonic simulation. Then 
    simulate the same setup using a higher-order harmonic.

    For example, simulate a signal at 200 GHz. Then simulate the 
    second-harmonic from a 100 GHz fundamental tone. Both simulations should
    provide the same result."""

    num_b = 15   # number of Bessel functions to include
    num_f = 1    # number of frequencies

    freq = 0.3    # frequency, normalized
    alpha = 0.8  # drive level

    # Basic simulation for comparison ----------------------------------------

    num_p = 1
    cct = EmbeddingCircuit(num_f, num_p)

    cct.freq[1] = freq
    vj = cct.initialize_vj()
    vj[1, 1, :] = freq * alpha

    i1 = qtcurrent(vj, cct, RESP, cct.freq, num_b)
    i1_dc = i1[0].real
    i1_ac = i1[-1]

    # Using a fundamental tone that is half the original frequency -----------

    num_p = 2
    cct = EmbeddingCircuit(num_f, num_p)
    cct.freq[1] = freq / 2.
    vj = cct.initialize_vj()
    vj[1, 2, :] = freq * alpha
    freq_list = [0, freq/2., freq]

    i2 = qtcurrent(vj, cct, RESP, freq_list, num_b*2)
    i2_dc = i2[0].real
    i2_ac = i2[-1]

    # Compare methods
    # dc
    np.testing.assert_almost_equal(i1_dc, i2_dc, decimal=15)
    # ac at fundamental
    np.testing.assert_almost_equal(i1_ac, i2_ac, decimal=15)
    # lower order harmonics should all be zero
    np.testing.assert_equal(i2[1], np.zeros_like(i2[1]))


def test_effect_of_adding_more_tones_on_if():
    """Calculate the IF signal that is generated by a simple 2 tone 
    simulation. Then, add the IF frequency to the simulation. This should not
    have any effect on the IF results."""

    alpha1 = 0.8
    freq1 = 0.3
    freq2 = 0.35
    freq_list = [0, freq1, freq2]  

    num_b = (9, 5, 5, 5)

    # 2 tones ----------------------------------------------------------------

    num_f = 2
    num_p = 1
    cct = EmbeddingCircuit(num_f, num_p)

    cct.freq[1] = freq1
    cct.freq[2] = freq2
    vj = cct.initialize_vj()
    vj[1, 1, :] = cct.freq[1] * alpha1
    vj[2, 1, :] = 1e-5

    idc2, ilo2, iif2 = qtcurrent(vj, cct, RESP, freq_list, num_b)

    # 3 tones ----------------------------------------------------------------

    num_f = 3
    cct = EmbeddingCircuit(num_f, num_p)

    cct.freq[1] = freq1
    cct.freq[2] = freq2
    cct.freq[3] = abs(freq1 - freq2)
    vj = cct.initialize_vj()
    vj[1, 1, :] = cct.freq[1] * alpha1
    vj[2, 1, :] = 1e-5

    idc3, ilo3, iif3 = qtcurrent(vj, cct, RESP, freq_list, num_b)

    # Compare results --------------------------------------------------------

    # Compare methods
    np.testing.assert_almost_equal(idc2, idc3, decimal=15)
    np.testing.assert_almost_equal(iif2.real, iif3.real, decimal=15)
    np.testing.assert_almost_equal(iif2.imag, iif3.imag, decimal=15)


def test_excite_different_tones():
    """Calculate the QTCs using a 4 tone simulation. Do this 4 times, each 
    time exciting a different tone. Each simulation should be the same."""

    # input signal properties
    vj_set = 0.25        

    # 1st tone excited
    num_f = 4
    num_p = 1
    num_b = (9, 3, 3, 3)
    cct = EmbeddingCircuit(num_f, num_p)
    cct.freq[1] = 0.3
    cct.freq[2] = 0.4
    cct.freq[3] = 0.5
    cct.freq[4] = 0.6
    vj = cct.initialize_vj()
    vj[1, 1, :] = vj_set
    idc1 = qtcurrent(vj, cct, RESP, 0, num_b)

    # 2nd tone excited
    num_f = 4
    num_p = 1
    num_b = (3, 9, 3, 3)
    cct = EmbeddingCircuit(num_f, num_p)
    cct.freq[1] = 0.4
    cct.freq[2] = 0.3
    cct.freq[3] = 0.5
    cct.freq[4] = 0.6
    vj = cct.initialize_vj()
    vj[2, 1, :] = vj_set
    idc2 = qtcurrent(vj, cct, RESP, 0, num_b)

    # 3rd tone excited
    num_f = 4
    num_p = 1
    num_b = (3, 3, 9, 3)
    cct = EmbeddingCircuit(num_f, num_p)
    cct.freq[1] = 0.5
    cct.freq[2] = 0.4
    cct.freq[3] = 0.3
    cct.freq[4] = 0.6
    vj = cct.initialize_vj()
    vj[3, 1, :] = vj_set
    idc3 = qtcurrent(vj, cct, RESP, 0, num_b)

    # 4th tone excited
    num_f = 4
    num_p = 1
    num_b = (3, 3, 3, 9)
    cct = EmbeddingCircuit(num_f, num_p)
    cct.freq[1] = 0.6
    cct.freq[2] = 0.4
    cct.freq[3] = 0.5
    cct.freq[4] = 0.3
    vj = cct.initialize_vj()
    vj[4, 1, :] = vj_set
    idc4 = qtcurrent(vj, cct, RESP, 0, num_b)

    # Compare methods
    np.testing.assert_almost_equal(idc1, idc2, decimal=15)
    np.testing.assert_almost_equal(idc1, idc3, decimal=15)
    np.testing.assert_almost_equal(idc1, idc4, decimal=15)


def test_interpolation_of_respfn():
    """The qmix.qtcurrent module contains a function that will pre-interpolate
    the response function. This speeds up the calculations. This test will 
    ensure that this function is interpolating the response function 
    correctly."""

    a, b, c, d = 4, 3, 2, 4
    num_p = 1

    # test 1 tone ------------------------------------------------------------

    num_f = 1
    cct = EmbeddingCircuit(num_f, num_p)
    cct.freq[1] = 0.30

    interp_matrix = interpolate_respfn(cct, RESP, num_b=5)
    vtest = cct.vb + a * cct.freq[1]

    np.testing.assert_equal(interp_matrix[a, :], RESP(vtest))

    # test 2 tones -----------------------------------------------------------

    num_f = 2
    cct = EmbeddingCircuit(num_f, num_p)
    cct.freq[1] = 0.30
    cct.freq[2] = 0.35

    interp_matrix = interpolate_respfn(cct, RESP, num_b=5)
    vtest = cct.vb + a * cct.freq[1] + b * cct.freq[2]

    np.testing.assert_equal(interp_matrix[a, b, :], RESP(vtest))

    # test 3 tones -----------------------------------------------------------

    num_f = 3
    num_p = 2
    cct = EmbeddingCircuit(num_f, num_p)
    cct.freq[1] = 0.30
    cct.freq[2] = 0.35
    cct.freq[3] = 0.40

    interp_matrix = interpolate_respfn(cct, RESP, num_b=5)
    vtest = cct.vb + a * cct.freq[1] + b * cct.freq[2] + c * cct.freq[3]

    np.testing.assert_equal(interp_matrix[a, b, c, :], RESP(vtest))

    # test 4 tones -----------------------------------------------------------

    num_f = 4
    num_p = 2
    cct = EmbeddingCircuit(num_f, num_p)
    cct.freq[1] = 0.30
    cct.freq[2] = 0.35
    cct.freq[3] = 0.40
    cct.freq[4] = 0.45

    interp_matrix = interpolate_respfn(cct, RESP, num_b=5)
    vtest = cct.vb + a * cct.freq[1] + b * cct.freq[2] + c * cct.freq[3] + d * cct.freq[4]

    np.testing.assert_equal(interp_matrix[a, b, c, d, :], RESP(vtest))

    # test 5 tones -----------------------------------------------------------

    num_f = 5
    num_p = 2
    cct = EmbeddingCircuit(num_f, num_p)
    cct.freq[1] = 0.30
    cct.freq[2] = 0.35
    cct.freq[3] = 0.40
    cct.freq[4] = 0.45
    cct.freq[5] = 0.50
    e = -1

    interp_matrix = interpolate_respfn(cct, RESP, num_b=4)
    vtest = cct.vb + a * cct.freq[1] + b * cct.freq[2] + c * cct.freq[3] + d * cct.freq[4] + e * cct.freq[5]

    np.testing.assert_equal(interp_matrix[a, b, c, d, e, :], RESP(vtest))

    # method='fourier' returns a Fourier representation instead -------------

    fresp = interpolate_respfn(cct, RESP, num_b=4, method='fourier', num_modes=2000)
    assert isinstance(fresp, FourierResp)
    with pytest.raises(AssertionError):
        _ = interpolate_respfn(cct, RESP, num_b=4, method='not-a-method')



def _multitone_setup(freqs, amps, num_p=1, npts=101):
    """Embedding circuit + bias-dependent, complex junction voltage."""

    cct = EmbeddingCircuit(len(freqs), num_p, vb_npts=npts)
    vj = cct.initialize_vj()
    for f, (freq, amp) in enumerate(zip(freqs, amps), 1):
        cct.freq[f] = freq
        for p in range(1, num_p + 1):
            vj[f, p, :] = amp / p * (1 + 0.3 * np.sin(3 * cct.vb + f)) * np.exp(1j * (0.7 * f + 0.2 * p))

    return cct, vj


def _rel_error(i_test, i_ref):
    """Largest relative error, per output frequency."""

    return (np.abs(i_test - i_ref).max(axis=1) / np.abs(i_ref).max(axis=1)).max()


def test_five_tones_with_all_tones_excited():
    """Add a 5th tone to a 4 tone simulation. With the 5th tone unexcited,
    the currents must not change (the general kernel handles any number of
    tones); with it excited, the direct and Fourier-shift methods must
    agree."""

    freqs = [0.30, 0.33, 0.27, 0.03]
    amps = [0.3, 0.1, 0.1, 0.02]
    num_b = (6, 3, 3, 3, 3)
    freq_list = [0., 0.30, 0.33, 0.03]

    cct4, vj4 = _multitone_setup(freqs, amps)
    i4 = qtcurrent(vj4, cct4, RESP, freq_list, num_b, verbose=False)

    # 5th tone unexcited
    cct5, vj5 = _multitone_setup(freqs + [0.07], amps + [0.])
    i5 = qtcurrent(vj5, cct5, RESP, freq_list, num_b, verbose=False)
    np.testing.assert_allclose(i5, i4, rtol=1e-13, atol=1e-16)

    # 5th tone excited: direct vs Fourier-shift (these agree for any set of
    # mixing products; a looser mixing_tol keeps the test fast, since all 5
    # tones are commensurate and the default includes ~160 per output)
    cct5, vj5 = _multitone_setup(freqs + [0.07], amps + [0.03])
    i5_direct = qtcurrent(vj5, cct5, RESP, freq_list, num_b, verbose=False, method='direct', mixing_tol=1e-3)
    i5_fourier = qtcurrent(vj5, cct5, RESP, freq_list, num_b, verbose=False, method='fourier', mixing_tol=1e-3)
    assert _rel_error(i5_fourier, i5_direct) < 1e-5
    # and the 5th tone changes the result
    assert _rel_error(i5_direct, i4) > 1e-3


def test_fourier_shift_method():
    """Compare the Fourier-shift method to the direct summation. The
    agreement is limited by the smoothness of the response function splines
    (cubic by default); quintic splines converge much faster."""

    freqs = [0.30, 0.33, 0.03]
    amps = [0.3, 0.1, 0.02]
    num_b = (8, 4, 4)
    freq_list = [0., 0.30, 0.33, 0.03, 0.63]
    cct, vj = _multitone_setup(freqs, amps, num_p=2)

    # Cubic splines (default)
    i_direct = qtcurrent(vj, cct, RESP, freq_list, num_b, verbose=False, method='direct')
    i_fourier = qtcurrent(vj, cct, RESP, freq_list, num_b, verbose=False, method='fourier')
    assert _rel_error(i_fourier, i_direct) < 1e-5

    # Quintic splines
    resp5 = qmix.respfn.RespFnPolynomial(50, verbose=False, spline_order=5)
    i_direct = qtcurrent(vj, cct, resp5, freq_list, num_b, verbose=False, method='direct')
    i_fourier = qtcurrent(vj, cct, resp5, freq_list, num_b, verbose=False, method='fourier')
    assert _rel_error(i_fourier, i_direct) < 1e-7

    # Pre-computed Fourier representation gives the same result
    fresp = interpolate_respfn(cct, resp5, num_b, method='fourier')
    assert isinstance(fresp, FourierResp)
    i_pre = qtcurrent(vj, cct, resp5, freq_list, num_b, verbose=False, resp_matrix=fresp)
    np.testing.assert_equal(i_pre, i_fourier)

    # The represented response function matches the original within the
    # window (the bias voltages +/- the reach of the summation indices)
    vtest = np.linspace(cct.vb.min() - 1., cct.vb.max() + 1., 1001)
    assert np.abs(fresp.resp(vtest) - resp5(vtest)).max() < 1e-8

    # method='auto' switches to the Fourier-shift method above the memory
    # budget for the response function matrix
    max_bytes = qmix.qtcurrent.MAX_RESP_MATRIX_BYTES
    try:
        qmix.qtcurrent.MAX_RESP_MATRIX_BYTES = 0
        assert isinstance(interpolate_respfn(cct, resp5, num_b), FourierResp)
        i_auto = qtcurrent(vj, cct, resp5, freq_list, num_b, verbose=False)
        np.testing.assert_equal(i_auto, i_fourier)
    finally:
        qmix.qtcurrent.MAX_RESP_MATRIX_BYTES = max_bytes
    assert isinstance(interpolate_respfn(cct, resp5, num_b), np.ndarray)


def test_phase_factor_coefficients():
    """This test will generate the phase factor coefficients (see Eqns. 5.7
    5.12 in Kittara's thesis) once using the calculate_phase_factor_coeff()
    function from the qmix.qtcurrent module, and once using the
    _calculate_phase_factor_coeff() function found at the bottom of this file.

    The code found in the _calculate_phase_factor_coeff() function was taken
    from an old version of the QMix code. It is much simpler than the current
    version because it hasn't been optimized. It is relatively easy to ensure
    that this code is correct. In this way, we can use it to validate the
    optimized code."""

    # Generate dummy input values
    num_f = 4   # Number of tones
    num_p = 2   # Number of harmonics
    num_b = 15  # Number of Bessel functions

    cct = EmbeddingCircuit(num_f, num_p)
    cct.freq[1] = 0.30  # LO
    cct.freq[2] = 0.33  # USB
    cct.freq[3] = 0.27  # LSB
    cct.freq[4] = 0.03  # IF

    vj = cct.initialize_vj()
    vj[1, 1, :] = 0.30 * np.exp(1j * 2.0)
    vj[2, 1, :] = 0.10 * np.exp(1j * 1.5)
    vj[3, 1, :] = 0.10 * np.exp(1j * -0.3)
    vj[4, 1, :] = 0.00 * np.exp(1j * 1.0)
    vj[1, 2, :] = 0.03 * np.exp(1j * 0.2)
    vj[2, 2, :] = 0.01 * np.exp(1j * -1.7)
    vj[3, 2, :] = 0.01 * np.exp(1j * -0.2)
    vj[4, 2, :] = 0.00 * np.exp(1j * -1.5)

    ckh_known = _calculate_phase_factor_coeff(vj, cct.freq, num_f, num_p, num_b)

    ckh_qmix = calculate_phase_factor_coeff(vj, cct.freq, num_f, num_p, num_b)

    np.testing.assert_almost_equal(ckh_qmix, ckh_known, decimal=12)


def test_suggest_num_b():
    """For one tone and one harmonic, the phase factor coefficients are
    Bessel functions of the drive level (alpha), so the suggested num_b should
    be the largest order with |J_n(alpha)| >= tol. Then check that the
    suggested num_b gives the same tunneling currents as a large num_b."""

    alpha = np.array([0.1, 1.5, 3.0])  # drive level at each bias voltage
    freq = 0.3
    cct = EmbeddingCircuit(1, 1, vb_npts=3)
    cct.freq[1] = freq
    vj = cct.initialize_vj()
    vj[1, 1, :] = alpha * freq * np.exp(1j * 0.4)

    for tol in [1e-3, 1e-5, 1e-8]:
        num_b_known = max(n for n in range(40) if np.abs(jv(n, alpha)).max() >= tol)
        assert suggest_num_b(vj, cct, tol=tol) == (num_b_known,)

    # Multi-tone: weakly driven tones need fewer terms
    cct = EmbeddingCircuit(3, 1, vb_min=0, vb_max=2, vb_npts=101)
    cct.freq[1] = 0.30
    cct.freq[2] = 0.33
    cct.freq[3] = 0.27
    vj = cct.initialize_vj()
    vj[1, 1, :] = 0.30 * np.exp(1j * 2.0)
    vj[2, 1, :] = 0.03 * np.exp(1j * 1.5)
    vj[3, 1, :] = 0.03 * np.exp(1j * -0.3)
    num_b = suggest_num_b(vj, cct, tol=1e-6)
    assert num_b[1] < num_b[0] and num_b[2] < num_b[0]
    freq_list = [0, cct.freq[1], cct.freq[2], cct.freq[3]]
    current_suggested = qtcurrent(vj, cct, RESP, freq_list, num_b=num_b, verbose=False)
    current_large = qtcurrent(vj, cct, RESP, freq_list, num_b=(15, 15, 15), verbose=False)
    np.testing.assert_allclose(current_suggested, current_large, atol=1e-5)

# Tucker theory --------------------------------------------------------------
# These functions will calculate the QTCs using the equations found in: 
#    J. R. Tucker and M. J. Feldman, "Quantum detection at millimeter 
#    wavelengths," Reviews of Modern Physics, vol. 57, no. 4, pp. 1055-1113, 
#    Oct. 1985.

def _tucker_dc_current(voltage, resp, alpha, v_ph, num_b=20):
    """Calculate the DC tunneling current for a single tone/harmonic using
    Tucker theory. This gives the pumped I-V curve. This is equation 3.3 in 
    Tucker's 1985 paper.

    Args:
        voltage: normalized bias voltage
        resp: response function, instance of qmix.respfn.RespFn class
        alpha: junction drive level
        v_ph: equivalent frequency
        num_b: number of Bessel functions to include

    Returns:
        DC tunneling current

    """

    i_dc = np.zeros(len(voltage), dtype=float)
    for n in range(-num_b, num_b + 1):
        i_dc += jv(n, alpha)**2 * np.imag(resp(voltage + n * v_ph))

    return i_dc


def _tucker_ac_current(voltage, resp, alpha, v_ph, num_b=20):
    """Calculate the AC tunneling current for a single tone/harmonic using
    Tucker theory.

    Args:
        voltage: normalized bias voltage
        resp: response function, instance of qmix.respfn.RespFn class
        alpha: junction drive level
        v_ph: frequency
        num_b: truncate the bessel functions at this order

    Returns:
        AC tunneling current

    """

    i_ac = np.zeros(len(voltage), dtype=complex)
    for n in range(-num_b, num_b + 1):

        # Real component
        i_ac += (jv(n, alpha) * (jv(n - 1, alpha) + jv(n + 1, alpha)) *
                 resp.idc(voltage + n * v_ph))

        # Imaginary component
        i_ac += (1j * jv(n, alpha) * (jv(n - 1, alpha) - jv(n + 1, alpha)) *
                 resp.ikk(voltage + n * v_ph))

    return i_ac


# Phase factor coefficients --------------------------------------------------
# These functions will calculate the phase factor coefficients (Eqns. 5.7 and
# 5.12 in Kittara's thesis). In QMix, this is performed by the
# qmix.qtcurrent.calculate_phase_factor_coeff() function. The code below was
# taken from an old version that worked. I use it now to generate known good
# values. That way, I can optimize the function in QMix and know that it still
# produces good values.

def _calculate_phase_factor_coeff(vj, freq, num_f, num_p, num_b):
    """Calculate the convolution coefficients for each tone.

    This code was taken from qmix.qtcurrent.calculate_phase_factor_coeff()

    I have since optimized qmix.qtcurrent._convolution_coefficient(), so this
    code here is to ensure that the new optimized function still returns the
    same results.

    Args:
        vj (ndarray): Voltage across the SIS junction
        freq (ndarray): Photon voltages
        num_f (int): Number of non-harmonically related frequencies
        num_p (int): Number of harmonics
        num_b (int): Number of Bessel functions

    Returns:
        ndarray: Coefficients

    """

    # Number of bias voltage points
    npts = len(vj[0, 0, :])

    # Number of Bessel functions to include
    if isinstance(num_b, int):
        num_b = tuple([num_b] * num_f)

    # Junction drive level:
    # alpha[f, p, i] in R^(num_f+1)(num_p+1)(npts)
    alpha = np.zeros_like(vj, dtype=float)
    for f in range(1, num_f + 1):
        for H in range(1, num_p + 1):
            alpha[f, H, :] = np.abs(vj[f, H, :]) / (H * freq[f])

    # Junction voltage phase:
    # phi[f, p, i] in R^(num_f+1)(num_p+1)(npts)
    phi = np.angle(vj)  # in radians

    # Complex coefficients from the Jacobi-Anger equality:
    # anp[f, p, n, i] in C^(num_f+1)(num_p+1)(num_b*2+1)(npts)
    # Equation 5.7 in Kittara's thesis
    anp = np.zeros((num_f + 1, num_p + 1, max(num_b) * 2 + 1, npts), dtype=complex)
    for f in range(1, num_f + 1):
        for H in range(1, num_p + 1):
            for n in range(-num_b[f - 1], num_b[f - 1] + 1):
                anp[f, H, n] = jv(n, alpha[f, H]) * np.exp(-1j * n * phi[f, H])

    # Phase factor coefficients:
    # cc[f, k, i] in C^(num_f+1)(num_b*2+1)(npts)
    # Eqn. 5.12 in Kittara's thesis
    _, num_p, num_b, _ = anp.shape
    num_p -= 1  # number of harmonics
    num_b = (num_b - 1) // 2  # number of bessel functions
    ckh_last = anp[:, 1, :, :]
    if num_p != 1:
        for H in range(2, num_p + 1):
            ckh_next = np.zeros_like(ckh_last)
            for k in range(-num_b, num_b + 1):
                for m in range(-num_b, num_b + 1):
                    idx = k - H * m
                    if -num_b <= idx <= num_b:
                        ckh_next[1:, k] += ckh_last[1:, idx] * anp[1:, H, m]
            ckh_last = ckh_next

    # # DEBUG
    # import matplotlib.pyplot as plt
    # plt.figure()
    # for f in range(1, num_f+1):
    #     # plt.stem(freq[f]*np.arange(-num_b, num_b+1), np.abs(cc_out[f, :, 70]))
    #     plt.stem(np.abs(cc_out[f, :, 70]))
    # plt.show()

    return ckh_last


def test_warning_num_b_too_small():
    """qtcurrent warns if num_b truncates the phase factor coefficients of a
    tone (drive level alpha = 3.3 here) by more than NUM_B_TOL."""

    cct = EmbeddingCircuit(1, 1, vb_npts=11)
    cct.freq[1] = 0.3
    vj = cct.initialize_vj()
    vj[1, 1] = 1.
    with pytest.warns(NumBWarning, match="num_b = 3 is too small for tone 1"):
        qtcurrent(vj, cct, RESP, 0., num_b=3, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        qtcurrent(vj, cct, RESP, 0., num_b=12, verbose=False)


def test_warning_beyond_respfn_range():
    """Warn if the response function is needed beyond the voltage range over
    which it is defined (|v| <= 35 here), where it is extrapolated."""

    cct = EmbeddingCircuit(1, 1, vb_npts=11)
    cct.freq[1] = 0.6
    assert RESP.v_max == 35

    # Within range: 2 + 50 * 0.6 = 32
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        interpolate_respfn(cct, RESP, 50)

    # Beyond range: 2 + 60 * 0.6 = 38
    with pytest.warns(UserWarning, match='only defined for'):
        interpolate_respfn(cct, RESP, 60)

    # The ideal (unsmeared) response function is analytic: no limit
    resp_perfect = qmix.respfn.RespFnPerfect(verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        interpolate_respfn(cct, resp_perfect, 60)


def test_candidate_mixing_products():
    """_candidate_tuples (meet in the middle) finds exactly the combinations
    with |a_f| <= 2 * num_b_f, not all |a_f| <= num_p, that land on the
    output frequency (checked by brute force)."""

    import itertools

    for freqs, num_b, num_p in (([0.30, 0.33, 0.27, 0.03], (4, 2, 2, 2), 1),
                                ([0.30, 0.33, 0.03], (5, 3, 3), 2),
                                ([0.2312, 0.2531, 0.0219], (6, 3, 3), 1),
                                ([0.30, 0.33, 0.27, 0.03, 0.07], (3, 2, 2, 1, 1), 1)):
        freqs = tuple(freqs)
        for freq_out in [0.] + list(freqs) + [2 * freqs[0]]:
            freq_out = round(freq_out, 4)
            found = set(map(tuple, _candidate_tuples(freq_out, freqs, num_b, num_p)))
            expected = set()
            for a_tuple in itertools.product(*[range(-2 * nb, 2 * nb + 1) for nb in num_b]):
                if all(abs(a) <= num_p for a in a_tuple):
                    continue
                if round(sum(a * f for a, f in zip(a_tuple, freqs)), 4) == freq_out:
                    expected.add(a_tuple)
            assert found == expected


def test_mixing_products():
    """With commensurate tones (LO, USB, LSB), combinations with |a_f| > num_p
    can land on an output frequency, e.g. 2 * LO - LSB = USB. These are now
    included (mixing_tol); mixing_tol=np.inf gives the old result, which
    only includes |a_f| <= num_p and differs by ~1e-2 here."""

    freqs = [0.30, 0.33, 0.27]
    amps = [0.3, 0.1, 0.1]
    num_b = (10, 5, 5)
    freq_list = [0., 0.30, 0.33, 0.27]
    cct, vj = _multitone_setup(freqs, amps)

    # The combination 2 * LO - LSB is a candidate for the USB
    assert (2, 0, -1) in set(map(tuple, _candidate_tuples(0.33, tuple(freqs), num_b, 1)))
    assert (2, 0, -1) not in _matching_tuples(0.33, cct.freq, 3, 1)

    i_all = qtcurrent(vj, cct, RESP, freq_list, num_b, verbose=False, mixing_tol=0.)  # every candidate
    i_default = qtcurrent(vj, cct, RESP, freq_list, num_b, verbose=False)
    i_old = qtcurrent(vj, cct, RESP, freq_list, num_b, verbose=False, mixing_tol=np.inf)

    assert np.abs(i_default - i_all).max() < 1e-7
    assert np.abs(i_old - i_all).max() > 1e-3

    # mixing_tol=np.inf: only |a_f| <= num_p, i.e., the sum over _matching_tuples
    from qmix.qtcurrent import _current_coeff, _unpack_num_b
    ccc = calculate_phase_factor_coeff(vj, cct.freq, 3, 1, num_b)
    resp_matrix = interpolate_respfn(cct, RESP, num_b)
    for i, freq_out in enumerate(freq_list):
        expected = sum(_current_coeff(a, ccc, resp_matrix, _unpack_num_b(num_b, 3))
                       for a in _matching_tuples(freq_out, cct.freq, 3, 1))
        np.testing.assert_array_equal(i_old[i], expected)


def test_qtcurrent_multi_junction():
    """Several junctions: one current per junction (junction axis first),
    scaled by the relative area, with one response function per junction
    if given; interpolate_respfn shares the matrix between identical
    junctions; suggest_num_b takes the largest limits."""

    from qmix.circuit import MultiJunctionCircuit

    resp2 = qmix.respfn.RespFnPolynomial(30, verbose=False)
    cct = MultiJunctionCircuit(3, 2, 1, vb_npts=41)
    cct.vb = [np.linspace(0, 2, 41), np.linspace(0, 2, 41), np.linspace(0, 1, 41)]
    cct.freq[1:] = 0.3, 0.35
    cct.area[:] = 1., 2., 0.5
    vj = cct.initialize_vj()
    vj[:, 1, 1] = np.array([0.3, 0.2, 0.4])[:, None]
    vj[:, 2, 1] = np.array([0.01, 0.1, 0.02])[:, None]
    freq_list = [0, 0.3, 0.35, 0.05]
    resp = [RESP, RESP, resp2]

    rm = interpolate_respfn(cct, resp, (8, 6))
    assert rm[0] is rm[1] and rm[2] is not rm[0]
    current = qtcurrent(vj, cct, resp, freq_list, (8, 6), verbose=False)
    assert current.shape == (3, 4, 41)
    np.testing.assert_equal(qtcurrent(vj, cct, resp, freq_list, (8, 6), verbose=False, resp_matrix=rm), current)
    for j in range(3):
        single = qtcurrent(vj[j], cct.junction(j), resp[j], freq_list, (8, 6), verbose=False)
        np.testing.assert_allclose(current[j], cct.area[j] * single, rtol=1e-14)

    # One response function for all junctions; DC current only
    idc = qtcurrent(vj, cct, RESP, 0., (8, 6), verbose=False)
    assert idc.shape == (3, 41) and np.isrealobj(idc)

    with pytest.raises(AssertionError):
        qtcurrent(vj, cct, [RESP, RESP], freq_list, (8, 6), verbose=False)
    with pytest.raises(AssertionError):
        qtcurrent(vj[0], cct, RESP, freq_list, (8, 6), verbose=False)

    nb = suggest_num_b(vj, cct)
    nb_j = [suggest_num_b(vj[j], cct.junction(j)) for j in range(3)]
    assert nb == tuple(max(b[f] for b in nb_j) for f in range(2))
    assert all(isinstance(b, int) for b in nb)


@pytest.mark.parametrize('num_f, num_p, method', [(1, 1, 'direct'), (1, 3, 'direct'), (3, 2, 'direct'),
                                                  (3, 2, 'fourier')])
def test_qtcurrent_derivatives(num_f, num_p, method):
    """The analytic derivatives of the current with respect to the real and
    imaginary parts of the junction voltage match central differences (for
    one harmonic, the difference, ~1e-9, is the error of the central
    differences; with harmonics, the analytic derivatives use the phase
    factor coefficients without the truncation of their convolution, so
    num_b must be large enough for the two to agree)."""

    npts = 21
    cct = EmbeddingCircuit(num_f, num_p, vb_npts=npts)
    rng = np.random.default_rng(1)
    vj = np.zeros((num_f + 1, num_p + 1, npts), dtype=complex)
    for f, (freq, amp) in enumerate(zip([0.3, 0.33, 0.05], [0.3, 0.03, 0.02]), 1):
        if f > num_f:
            break
        cct.freq[f] = freq
        for p in range(1, num_p + 1):
            vj[f, p] = amp / p * (rng.normal(size=npts) + 1j * rng.normal(size=npts) + 1)
    nb = (16, 10, 10)[:num_f]
    freq_list = [0.] + [p * cct.freq[f] for f in range(1, num_f + 1) for p in range(1, num_p + 1)]
    rm = interpolate_respfn(cct, RESP, nb, method=method)

    d = qtcurrent_derivatives(vj, cct, RESP, freq_list, nb, resp_matrix=rm)
    assert d.shape == (len(freq_list), num_f + 1, num_p + 1, 2, npts)
    step = 1e-5
    for f in range(1, num_f + 1):
        for p in range(1, num_p + 1):
            for c, unit in enumerate((1., 1j)):
                vj_p, vj_m = vj.copy(), vj.copy()
                vj_p[f, p] += unit * step
                vj_m[f, p] -= unit * step
                fd = (qtcurrent(vj_p, cct, RESP, freq_list, nb, verbose=False, resp_matrix=rm) -
                      qtcurrent(vj_m, cct, RESP, freq_list, nb, verbose=False, resp_matrix=rm)) / (2 * step)
                np.testing.assert_allclose(d[:, f, p, c], fd, rtol=0, atol=1e-7 if num_p == 1 else 1e-6)

    # Default resp_matrix, and one output frequency
    d_1 = qtcurrent_derivatives(vj, cct, RESP, cct.freq[1], nb, method=method)
    np.testing.assert_allclose(d_1[0], d[1], rtol=0, atol=1e-12 if method == 'direct' else 1e-7)


@pytest.mark.parametrize('num_p, method', [(1, 'direct'), (2, 'direct'), (1, 'fourier')])
def test_dc_current_commensurate_tones(num_p, method):
    """With commensurate tones, a tuple a and its negative -a both land on DC,
    and Eqn. 5.36 for a already contains -a, so each pair must be counted
    once. Three tones at 15, 16 and 17 times f0 are one tone at f0 with
    harmonics 15, 16 and 17 (and 30, 32, 34), so the DC currents must agree
    (they differed by the sum of the a != 0 terms, ~7e-3 here, before the
    fix). The DC current and its derivatives must also be real."""

    npts, f0, n = 11, 0.02, (15, 16, 17)
    v1, v2 = (0.20, 0.15j, 0.1), (0.05, 0.04 - 0.02j, 0.03j)
    cct3 = EmbeddingCircuit(3, num_p, vb_min=0.3, vb_max=1.1, vb_npts=npts)
    cct1 = EmbeddingCircuit(1, 34, vb_min=0.3, vb_max=1.1, vb_npts=npts)
    cct1.freq[1] = f0
    vj3, vj1 = cct3.initialize_vj(), cct1.initialize_vj()
    for f in range(3):
        cct3.freq[f + 1] = n[f] * f0
        vj3[f + 1, 1], vj1[1, n[f]] = v1[f], v1[f]
        if num_p == 2:
            vj3[f + 1, 2], vj1[1, 2 * n[f]] = v2[f], v2[f]

    idc3 = qtcurrent(vj3, cct3, RESP, [0.], num_b=10, method=method, verbose=False)[0]
    idc1 = qtcurrent(vj1, cct1, RESP, 0., num_b=300, verbose=False)
    atol = 1e-7 if method == 'direct' else 1e-6  # Fourier: spline accuracy
    np.testing.assert_allclose(idc3.real, idc1, rtol=0, atol=atol)
    np.testing.assert_equal(idc3.imag, 0.)

    if num_p == 1 and method == 'direct':
        d = qtcurrent_derivatives(vj3, cct3, RESP, [0.], 10)
        np.testing.assert_equal(d.imag, 0.)
        step = 1e-6
        for f in (1, 2):
            vj_p, vj_m = vj3.copy(), vj3.copy()
            vj_p[f, 1] += step
            vj_m[f, 1] -= step
            fd = (qtcurrent(vj_p, cct3, RESP, 0., 10, verbose=False) -
                  qtcurrent(vj_m, cct3, RESP, 0., 10, verbose=False)) / (2 * step)
            np.testing.assert_allclose(d[0, f, 1, 0].real, fd, rtol=0, atol=1e-7)


# Stored reference values ---------------------------------------------------

@pytest.mark.parametrize("num_f", [1, 2, 3, 4])
def test_benchmark_reference_currents(num_f):
    """The DC tunneling current for 1-4 tones agrees to 14 decimals with the
    values stored by profile/benchmark/benchmark-qtcurrent.py (copied to
    tests/benchmark-data/qtcurrent_reference.npz; same circuits). Much
    stricter than the SuperMix comparison: it catches any change to the
    direct-method kernels beyond round-off."""

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmark-data', 'qtcurrent_reference.npz')
    expected = np.load(path)['tones{}'.format(num_f)]

    resp = qmix.respfn.RespFnPolynomial(50, verbose=False)
    cct = qmix.circuit.EmbeddingCircuit(num_f, 1)
    vj = cct.initialize_vj()
    for f, (freq, amp) in enumerate([(0.30, 0.3), (0.33, 0.1), (0.27, 0.1), (0.03, 0.0)][:num_f], start=1):
        cct.freq[f] = freq
        vj[f, 1, :] = amp
    current = qtcurrent(vj, cct, resp, 0., num_b=(10, 5, 5, 5), method='direct', verbose=False)

    np.testing.assert_almost_equal(current, expected, decimal=14)
