"""Test the small-signal analysis module (qmix.small_signal).

The admittance matrix itself is checked against SuperMix in
tests/test_supermix_reference.py. Here: the sideband helpers, the network
solution, and agreement with QMix's multi-tone simulations in the limit of a
weak signal.

"""

import numpy as np
import pytest

import qmix
from qmix.circuit import EmbeddingCircuit
from qmix.harmonic_balance import harmonic_balance
from qmix.qtcurrent import qtcurrent
from qmix.small_signal import (admittance_matrix, conversion_gain, lsb, sideband_impedances, sideband_voltages,
                               solve_sidebands)

RESP = qmix.respfn.RespFnPolynomial(50, verbose=False)
F_LO, F_IF = 0.3, 0.03
VBIAS = np.linspace(0.1, 1.9, 19)


def _lo_state(num_p=1, vt=0.5, zt=0.3 - 0.3j):
    cct = EmbeddingCircuit(1, num_p, vb_min=VBIAS[0], vb_max=VBIAS[-1], vb_npts=len(VBIAS))
    cct.freq[1] = F_LO
    cct.vt[1, 1] = vt
    cct.zt[1, 1:] = zt
    vj = harmonic_balance(cct, RESP, num_b=20, stop_rerror=1e-10, max_it=50, verbose=False)
    return cct, vj


def test_sideband_helpers():
    """Sidebands are stored in natural order (m = -num_sb ... num_sb), with
    the complex conjugate of the physical LSB values for m < 0."""

    zt = sideband_impedances(1.0, [0.3 - 0.3j, 0.2j], [0.4 - 0.2j, 0.1])
    np.testing.assert_array_equal(zt, [0.1, 0.4 + 0.2j, 1.0, 0.3 - 0.3j, 0.2j])

    vt = sideband_voltages(v_usb=0.01j, num_sb=2)
    np.testing.assert_array_equal(vt, [0, 0, 0, 0.01j, 0.01j])

    # lsb() undoes the conjugation
    values = np.arange(5)[:, None] * (1 + 1j) * np.ones(3)
    np.testing.assert_array_equal(lsb(values, 1), np.conj(values[1]))
    np.testing.assert_array_equal(lsb(values, 2), np.conj(values[0]))


def test_solve_sidebands():
    """The solution satisfies I = Y V and V = vt - zt * I at every sideband."""

    cct, vj = _lo_state(num_p=2, zt=[0.3 - 0.3j, 0.1])
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=20)
    assert y.shape == (5, 5, len(VBIAS))

    zt = sideband_impedances(1.0, [0.3 - 0.3j, 0.1], [0.4 - 0.2j, 0.1j])
    vt = sideband_voltages(v_usb=[1e-3, 0], v_lsb=[2e-3j, 0])
    v, i = solve_sidebands(y, zt, vt)

    np.testing.assert_allclose(i, np.einsum('mni,ni->mi', y, v), rtol=0, atol=1e-15)
    np.testing.assert_allclose(v, vt[:, None] - zt[:, None] * i, rtol=0, atol=1e-15)


def test_input_checks():

    cct, vj = _lo_state()
    with pytest.raises(AssertionError):
        admittance_matrix(vj, cct, RESP, -0.01)  # f_if must be >= 0
    with pytest.raises(AssertionError):
        admittance_matrix(vj, cct, RESP, 0.4)  # f_if must be < f_lo
    cct2 = EmbeddingCircuit(2, 1)
    with pytest.raises(AssertionError):
        admittance_matrix(cct2.initialize_vj(), cct2, RESP, F_IF)  # LO must be a single tone


def test_zero_if():
    """f_if = 0 is the limit of a low IF: linear extrapolation from small IFs
    (the error is second order in f_if), with the symmetry Y[-m, -n] =
    conj(Y[m, n]) of the sidebands, which become pairwise degenerate. Also
    checked against SuperMix in tests/test_supermix_reference.py."""

    from qmix.small_signal import noise_matrix

    cct, vj = _lo_state(num_p=2, zt=[0.3 - 0.3j, 0.1])
    y0 = admittance_matrix(vj, cct, RESP, 0., num_b=20)
    eps = 1e-5
    y_lim = 2 * admittance_matrix(vj, cct, RESP, eps, num_b=20) - admittance_matrix(vj, cct, RESP, 2 * eps, num_b=20)
    np.testing.assert_allclose(y0, y_lim, rtol=0, atol=1e-6 * np.abs(y0).max())
    np.testing.assert_allclose(y0[::-1, ::-1], np.conj(y0), rtol=0, atol=1e-14 * np.abs(y0).max())

    # The IF element is the slope of the pumped dc I-V curve (sidebands shorted)
    dv = 1e-6
    idc = []
    for shift in (dv, -dv):
        cct_shift = EmbeddingCircuit(1, 2, vb_min=VBIAS[0] + shift, vb_max=VBIAS[-1] + shift, vb_npts=len(VBIAS))
        cct_shift.freq[1] = F_LO
        idc.append(qtcurrent(vj, cct_shift, RESP, 0., num_b=20, verbose=False).real)
    np.testing.assert_allclose(y0[2, 2], (idc[0] - idc[1]) / (2 * dv), rtol=0, atol=1e-5)

    # The noise matrix is continuous at f_if = 0
    h0 = noise_matrix(vj, cct, RESP, 0., 4.2, vgap=VGAP, num_b=20)
    h_lim = 2 * noise_matrix(vj, cct, RESP, eps, 4.2, vgap=VGAP, num_b=20) - \
        noise_matrix(vj, cct, RESP, 2 * eps, 4.2, vgap=VGAP, num_b=20)
    np.testing.assert_allclose(h0, h_lim, rtol=0, atol=1e-6 * np.abs(h0).max())

    # Needs the derivatives of the response function
    with pytest.raises(ValueError):
        admittance_matrix(vj, cct, qmix.respfn.RespFnPerfect(verbose=False), 0., num_b=20)


@pytest.mark.parametrize('lsb_is_tone', [False, True])
def test_gain_vs_multitone(lsb_is_tone):
    """Conversion gain (USB -> IF) from the small-signal analysis vs a
    multi-tone harmonic balance with a weak RF signal (LO, USB, IF[, LSB]), as
    in the multi-tone example notebook. If the LSB is not a tone, it is
    shorted."""

    z_lo, z_usb, z_if, z_lsb = 0.3 - 0.3j, 0.3 - 0.3j, 1.0, 0.4 - 0.2j

    # Small-signal analysis
    cct_lo, vj_lo = _lo_state(zt=z_lo)
    y = admittance_matrix(vj_lo, cct_lo, RESP, F_IF, num_b=20)
    zt = sideband_impedances(z_if, z_usb, z_lsb if lsb_is_tone else 0)
    gain = conversion_gain(y, zt, 1)

    # Multi-tone simulation with a weak RF signal at the USB
    amp = 1e-4
    tones = [(F_LO, 0.5, z_lo), (F_LO + F_IF, amp, z_usb), (F_IF, 0, z_if)]
    if lsb_is_tone:
        tones.append((F_LO - F_IF, 0, z_lsb))
    cct = EmbeddingCircuit(len(tones), 1, vb_min=VBIAS[0], vb_max=VBIAS[-1], vb_npts=len(VBIAS))
    for f, (freq, vt, zt_f) in enumerate(tones, 1):
        cct.freq[f] = freq
        cct.vt[f, 1] = vt
        cct.zt[f, 1] = zt_f
    num_b = (20,) + (3,) * (len(tones) - 1)
    vj = harmonic_balance(cct, RESP, num_b=num_b, stop_rerror=1e-10, max_it=50, verbose=False, warm_start=True)
    i_if = qtcurrent(vj, cct, RESP, F_IF, num_b=num_b, verbose=False)
    gain_multitone = 0.5 * np.abs(i_if) ** 2 * z_if.real / (amp ** 2 / (8 * z_usb.real))

    assert gain.max() > 0.3
    np.testing.assert_allclose(gain, gain_multitone, rtol=0, atol=1e-5 * gain.max())


# Noise -----------------------------------------------------------------------

VGAP = 2.8e-3  # V


class OhmicResp(object):
    """Response function of a linear resistor (Idc = v, no KK transform)."""

    def __call__(self, vbias):
        return 1j * np.asarray(vbias, dtype=float)

    resp = __call__


def _unpumped(num_p=1):
    cct = EmbeddingCircuit(1, num_p, vb_min=VBIAS[0], vb_max=VBIAS[-1], vb_npts=len(VBIAS))
    cct.freq[1] = F_LO
    return cct, cct.initialize_vj()  # no LO


def test_shot_noise_limit():
    """Without an LO, the noise at the IF is the shot noise of the dc
    current: one-sided spectral density 2 e I at T = 0 (H = 2 Idc in units of
    e * Igap, averaged over vb +/- f_if)."""

    from qmix.small_signal import noise_matrix

    cct, vj = _unpumped()
    h = noise_matrix(vj, cct, RESP, F_IF, 0., vgap=VGAP)
    idc = lambda v: RESP(v).imag  # noqa: E731
    expected = np.abs(idc(VBIAS + F_IF)) + np.abs(idc(VBIAS - F_IF))
    np.testing.assert_allclose(h[1, 1].real, expected, rtol=1e-12)
    assert np.abs(h[1, 1].imag).max() < 1e-15


def test_johnson_noise_limit():
    """A linear resistor (Idc = v) at a temperature much higher than the bias
    voltage has Johnson noise: 4 k T / R (one-sided), i.e., H = 4 k T /
    (e Vgap) in units of e * Igap."""

    from qmix.small_signal import noise_matrix
    import scipy.constants as sc

    cct, vj = _unpumped()
    cct.vb = VBIAS * 1e-3  # small bias voltages, so that e V << k T
    temp = 300.
    h = noise_matrix(vj, cct, OhmicResp(), 1e-4, temp, vgap=VGAP)
    expected = 4 * sc.k * temp / (sc.e * VGAP)
    np.testing.assert_allclose(h[1, 1].real, expected, rtol=1e-6)


def test_noise_matrix_is_hermitian():

    from qmix.small_signal import noise_matrix

    cct, vj = _lo_state(num_p=2, zt=[0.3 - 0.3j, 0.1])
    h = noise_matrix(vj, cct, RESP, F_IF, 4.2, vgap=VGAP, num_b=20)
    np.testing.assert_allclose(h, np.conj(np.swapaxes(h, 0, 1)), rtol=0, atol=1e-14 * np.abs(h).max())
    assert (np.real(np.einsum('mmi->mi', h)) >= 0).all()  # noise powers are positive


def test_embedding_noise_limits():
    """Thermal noise of the embedding: 4 k T Re(Z) at high temperature, and
    the zero-point value (h f / 2 k instead of T) at T = 0."""

    from qmix.small_signal import embedding_noise
    import scipy.constants as sc

    zt = sideband_impedances(1.0, [0.5 - 0.3j], [0.4 + 0.1j])  # m = -1, 0, 1
    freq = np.abs(np.array([-1, 0, 1]) * F_LO + F_IF) * sc.e * VGAP / sc.h

    hot = embedding_noise(zt, 1e4, F_LO, F_IF, VGAP)
    np.testing.assert_allclose(hot, 4 * sc.k * 1e4 * zt.real / (sc.e * VGAP), rtol=1e-4)

    cold = embedding_noise(zt, 0., F_LO, F_IF, VGAP)
    np.testing.assert_allclose(cold, 4 * sc.k * (sc.h * freq / (2 * sc.k)) * zt.real / (sc.e * VGAP), rtol=1e-12)


def test_noise_temperature():
    """noise_temperature is the output noise, without the noise at the input
    and output sidebands, divided by the conversion gain."""

    from qmix.small_signal import embedding_noise, noise_matrix, noise_temperature, output_noise

    cct, vj = _lo_state()
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=20)
    h = noise_matrix(vj, cct, RESP, F_IF, 4.2, vgap=VGAP, num_b=20)
    zt = sideband_impedances(1.0, 0.3 - 0.3j, 0.4 - 0.2j)
    v_noise = embedding_noise(zt, 4.2, F_LO, F_IF, VGAP)

    tn = noise_temperature(y, h, zt, VGAP, 1, v_noise=v_noise)
    expected = output_noise(y, h, zt, VGAP, v_noise=v_noise, exclude=[1, 0]) / conversion_gain(y, zt, 1)
    np.testing.assert_allclose(tn, expected, rtol=1e-14)

    # The embedding noise (image sideband) adds to the junction's noise
    tn_junction = noise_temperature(y, h, zt, VGAP, 1)
    assert (tn > tn_junction).all()


# Several junctions --------------------------------------------------------------

from qmix.circuit import MultiJunctionCircuit  # noqa: E402
from qmix.small_signal import (embedding_noise, network_gain, network_noise_temperature,  # noqa: E402
                               network_output_noise, noise_matrix, noise_temperature, sideband_networks)

Z_LO2 = np.array([[0.4 - 0.2j, 0.1 + 0.15j], [0.1 + 0.15j, 0.5 + 0.1j]])


def _lo_state_multi(area=(1., 1.)):
    cct = MultiJunctionCircuit(2, 1, 1, vb_min=VBIAS[0], vb_max=VBIAS[-1], vb_npts=len(VBIAS))
    cct.freq[1] = F_LO
    cct.area[:] = area
    cct.vt[:, 1, 1] = 0.5, 0.3j
    cct.zt[:, :, 1, 1] = Z_LO2
    vj = harmonic_balance(cct, RESP, num_b=20, stop_rerror=1e-10, max_it=50, verbose=False)
    return cct, vj


def _t_network(z1, z2, z3):
    """Z-matrix of a T network (series z1 at the junction port, shunt z2,
    series z3 at the external port): ports (junction, external)."""
    return np.array([[z1 + z2, z2], [z2, z2 + z3]])


def test_multi_junction_matrices():
    """admittance_matrix and noise_matrix: one per junction, scaled by the
    area, and one response function per junction."""

    resp_2 = qmix.respfn.RespFnPolynomial(30, verbose=False)
    cct, vj = _lo_state_multi(area=(1., 1.5))
    y = admittance_matrix(vj, cct, [RESP, resp_2], F_IF, num_b=20)
    h = noise_matrix(vj, cct, [RESP, resp_2], F_IF, 4.2, num_b=20, vgap=VGAP)
    assert y.shape == (2, 3, 3, len(VBIAS)) and h.shape == y.shape
    for j, resp in enumerate([RESP, resp_2]):
        single = cct.junction(j)
        np.testing.assert_allclose(y[j], cct.area[j] * admittance_matrix(vj[j], single, resp, F_IF, num_b=20),
                                   rtol=1e-14)
        np.testing.assert_allclose(h[j], cct.area[j] * noise_matrix(vj[j], single, resp, F_IF, 4.2, vgap=VGAP,
                                                                    num_b=20), rtol=1e-14)


def test_multi_junction_gap_voltage():
    """A junction with gap voltage r * vgap: the same matrices as the junction
    normalized to its own gap voltage (voltages and frequencies / r), with Y
    scaled by the area and H (in units of e * Igap) by area * r."""

    r = 1.2
    cct, vj = _lo_state_multi(area=(1., 1.5))
    cct.gap_voltage[1] = r
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=20)
    h = noise_matrix(vj, cct, RESP, F_IF, 4.2, num_b=20, vgap=VGAP)

    own = cct.junction(1)
    own.vb = own.vb / r
    own.freq[:] = own.freq / r
    y_own = admittance_matrix(vj[1] / r, own, RESP, F_IF / r, num_b=20)
    h_own = noise_matrix(vj[1] / r, own, RESP, F_IF / r, 4.2, vgap=r * VGAP, num_b=20)
    np.testing.assert_allclose(y[1], 1.5 * y_own, rtol=0, atol=1e-13 * np.abs(y).max())
    np.testing.assert_allclose(h[1], 1.5 * r * h_own, rtol=0, atol=1e-13 * np.abs(h).max())
    np.testing.assert_allclose(y[0], admittance_matrix(vj[0], cct.junction(0), RESP, F_IF, num_b=20), rtol=1e-14)

    # f_if = 0 uses the derivatives of the scaled response function
    y_0 = admittance_matrix(vj, cct, RESP, 0., num_b=20)
    np.testing.assert_allclose(y_0[1], 1.5 * admittance_matrix(vj[1] / r, own, RESP, 0., num_b=20), rtol=0,
                               atol=1e-13 * np.abs(y_0).max())


def test_network_one_junction_lossless():
    """One junction behind a lossless T network: the gain and noise between
    the external ports are the same as for the Thevenin equivalent at the
    junction (conversion_gain, noise_temperature with embedding_noise), and
    the network adds no noise of its own."""

    cct, vj = _lo_state()
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=20)
    h = noise_matrix(vj, cct, RESP, F_IF, 4.2, vgap=VGAP, num_b=20)
    nets = {'if': _t_network(0.2j, -1.5j, 0.4j), 'usb': _t_network(0.3j, -0.8j, -0.2j),
            'lsb': _t_network(-0.1j, -0.7j, 0.5j)}
    r_ext = {'if': 1.2, 'usb': 0.7, 'lsb': 0.9}
    z_net = sideband_networks(nets['if'], nets['usb'], nets['lsb'])
    z_ext = sideband_impedances(r_ext['if'], r_ext['usb'], r_ext['lsb'])

    # Thevenin equivalent at the junction (external port terminated)
    def thevenin_z(z, r):
        return z[0, 0] - z[0, 1] * z[1, 0] / (z[1, 1] + r)
    zt = sideband_impedances(*[thevenin_z(nets[k], r_ext[k]) for k in ('if', 'usb', 'lsb')])

    for m_in in (1, -1):
        np.testing.assert_allclose(network_gain(y, z_net, z_ext, m_in), conversion_gain(y, zt, m_in), rtol=1e-10)
        v_noise = embedding_noise(zt, 4.2, F_LO, F_IF, VGAP)
        expected = noise_temperature(y, h, zt, VGAP, m_in, v_noise=v_noise)
        for temp in (None, 100.):  # lossless: no noise from the network
            tn = network_noise_temperature(y, h, z_net, z_ext, VGAP, F_LO, F_IF, m_in, temp=temp, temp_ext=4.2)
            np.testing.assert_allclose(tn, expected, rtol=1e-9)
        np.testing.assert_allclose(network_noise_temperature(y, h, z_net, z_ext, VGAP, F_LO, F_IF, m_in),
                                   noise_temperature(y, h, zt, VGAP, m_in), rtol=1e-9)

    # One junction: y and h without the junction axis are accepted
    np.testing.assert_allclose(network_gain(y[None], z_net, z_ext, 1), network_gain(y, z_net, z_ext, 1))


def test_network_two_lo_harmonics():
    """As test_network_one_junction_lossless, but with the sidebands of two
    LO harmonics (num_sb = 2: one network per LO harmonic at the USB and
    LSB), for every input sideband."""

    cct, vj = _lo_state()
    num_sb = 2
    y = admittance_matrix(vj, cct, RESP, F_IF, num_sb=num_sb, num_b=20)
    h = noise_matrix(vj, cct, RESP, F_IF, 4.2, vgap=VGAP, num_sb=num_sb, num_b=20)
    net_if = _t_network(0.2j, -1.5j, 0.4j)
    net_usb = [_t_network(0.3j, -0.8j, -0.2j), _t_network(0.5j, -0.4j, 0.1j)]
    net_lsb = [_t_network(-0.1j, -0.7j, 0.5j), _t_network(0.2j, -0.3j, -0.3j)]
    r_if, r_usb, r_lsb = 1.2, [0.7, 0.5], [0.9, 1.4]
    z_net = sideband_networks(net_if, net_usb, net_lsb)
    z_ext = sideband_impedances(r_if, r_usb, r_lsb)
    assert z_net.shape == (2 * num_sb + 1, 2, 2)

    def thevenin_z(z, r):
        return z[0, 0] - z[0, 1] * z[1, 0] / (z[1, 1] + r)
    zt = sideband_impedances(thevenin_z(net_if, r_if), [thevenin_z(z, r) for z, r in zip(net_usb, r_usb)],
                             [thevenin_z(z, r) for z, r in zip(net_lsb, r_lsb)])

    for m_in in (1, -1, 2, -2):
        gain = network_gain(y, z_net, z_ext, m_in)
        assert gain.max() > 1e-3
        np.testing.assert_allclose(gain, conversion_gain(y, zt, m_in), rtol=1e-10)
        v_noise = embedding_noise(zt, 4.2, F_LO, F_IF, VGAP)
        np.testing.assert_allclose(network_noise_temperature(y, h, z_net, z_ext, VGAP, F_LO, F_IF, m_in, temp_ext=4.2),
                                   noise_temperature(y, h, zt, VGAP, m_in, v_noise=v_noise), rtol=1e-9)

    with pytest.raises(AssertionError):
        sideband_networks(net_if, net_usb, net_lsb[:1])  # one LSB network missing


def test_network_parallel_junctions():
    """Two identical junctions at the same node of a network act like one
    junction with twice the area (gain and noise)."""

    def nets(num_j, z2, z3):
        z = np.full((num_j + 1, num_j + 1), z2, dtype=complex)
        z[num_j, num_j] += z3
        return z

    cct1 = EmbeddingCircuit(1, 1, vb_min=VBIAS[0], vb_max=VBIAS[-1], vb_npts=len(VBIAS))
    cct1.freq[1] = F_LO
    cct1.vt[1, 1] = 0.5
    cct1.zt[1, 1] = 0.3 - 0.3j  # area 1 with 2 zs = area 2 with zs (for the LO state)
    vj1 = harmonic_balance(cct1, RESP, num_b=20, stop_rerror=1e-10, max_it=50, verbose=False)
    y1 = 2 * admittance_matrix(vj1, cct1, RESP, F_IF, num_b=20)
    h1 = 2 * noise_matrix(vj1, cct1, RESP, F_IF, 4.2, vgap=VGAP, num_b=20)

    cct2 = MultiJunctionCircuit(2, 1, 1, vb_min=VBIAS[0], vb_max=VBIAS[-1], vb_npts=len(VBIAS))
    cct2.freq[1] = F_LO
    cct2.vt[:, 1, 1] = 0.5
    cct2.zt[:, :, 1, 1] = 0.15 - 0.15j  # two junctions at one node: each sees zs (i_1 + i_2)
    vj2 = harmonic_balance(cct2, RESP, num_b=20, stop_rerror=1e-10, max_it=50, verbose=False)
    y2 = admittance_matrix(vj2, cct2, RESP, F_IF, num_b=20)
    h2 = noise_matrix(vj2, cct2, RESP, F_IF, 4.2, vgap=VGAP, num_b=20)

    z2, z3 = (-1.1j, 0.6 + 0.3j, -0.9j), (0.1 + 0.2j, 0.05j, 0.3)
    z_ext = sideband_impedances(1.0, 0.8, 0.6)
    net1 = sideband_networks(nets(1, z2[0], z3[0]), nets(1, z2[1], z3[1]), nets(1, z2[2], z3[2]))
    net2 = sideband_networks(nets(2, z2[0], z3[0]), nets(2, z2[1], z3[1]), nets(2, z2[2], z3[2]))
    np.testing.assert_allclose(network_gain(y2, net2, z_ext, 1), network_gain(y1, net1, z_ext, 1), rtol=1e-6)
    args = (VGAP, F_LO, F_IF, 1)
    np.testing.assert_allclose(network_noise_temperature(y2, h2, net2, z_ext, *args, temp=4.2, temp_ext=4.2),
                               network_noise_temperature(y1, h1, net1, z_ext, *args, temp=4.2, temp_ext=4.2),
                               rtol=1e-6)


def test_network_thermal_equilibrium():
    """Unpumped junctions at zero bias in a lossy network, with everything at
    the same temperature: the noise delivered to the IF load is that of a
    passive one-port at that temperature, k T_cw (1 - |Gamma|^2) (the
    junction noise, the network noise and the noise of the terminations must
    add up to this, including the quantum limit)."""

    import scipy.constants as sc

    temp = 0.5
    cct = MultiJunctionCircuit(2, 1, 1, vb_min=0, vb_max=0, vb_npts=1)
    cct.freq[1] = F_LO
    cct.area[1] = 0.7
    vj = cct.initialize_vj()  # no LO
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=5)
    h = noise_matrix(vj, cct, RESP, F_IF, temp, vgap=VGAP, num_b=5)

    rng = np.random.default_rng(3)
    nets = []
    for _ in range(3):
        a = rng.normal(size=(3, 3))
        x = rng.normal(size=(3, 3))
        nets.append(0.3 * (a @ a.T) + 0.2 * np.eye(3) + 1j * (x + x.T) * 0.4)  # passive: Re part pos. def.
    z_net = sideband_networks(*nets)
    z_ext = sideband_impedances(0.8, 1.1, 0.9)
    noise = network_output_noise(y, h, z_net, z_ext, VGAP, F_LO, F_IF, temp=temp, temp_ext=temp)

    # Impedance seen by the IF load: junction ports terminated by the junctions (1 / Y at the IF)
    z = nets[0]
    z_j = np.diag(1 / y[:, 1, 1, 0])
    z_in = z[2, 2] - z[2, :2] @ np.linalg.solve(z[:2, :2] + z_j, z[:2, 2])
    r_l = z_ext[1].real
    x = sc.h * F_IF * sc.e * VGAP / sc.h / (2 * sc.k)
    t_cw = x / np.tanh(x / temp)
    expected = t_cw * 4 * z_in.real * r_l / np.abs(z_in + r_l) ** 2
    assert t_cw > 1.2 * temp  # the quantum correction matters here
    np.testing.assert_allclose(noise, expected, rtol=1e-6)


def test_network_gain_vs_multitone():
    """Two coupled junctions: the gain from the small-signal analysis (USB at
    the external RF port to the IF load) vs a multi-junction, multi-tone
    harmonic balance with a weak RF signal (LO, USB, IF; LSB shorted)."""

    cct_lo, vj_lo = _lo_state_multi()
    y = admittance_matrix(vj_lo, cct_lo, RESP, F_IF, num_b=20)

    z_if = np.array([[0.8, 0.5, 0.7], [0.5, 0.8, 0.7], [0.7, 0.7, 0.8]])
    z_usb = np.array([[0.35 - 0.3j, 0.1, 0.3], [0.1, 0.35 - 0.3j, 0.3j], [0.3, 0.3j, 0.4]])
    z_net = sideband_networks(z_if, z_usb, np.zeros((3, 3)))  # LSB shorted
    z_ext = sideband_impedances(1.0, 0.8, 1.0)
    gain = network_gain(y, z_net, z_ext, 1)

    def thevenin_z(z, r):
        return z[:2, :2] - np.outer(z[:2, 2], z[2, :2]) / (z[2, 2] + r)

    # Multi-tone simulation: weak source at the external RF port at the USB
    amp = 1e-4
    cct = MultiJunctionCircuit(2, 3, 1, vb_min=VBIAS[0], vb_max=VBIAS[-1], vb_npts=len(VBIAS))
    cct.freq[1:] = F_LO, F_LO + F_IF, F_IF
    cct.vt[:, 1, 1] = cct_lo.vt[:, 1, 1]
    cct.zt[:, :, 1, 1] = Z_LO2
    cct.vt[:, 2, 1] = z_usb[:2, 2] / (z_usb[2, 2] + z_ext[2]) * amp
    cct.zt[:, :, 2, 1] = thevenin_z(z_usb, z_ext[2])
    cct.zt[:, :, 3, 1] = thevenin_z(z_if, z_ext[1])
    num_b = (20, 3, 3)
    vj = harmonic_balance(cct, RESP, num_b=num_b, stop_rerror=1e-10, max_it=50, verbose=False, warm_start=True)
    i_if = qtcurrent(vj, cct, RESP, F_IF, num_b=num_b, verbose=False)  # junction currents
    i_load = z_if[2, :2] @ i_if / (z_if[2, 2] + z_ext[1])
    gain_multitone = 0.5 * np.abs(i_load) ** 2 * z_ext[1].real / (amp ** 2 / (8 * z_ext[2].real))

    assert gain.max() > 0.02
    np.testing.assert_allclose(gain, gain_multitone, rtol=0, atol=1e-5 * gain.max())


def test_network_input_checks():
    cct, vj = _lo_state_multi()
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=20)
    with pytest.raises(AssertionError):
        network_gain(y, sideband_networks(np.eye(2), np.eye(2), np.eye(2)), sideband_impedances(1, 1, 1), 1)
    with pytest.raises(AssertionError):
        sideband_networks(np.eye(3), np.eye(2), np.eye(3))


def test_network_gain_same_sideband():
    """Gain from the external port back to itself (m_in == m_out, which adds
    the direct path through the termination): with no frequency conversion
    (Y diagonal in the sidebands), it is the power a unit source delivers to
    the external port's termination, 4 R^2 / |z_in + z_ext|^2, where z_in is
    the impedance of the network with the junctions (1 / Y) at its junction
    ports."""

    cct, vj = _lo_state_multi()
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=20)
    dim = y.shape[1]
    y_diag = y * np.eye(dim)[None, :, :, None]
    z_if = np.array([[0.8, 0.5, 0.7], [0.5, 0.8, 0.7], [0.7, 0.7, 0.8]])
    z_usb = np.array([[0.35 - 0.3j, 0.1, 0.3], [0.1, 0.35 - 0.3j, 0.3j], [0.3, 0.3j, 0.4]])
    z_lsb = np.array([[0.2 + 0.1j, 0.05, 0.2], [0.05, 0.3, 0.1j], [0.2, 0.1j, 0.5 - 0.2j]])
    z_net = sideband_networks(z_if, z_usb, z_lsb)
    z_ext = sideband_impedances(1.0, 0.8, 0.6)
    num_sb = (dim - 1) // 2

    for m, z in ((0, z_if), (1, z_usb)):
        idx = m + num_sb
        expected = []
        for i in range(y.shape[-1]):
            z_j = np.diag(1 / y[:, idx, idx, i])
            z_in = z[2, 2] - z[2, :2] @ np.linalg.solve(z[:2, :2] + z_j, z[:2, 2])
            expected.append(4 * z_ext[idx].real ** 2 / np.abs(z_in + z_ext[idx]) ** 2)
        np.testing.assert_allclose(network_gain(y_diag, z_net, z_ext, m, m), expected, rtol=1e-10)

    # Without the junctions (Y = 0), the external port only sees z_xx
    gain = network_gain(np.zeros_like(y), z_net, z_ext, 0, 0)
    np.testing.assert_allclose(gain, 4 * z_ext[num_sb].real ** 2 / np.abs(z_if[2, 2] + z_ext[num_sb]) ** 2)


def test_noise_matrix_vgap_default():
    """noise_matrix takes the gap voltage from the circuit if not given."""

    cct, vj = _lo_state()
    expected = noise_matrix(vj, cct, RESP, F_IF, 4.2, vgap=VGAP, num_b=20)
    with pytest.raises(AssertionError):
        noise_matrix(vj, cct, RESP, F_IF, 4.2, num_b=20)  # cct.vgap is None
    cct.vgap = VGAP
    np.testing.assert_array_equal(noise_matrix(vj, cct, RESP, F_IF, 4.2, num_b=20), expected)


def test_response_function_range_warning():
    """Too many Bessel functions need the response function beyond v_max."""

    cct, vj = _lo_state()
    num_b = int(RESP.v_max / F_LO) + 1
    with pytest.warns(UserWarning, match="only defined"):
        admittance_matrix(vj, cct, RESP, F_IF, num_b=num_b)
    with pytest.warns(UserWarning, match="only defined"):
        noise_matrix(vj, cct, RESP, F_IF, 4.2, vgap=VGAP, num_b=num_b)


# The mixer in a circuit: IF chain ------------------------------------------------

def test_receiver_noise_temperature():
    """A mixer with an IF chain: a noiseless matched chain changes nothing
    (network_noise_temperature with that IF load); a noisy attenuator in
    the IF chain is the same as the attenuator folded into the mixer's IF
    network at its temperature (exact, incl. the mismatch and the noise the
    attenuator sends back into the mixer); with a cryogenic HEMT, the
    receiver is noisier than the mixer alone. The output impedance of the
    mixer reproduces the load current at any IF load."""

    import qmix.network as qn
    from qmix.active import hemt
    from qmix.small_signal import _load_current, if_output, receiver_noise_temperature

    rn = 14.
    f_if_hz = F_IF * qmix.small_signal.sc.e * VGAP / qmix.small_signal.sc.h
    cct, vj = _lo_state()
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=20)
    h = noise_matrix(vj, cct, RESP, F_IF, 4.2, vgap=VGAP, num_b=20)
    nets = {'if': _t_network(0.2j, -1.5j, 0.4j), 'usb': _t_network(0.3j, -0.8j, -0.2j),
            'lsb': _t_network(-0.1j, -0.7j, 0.5j)}
    r_if = 1.2
    z_net = sideband_networks(nets['if'], nets['usb'], nets['lsb'])
    z_ext = sideband_impedances(r_if, 0.7, 0.9)
    args = (VGAP, rn, F_LO, F_IF, 1)

    # Output impedance: the load current at another load
    z_out, v2_sig, _ = if_output(y, h, z_net, z_ext, VGAP, F_LO, F_IF, 1)
    z_other = z_ext.copy()
    z_other[1] = 0.3 - 0.2j
    ratio = _load_current(y, z_net, z_other, 1, 0) / _load_current(y, z_net, z_ext, 1, 0)
    np.testing.assert_allclose(ratio, (z_out + r_if) / (z_out + z_other[1]), rtol=1e-10)

    # Noiseless matched IF chain
    through = qn.attenuator([f_if_hz], 0., r_if * rn)
    tn, gain = receiver_noise_temperature(y, h, z_net, z_ext, *args, through, temp_ext=4.2)
    np.testing.assert_allclose(gain, network_gain(y, z_net, z_ext, 1), rtol=1e-10)
    np.testing.assert_allclose(tn, network_noise_temperature(y, h, z_net, z_ext, VGAP, F_LO, F_IF, 1, temp_ext=4.2),
                               rtol=1e-10)

    # Attenuator at 300 K in the IF chain = folded into the IF network
    att = qn.attenuator([f_if_hz], 3., r_if * rn).passive_noise(300.)
    tn_att, gain_att = receiver_noise_temperature(y, h, z_net, z_ext, *args, att, temp_ext=4.2)
    z_ohm = nets['if'] * rn
    s_if = (z_ohm - 50 * np.eye(2)) @ np.linalg.inv(z_ohm + 50 * np.eye(2))
    folded = qn.Network([f_if_hz], s_if, 50.).connect(2, qn.attenuator([f_if_hz], 3., r_if * rn), 1)
    sq = np.diag(np.sqrt(folded.z0[0].real))  # real references: Z = sqrt(R) (1 + S) (1 - S)^-1 sqrt(R)
    z_folded = sq @ (np.eye(2) + folded.s[0]) @ np.linalg.inv(np.eye(2) - folded.s[0]) @ sq / rn
    z_net_f = sideband_networks(z_folded, nets['usb'], nets['lsb'])
    temps = np.array([0., 300., 0.])  # the other sidebands' networks are lossless
    np.testing.assert_allclose(gain_att, network_gain(y, z_net_f, z_ext, 1), rtol=1e-9)
    np.testing.assert_allclose(tn_att, network_noise_temperature(y, h, z_net_f, z_ext, VGAP, F_LO, F_IF, 1,
                                                                 temp=temps, temp_ext=4.2), rtol=1e-9)
    assert np.all(tn_att > tn)

    # One junction terminated directly by its sideband impedances (z_net=None)
    zt = sideband_impedances(r_if, 0.4 - 0.3j, 0.6 + 0.2j)
    v_noise = embedding_noise(zt, 4.2, F_LO, F_IF, VGAP)
    tn_1, gain_1 = receiver_noise_temperature(y, h, None, zt, *args, through, temp_ext=4.2)
    np.testing.assert_allclose(gain_1, conversion_gain(y, zt, 1), rtol=1e-10)
    np.testing.assert_allclose(tn_1, noise_temperature(y, h, zt, VGAP, 1, v_noise=v_noise), rtol=1e-10)
    with pytest.raises(AssertionError):
        if_output(y, h, None, zt, VGAP, F_LO, F_IF, 1, temp=4.2)

    # Cryogenic HEMT
    amp = hemt('fhx13x', np.array([f_if_hz * 0.9, f_if_hz * 1.1]), temp=4.)
    tn_amp, gain_amp = receiver_noise_temperature(y, h, z_net, z_ext, *args, amp, temp_ext=4.2)
    ok = np.isfinite(tn_amp) & (gain_amp > 0)
    assert ok.sum() > len(VBIAS) // 2
    with pytest.raises(AssertionError):
        receiver_noise_temperature(y, h, z_net, z_ext, *args, qn.tee([f_if_hz]))


# The mixer as a network with several ports ---------------------------------------

def _hz(f):
    return f * qmix.small_signal.sc.e * VGAP / qmix.small_signal.sc.h


def _network_from_z(z, ref, freq):
    """Network (in ohms) from a normalized impedance matrix, with real
    references ``ref`` (in ohms): S = F (Z - R) (Z + R)^-1 F^-1, F = R^-1/2."""
    import qmix.network as qn
    z = np.asarray(z) * RN
    r = np.diag(ref)
    f = np.diag(1 / np.sqrt(ref))
    s = f @ (z - r) @ np.linalg.inv(z + r) @ np.linalg.inv(f)
    return qn.Network([freq], s, ref)


def _stack(*nets):
    """One network over the frequencies of several one-frequency networks."""
    import qmix.network as qn
    c = None if nets[0].c is None else np.concatenate([n.c for n in nets])
    return qn.Network(np.concatenate([n.freq for n in nets]), np.concatenate([n.s for n in nets]),
                      np.concatenate([n.z0 for n in nets]), c)


RN = 14.


def _z_sidebands(num_j, seed):
    """Random passive (J+1)-port impedance matrices at the IF, USB and LSB."""
    rng = np.random.default_rng(seed)
    n = num_j + 1
    nets = []
    for _ in range(3):
        a = rng.normal(size=(n, n))
        x = rng.normal(size=(n, n))
        nets.append(0.2 * (a @ a.T) + 0.1 * np.eye(n) + 0.4j * (x + x.T))
    return nets


@pytest.mark.parametrize('num_j', [1, 2])
def test_mixer_network_vs_network_functions(num_j):
    """mixer_network with one external port at RF and at IF, lossy networks
    at one temperature: the same gain, noise temperature (incl. the noise
    of the terminations) and output impedance as the Z-matrix functions."""

    from qmix.small_signal import if_output, mixer_network

    if num_j == 1:
        cct, vj = _lo_state()
    else:
        cct, vj = _lo_state_multi(area=(1., 1.3))
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=20)
    h = noise_matrix(vj, cct, RESP, F_IF, 4.2, vgap=VGAP, num_b=20)
    z_if, z_usb, z_lsb = _z_sidebands(num_j, 5 + num_j)
    r_ext = (1.2, 0.7, 0.9)
    z_net = sideband_networks(z_if, z_usb, z_lsb)
    z_ext = sideband_impedances(*r_ext)

    temp = 30.
    ref = [50.] * num_j
    nets = [_network_from_z(z, ref + [r * RN], _hz(f)).passive_noise(temp)
            for z, r, f in zip((z_if, z_usb, z_lsb), r_ext, (F_IF, F_LO + F_IF, F_LO - F_IF))]
    mixer = mixer_network(y, h, _stack(nets[2], nets[1]), nets[0], VGAP, RN, F_LO, F_IF)
    out = num_j + 1
    assert mixer.ports == [(out, 0), (out, 1), (out, -1)]

    for m_in in (1, -1):
        np.testing.assert_allclose(mixer.gain((out, m_in), (out, 0)), network_gain(y, z_net, z_ext, m_in),
                                   rtol=1e-12)
        expected = network_noise_temperature(y, h, z_net, z_ext, VGAP, F_LO, F_IF, m_in, temp=temp, temp_ext=4.2)
        np.testing.assert_allclose(mixer.noise_temperature((out, m_in), (out, 0), temp_ext=4.2), expected,
                                   rtol=1e-12)
    z_out = if_output(y, h, z_net, z_ext, VGAP, F_LO, F_IF, 1, temp=temp)[0]
    g = mixer.s[:, 0, 0]
    np.testing.assert_allclose(r_ext[0] * (1 + g) / (1 - g), z_out, rtol=1e-12)
    np.testing.assert_allclose(mixer.image_rejection((out, 0), out),
                               network_gain(y, z_net, z_ext, 1) / network_gain(y, z_net, z_ext, -1), rtol=1e-12)

    # Per-port termination temperatures
    t_dict = mixer.output_noise((out, 0), temp_ext={(out, 1): 4.2})
    t_all = mixer.output_noise((out, 0), temp_ext=4.2, exclude=[(out, -1)])
    np.testing.assert_allclose(t_dict, t_all, rtol=1e-14)


def test_mixer_network_thermal_equilibrium():
    """Unpumped junctions at zero bias, every network at the same
    temperature: the mixer is a passive network in thermal equilibrium, so
    its noise is T_cw (1 - S S^dagger) at each sideband (Bosma), incl. the
    quantum limit."""

    from qmix.small_signal import mixer_network

    temp = 0.5
    cct = MultiJunctionCircuit(2, 1, 1, vb_min=0, vb_max=0, vb_npts=1)
    cct.freq[1] = F_LO
    cct.area[1] = 0.7
    vj = cct.initialize_vj()
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=5)
    h = noise_matrix(vj, cct, RESP, F_IF, temp, vgap=VGAP, num_b=5)
    z_if, z_usb, z_lsb = _z_sidebands(2, 11)
    ref = [50., 50., 30.]
    nets = [_network_from_z(z, ref, _hz(f)).passive_noise(temp)
            for z, f in zip((z_if, z_usb, z_lsb), (F_IF, F_LO + F_IF, F_LO - F_IF))]
    mixer = mixer_network(y, h, _stack(nets[2], nets[1]), nets[0], VGAP, RN, F_LO, F_IF)

    from qmix.network import _callen_welton
    t_cw = _callen_welton(mixer.freq, temp)
    assert t_cw[0] > 1.2 * temp  # the quantum correction matters at the IF
    s = mixer.s[0]
    expected = np.diag(t_cw) - s @ np.diag(t_cw) @ np.conj(s).T  # no conversion: S is diagonal here
    np.testing.assert_allclose(np.abs(s - np.diag(np.diag(s))).max(), 0, atol=1e-14)
    np.testing.assert_allclose(mixer.c[0], expected, rtol=0, atol=1e-6 * temp)


def test_mixer_network_connect_and_terminate():
    """Elements at different temperatures: a 300 K attenuator in front of the
    RF port, as part of the RF network or connected to the mixer's USB and
    LSB ports afterwards (exact); an IF chain connected to the IF port is
    the same as receiver_noise_temperature; terminating a port = the
    Z-matrix functions with that termination."""

    import qmix.network as qn
    from qmix.active import hemt
    from qmix.small_signal import mixer_network, receiver_noise_temperature

    cct, vj = _lo_state()
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=20)
    h = noise_matrix(vj, cct, RESP, F_IF, 4.2, vgap=VGAP, num_b=20)
    z_if, z_usb, z_lsb = _z_sidebands(1, 21)
    r_ext = (1.2, 0.7, 0.9)
    f_sb = (_hz(F_IF), _hz(F_LO + F_IF), _hz(F_LO - F_IF))
    nets = [_network_from_z(z, [50., r * RN], f).passive_noise(4.)
            for z, r, f in zip((z_if, z_usb, z_lsb), r_ext, f_sb)]
    rf = _stack(nets[2], nets[1])
    mixer = mixer_network(y, h, rf, nets[0], VGAP, RN, F_LO, F_IF)

    # Attenuator at 300 K (matched to each sideband's reference)
    def att(f, r):
        return qn.attenuator([f], 2., r * RN).passive_noise(300.)
    rf_att = rf.connect(2, _stack(att(f_sb[2], r_ext[2]), att(f_sb[1], r_ext[1])), 1)
    with_att = mixer_network(y, h, rf_att, nets[0], VGAP, RN, F_LO, F_IF)
    after = mixer.connect((2, 1), att(f_sb[1], r_ext[1]), 1).connect((2, -1), att(f_sb[2], r_ext[2]), 1)
    assert after.ports == [(2, 0), (2, 1), (2, -1)]
    order = [after.port(p) for p in with_att.ports]
    np.testing.assert_allclose(np.abs(after.s[:, order][:, :, order]), np.abs(with_att.s), rtol=0, atol=1e-13)
    np.testing.assert_allclose(after.c[:, order][:, :, order], with_att.c, rtol=0, atol=1e-10)
    tn_att = with_att.noise_temperature((2, 1), (2, 0), temp_ext=4.2)
    assert np.all(tn_att > mixer.noise_temperature((2, 1), (2, 0), temp_ext=4.2) + 100)  # ~(L - 1) 300 K

    # IF chain = receiver_noise_temperature
    amp = hemt('fhx13x', [f_sb[0]], temp=4.)
    receiver = mixer.connect((2, 0), amp, 1)
    z_net = sideband_networks(z_if, z_usb, z_lsb)
    z_ext = sideband_impedances(*r_ext)
    tn, gain = receiver_noise_temperature(y, h, z_net, z_ext, VGAP, RN, F_LO, F_IF, 1, amp, temp=[4., 4., 4.],
                                          temp_ext=4.2)
    np.testing.assert_allclose(receiver.gain((2, 1), (2, 0)), gain, rtol=1e-10)
    np.testing.assert_allclose(receiver.noise_temperature((2, 1), (2, 0), temp_ext=4.2), tn, rtol=1e-10)

    # Terminating the image port with another impedance
    z_img = 0.3 - 0.4j
    term = mixer.terminate((2, -1), z_img * RN, temp=4.2)
    assert term.ports == [(2, 0), (2, 1)]
    nets_img = sideband_networks(z_if, z_usb, z_lsb)
    nets_img[0, 1, 1] += z_img.conjugate() - r_ext[2]  # the termination, in series with the port (m < 0: conj)
    z_ext_img = z_ext.copy()
    z_ext_img[0] = r_ext[2]
    np.testing.assert_allclose(term.gain((2, 1), (2, 0)), network_gain(y, nets_img, z_ext_img, 1), rtol=1e-10)

    with pytest.raises(AssertionError):
        mixer.port(3, 0)
    with pytest.raises(AssertionError):  # labels must be unique
        mixer.connect((2, 1), att(f_sb[1], r_ext[1]), 1, labels=[(2, 0)])
    with pytest.raises(AssertionError):
        mixer_network(y, h, qn.load(sorted(f_sb[1:]), 50.), nets[0], VGAP, RN, F_LO, F_IF)  # no external port


def test_balanced_mixer():
    """Two identical junctions behind 180 degree hybrids at RF and IF, the
    LO (in phase at both junctions) at the sum port, the signal at the
    difference port: the gain and noise at the IF difference port are those
    of one junction, and the noise from the LO port cancels."""

    import qmix.network as qn
    from qmix.small_signal import mixer_network

    cct, vj = _lo_state()
    y1 = admittance_matrix(vj, cct, RESP, F_IF, num_b=20)
    h1 = noise_matrix(vj, cct, RESP, F_IF, 4.2, vgap=VGAP, num_b=20)
    y, h = np.stack((y1, y1)), np.stack((h1, h1))
    r = 50.
    f_sb = (_hz(F_IF), _hz(F_LO + F_IF), _hz(F_LO - F_IF))
    f_grid = np.linspace(0.9 * f_sb[2], 1.1 * f_sb[1], 7)  # interpolated (exact: S is constant)
    rf = qn.hybrid180(f_grid, r).reorder([2, 3, 1, 4])  # junctions on ports 2, 3; sum 1, difference 4
    if_net = qn.hybrid180([f_sb[0]], r).reorder([2, 3, 1, 4])
    mixer = mixer_network(y, h, rf, if_net, VGAP, RN, F_LO, F_IF)
    lo, sig = 3, 4  # after reordering

    zt = sideband_impedances(r / RN, r / RN, r / RN)
    v_noise = embedding_noise(zt, 4.2, F_LO, F_IF, VGAP)
    for m in (1, -1):
        np.testing.assert_allclose(mixer.gain((sig, m), (sig, 0)), conversion_gain(y1, zt, m), rtol=1e-10)
        assert mixer.gain((lo, m), (sig, 0)).max() < 1e-25
        temps = {p: 4.2 for p in mixer.ports}
        temps.update({(lo, 1): 300., (lo, -1): 300.})
        np.testing.assert_allclose(mixer.noise_temperature((sig, m), (sig, 0), temp_ext=temps),
                                   noise_temperature(y1, h1, zt, VGAP, m, v_noise=v_noise), rtol=1e-10)


@pytest.mark.parametrize('db', [0., 1.])
def test_sideband_separating_mixer(db):
    """Sideband-separating (2SB) mixer: two identical junctions behind a 90
    degree hybrid at RF (one arm with an attenuator for an amplitude
    imbalance) and a 90 degree hybrid at IF: the USB and LSB come out at
    different IF ports, with the image rejection ((1 + e) / (1 - e))^2 for
    a voltage ratio e between the arms, times the ratio of the USB and LSB
    gains of one junction."""

    import qmix.network as qn
    from qmix.small_signal import mixer_network

    cct, vj = _lo_state()
    y1 = admittance_matrix(vj, cct, RESP, F_IF, num_b=20)
    h1 = noise_matrix(vj, cct, RESP, F_IF, 4.2, vgap=VGAP, num_b=20)
    y, h = np.stack((y1, y1)), np.stack((h1, h1))
    f_rf = [_hz(F_LO - F_IF), _hz(F_LO + F_IF)]
    rf = qn.hybrid90(f_rf).connect(3, qn.attenuator(f_rf, db), 1)  # ports: 1 (RF in), 2, 4, attenuated 3
    rf = rf.reorder([2, 4, 1, 3])  # junctions on ports 1, 2; RF input 3, the other input 4
    if_net = qn.hybrid90([_hz(F_IF)]).reorder([1, 4, 2, 3])  # junctions on the isolated pair; outputs 3, 4
    mixer = mixer_network(y, h, rf, if_net, VGAP, RN, F_LO, F_IF)

    gains = {(m, out): mixer.gain((3, m), (out, 0)) for m in (1, -1) for out in (3, 4)}
    usb_out = 3 if gains[(1, 3)][5] > gains[(1, 4)][5] else 4
    lsb_out = 7 - usb_out
    irr_usb = mixer.image_rejection((usb_out, 0), 3)
    with np.errstate(divide='ignore'):
        irr_lsb = 1 / mixer.image_rejection((lsb_out, 0), 3)
    if db == 0:
        assert irr_usb.min() > 1e20 and irr_lsb.min() > 1e20
    else:
        e = 10 ** (-db / 20)
        zt = sideband_impedances(50. / RN, 50. / RN, 50. / RN)  # every junction port sees 50 ohms
        ratio = conversion_gain(y1, zt, 1) / conversion_gain(y1, zt, -1)  # USB / LSB gain of one junction
        expected = ((1 + e) / (1 - e)) ** 2
        np.testing.assert_allclose(irr_usb, expected * ratio, rtol=1e-10)
        np.testing.assert_allclose(irr_lsb, expected / ratio, rtol=1e-10)
