"""Compare QMix against reference results from SuperMix.

SuperMix (Ward, Rice, Chattopadhyay & Zmuidzinas, 1999) is an independent
C++ implementation of the single-tone spectral-domain method (Withington &
Kollberg, 1989) with its own harmonic balance (Rice et al., 1999). The
reference data were generated with ``profile/supermix/make_reference_data.py``
using SuperMix with its Bessel truncation tightened to 1e-14.

Both codes use the same tabulated response function (stored with the data),
and all of the voltages that are evaluated lie on the table grid, so these
tests check ``qtcurrent`` and ``harmonic_balance`` only, independently of
how QMix builds its response function.

"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from qmix.circuit import EmbeddingCircuit
from qmix.harmonic_balance import harmonic_balance
from qmix.qtcurrent import qtcurrent

DATA_FILE = os.path.join(os.path.dirname(__file__), 'supermix-data', 'supermix_reference.npz')
DATA = np.load(DATA_FILE)
CURRENT_CASES = [str(name) for name in DATA['names'] if name.startswith('current')]
BALANCE_CASES = [str(name) for name in DATA['names'] if name.startswith('balance')]
MIXER_CASES = [str(name) for name in DATA['names'] if name.startswith('mixer')]

# Frequencies of the mixer cases (normalized): LO, USB, IF, LSB
F_LO, F_IF = 0.3, 0.03
F_USB, F_LSB = F_LO + F_IF, F_LO - F_IF


class TableResp(object):
    """Response function looked up from the stored table (v >= 0, mirrored).

    Raises an error for voltages that are not on the table grid.
    """

    def __init__(self, step, table):
        self.step, self.table = step, table

    def __call__(self, vbias):
        vbias = np.asarray(vbias, dtype=float)
        x = np.abs(vbias) / self.step
        idx = np.rint(x).astype(int)
        assert np.abs(x - idx).max() < 1e-6, "Voltage is not on the table grid"
        r = self.table[idx]
        return r.real + 1j * np.sign(vbias) * r.imag

    resp = __call__

    # Derivatives (for the small-signal analysis at f_if = 0): SuperMix's
    # cubic splines through the table, natural for Idc (odd, so Idc'' = 0 at
    # v = 0) and with zero slope at v = 0 for Ikk (even). The right end
    # conditions don't matter far from the end of the table.

    @property
    def _f_didc(self):
        if not hasattr(self, '_splines'):
            v = np.arange(len(self.table)) * self.step
            self._splines = (CubicSpline(v, self.table.imag, bc_type='natural'),
                             CubicSpline(v, self.table.real, bc_type=((1, 0.), (2, 0.))))
        return self._splines[0]

    @property
    def _f_dikk(self):
        self._f_didc
        return self._splines[1]

    def didc(self, vbias):
        return self._f_didc(np.abs(vbias), 1)

    def dikk(self, vbias):
        return np.sign(vbias) * self._f_dikk(np.abs(vbias), 1)


RESP = TableResp(float(DATA['v_step']), DATA['resp_table'])


def _get(case, key):
    return DATA['{}_{}'.format(case, key)]


def _circuit(case, num_p):
    vb = _get(case, 'vb')
    cct = EmbeddingCircuit(1, num_p, vb_min=vb[0], vb_max=vb[-1], vb_npts=len(vb))
    cct.freq[1] = float(_get(case, 'flo'))
    cct.vb = vb  # exact grid values (linspace can differ in the last digit)
    return cct


def _qmix_current(case, cct, vj):
    """QMix dc and ac currents, ij[p, i], for junction voltage vj[p, i]."""

    num_p = vj.shape[0] - 1
    vj3 = np.zeros((2, num_p + 1, vj.shape[1]), dtype=complex)
    vj3[1, 1:] = vj[1:]
    freq_list = [p * cct.freq[1] for p in range(num_p + 1)]
    return qtcurrent(vj3, cct, RESP, freq_list, num_b=int(_get(case, 'num_b')), verbose=False)


@pytest.mark.parametrize('case', CURRENT_CASES)
def test_tunneling_current(case):
    """Tunneling currents (dc and ac, up to 3 harmonics with arbitrary
    phases) for a given junction voltage."""

    vj, ij_smx = _get(case, 'vj'), _get(case, 'ij')
    cct = _circuit(case, vj.shape[0] - 1)
    ij = _qmix_current(case, cct, vj)

    np.testing.assert_allclose(ij, ij_smx, rtol=0, atol=1e-12)


@pytest.mark.parametrize('case', BALANCE_CASES)
def test_current_at_balanced_voltage(case):
    """Tunneling currents at SuperMix's harmonic balance solution."""

    vj_smx, ij_smx = _get(case, 'vj'), _get(case, 'ij')
    cct = _circuit(case, vj_smx.shape[0] - 1)
    ij = _qmix_current(case, cct, vj_smx)

    np.testing.assert_allclose(ij, ij_smx, rtol=0, atol=1e-12)


@pytest.mark.parametrize('case', BALANCE_CASES)
def test_harmonic_balance(case):
    """Harmonic balance with a Thevenin circuit (one vt, zt per harmonic).

    The last case (strong pumping into a large embedding impedance) only
    converges with the line search, and needs ~25 iterations."""

    vt, zt = _get(case, 'vt'), _get(case, 'zt')
    vj_smx, ij_smx = _get(case, 'vj'), _get(case, 'ij')
    num_p = len(vt) - 1
    cct = _circuit(case, num_p)
    cct.vt[1, 1:] = vt[1:]
    cct.zt[1, 1:] = zt[1:]

    vj3, _, converged = harmonic_balance(cct, RESP, num_b=int(_get(case, 'num_b')), max_it=40,
                                         stop_rerror=1e-10, verbose=False, mode='x')
    assert converged

    vj = np.zeros_like(vj_smx)
    vj[0] = cct.vb
    vj[1:] = vj3[1, 1:]
    np.testing.assert_allclose(vj, vj_smx, rtol=0, atol=1e-9)

    ij = _qmix_current(case, cct, vj)
    np.testing.assert_allclose(ij, ij_smx, rtol=0, atol=1e-9)


def _qmix_mixer_voltage(case, amp):
    """QMix multi-tone harmonic balance for a mixer case: tones LO, USB (RF,
    Thevenin voltage amp), IF[, LSB]. Harmonics p >= 2 of the weak tones are
    shorted. Returns vj[f, p, i]."""

    num_p = int(_get(case, 'num_p'))
    zt_lsb = complex(_get(case, 'zt_lsb'))
    weak = [0] * (num_p - 1)
    tones = [(F_LO, float(_get(case, 'vt_lo')), list(_get(case, 'zt_lo'))),
             (F_USB, amp, [complex(_get(case, 'zt_usb'))] + weak),
             (F_IF, 0, [complex(_get(case, 'zt_if'))] + weak)]
    if not np.isnan(zt_lsb):
        tones.append((F_LSB, 0, [zt_lsb] + weak))

    vb = _get(case, 'vb')
    cct = EmbeddingCircuit(len(tones), num_p, vb_min=vb[0], vb_max=vb[-1], vb_npts=len(vb))
    cct.vb = vb
    for f, (freq, vt, zt) in enumerate(tones, 1):
        cct.freq[f] = freq
        cct.vt[f, 1] = vt
        cct.zt[f, 1:] = zt

    num_b = tuple(int(nb) for nb in _get(case, 'num_b'))
    vj, _, converged = harmonic_balance(cct, RESP, num_b=num_b, stop_rerror=1e-11, max_it=60, verbose=False,
                                        mode='x', warm_start=True)
    assert converged
    return vj


@pytest.mark.parametrize('case', MIXER_CASES)
def test_mixer_small_signal(case):
    """Multi-tone harmonic balance of a mixer (strong LO, weak RF at the USB,
    IF driven by mixing) vs small-signal (Tucker) theory from SuperMix.

    QMix is run at two RF amplitudes and extrapolated to zero amplitude; the
    junction voltage per unit RF Thevenin voltage at each sideband must match.

    With the LSB as a tone and num_p = 1, the USB current from the LSB voltage
    comes from the mixing product 2 * LO - LSB, which needs a_LO = 2 > num_p.
    This used to be dropped (errors of up to ~50%)."""

    amp = 1e-3
    vj_1 = _qmix_mixer_voltage(case, amp)
    vj_2 = _qmix_mixer_voltage(case, 2 * amp)

    for f, sideband in enumerate(['usb', 'if', 'lsb'], 2):
        key = '{}_v_{}'.format(case, sideband)
        if key not in DATA.files:
            continue
        v_ref = DATA[key]
        v_qmix = (4 * vj_1[f, 1] / amp - vj_2[f, 1] / (2 * amp)) / 3  # Richardson extrapolation
        np.testing.assert_allclose(v_qmix, v_ref, rtol=0, atol=1e-5 * np.abs(v_ref).max(),
                                   err_msg='{} voltage'.format(sideband.upper()))


# Small-signal analysis (qmix.small_signal) -----------------------------------

YMATRIX_CASES = [str(name) for name in DATA['names'] if name.startswith('ymatrix')]


@pytest.mark.parametrize('case', YMATRIX_CASES)
def test_admittance_matrix(case):
    """Small-signal admittance matrix (Tucker theory) at SuperMix's LO state
    (LO with 1-3 harmonics) vs SuperMix's sis_basic_device::small_signal,
    also at f_if = 0 (where the IF column needs the derivatives of the
    response function)."""

    from qmix.small_signal import admittance_matrix

    num_p = int(_get(case, 'num_p'))
    cct = _circuit(case, num_p)
    vj = cct.initialize_vj()
    vj[1, 1:] = _get(case, 'vj')[1:]
    y = admittance_matrix(vj, cct, RESP, float(_get(case, 'fif')), num_b=int(_get(case, 'num_b')))

    np.testing.assert_allclose(y, _get(case, 'y'), rtol=0, atol=1e-12)


@pytest.mark.parametrize('case', MIXER_CASES)
def test_mixer_small_signal_analysis(case):
    """The mixer cases with QMix's small-signal analysis: single-tone harmonic
    balance of the LO, admittance matrix, and the sideband network, vs the
    same calculation with SuperMix."""

    from qmix.small_signal import admittance_matrix, sideband_impedances, solve_sidebands, lsb

    num_p = int(_get(case, 'num_p'))
    vb = _get(case, 'vb')
    cct = EmbeddingCircuit(1, num_p, vb_min=vb[0], vb_max=vb[-1], vb_npts=len(vb))
    cct.vb = vb
    cct.freq[1] = F_LO
    cct.vt[1, 1] = float(_get(case, 'vt_lo'))
    cct.zt[1, 1:] = _get(case, 'zt_lo')
    num_b = int(_get(case, 'num_b')[0])
    vj = harmonic_balance(cct, RESP, num_b=num_b, stop_rerror=1e-12, max_it=60, verbose=False)

    zt_lsb = complex(_get(case, 'zt_lsb'))
    # Sidebands of LO harmonics p >= 2 (and the LSB if it isn't a tone) are shorted
    weak = [0] * (num_p - 1)
    zt = sideband_impedances(complex(_get(case, 'zt_if')), [complex(_get(case, 'zt_usb'))] + weak,
                             [0 if np.isnan(zt_lsb) else zt_lsb] + weak)
    vt = np.zeros_like(zt)
    vt[len(vt) // 2 + 1] = 1.  # unit source voltage at the USB of the LO fundamental
    y = admittance_matrix(vj, cct, RESP, F_IF, num_b=num_b)
    v, _ = solve_sidebands(y, zt, vt)

    num_sb = (len(zt) - 1) // 2
    results = {'usb': v[num_sb + 1], 'if': v[num_sb], 'lsb': lsb(v, 1)}
    for sideband, v_qmix in results.items():
        key = '{}_v_{}'.format(case, sideband)
        if key in DATA.files:
            v_ref = DATA[key]
            np.testing.assert_allclose(v_qmix, v_ref, rtol=0, atol=1e-8 * np.abs(v_ref).max(),
                                       err_msg='{} voltage'.format(sideband.upper()))


NOISE_CASES = [str(name) for name in DATA['names'] if name.startswith('noise')]

# SuperMix uses the CODATA 1986 values of e, k and h; e / k differs from
# SciPy's by 6.1e-6, which shows up directly in noise temperatures. The noise
# tests run qmix.small_signal with SuperMix's constants.
SUPERMIX_CONSTANTS = SimpleNamespace(e=1.60217733e-19, k=1.380658e-23, h=6.6260755e-34)


@pytest.mark.parametrize('case', NOISE_CASES)
def test_noise(case, monkeypatch):
    """Noise of the mixer vs SuperMix: the junction's current noise
    correlation matrix (shot noise, with its thermal and quantum limits), and
    SuperMix's mixer analysis with every sideband port open (Z0): conversion
    gain from the USB and the LSB, and the noise delivered to the IF load.
    Then with the RF sidebands terminated by the (noisy, Callen-Welton) LO
    embedding impedances: the IF output noise including the embedding
    noise."""

    import qmix.network
    import qmix.small_signal as ss
    monkeypatch.setattr(ss, 'sc', SUPERMIX_CONSTANTS)
    monkeypatch.setattr(qmix.network, 'sc', SUPERMIX_CONSTANTS)  # Callen-Welton temperature

    num_p = int(_get(case, 'num_p'))
    cct = _circuit(case, num_p)
    vj = cct.initialize_vj()
    vj[1, 1:] = _get(case, 'vj')[1:]
    num_b = int(_get(case, 'num_b'))
    f_lo, f_if = float(_get(case, 'flo')), float(_get(case, 'fif'))
    temp, vgap, z0 = float(_get(case, 'temp')), float(_get(case, 'vgap')), float(_get(case, 'z0'))

    y = ss.admittance_matrix(vj, cct, RESP, f_if, num_b=num_b)
    h = ss.noise_matrix(vj, cct, RESP, f_if, temp, vgap=vgap, num_b=num_b)
    h_ref = _get(case, 'h')
    np.testing.assert_allclose(h, h_ref, rtol=0, atol=1e-12 * np.abs(h_ref).max())

    # All sideband ports open: terminated in Z0
    zt = np.full(2 * num_p + 1, z0, dtype=complex)
    for m, key in ((1, 'gain_usb'), (-1, 'gain_lsb')):
        np.testing.assert_allclose(ss.conversion_gain(y, zt, m), _get(case, key), rtol=1e-12)
    # (solving the sideband network amplifies round-off at some bias points)
    np.testing.assert_allclose(ss.output_noise(y, h, zt, vgap), _get(case, 'tout'), rtol=1e-9)

    # RF sidebands terminated by the LO embedding impedances, with noise
    zt_lo = list(_get(case, 'zt_lo'))
    zt = ss.sideband_impedances(z0, zt_lo, zt_lo)
    v_noise = ss.embedding_noise(zt, temp, f_lo, f_if, vgap)
    # (SuperMix's volt-to-frequency constant differs slightly from its e / h,
    # which limits the agreement of the embedding noise to ~1e-9)
    np.testing.assert_allclose(ss.output_noise(y, h, zt, vgap, v_noise=v_noise), _get(case, 'tout_term'), rtol=1e-7)


# Superconducting films and microstrip lines --------------------------------

LINES = np.load(os.path.join(os.path.dirname(__file__), 'supermix-data', 'supermix_lines.npz'))
LINE_CASES = list(range(len(LINES['names'])))


@pytest.mark.parametrize('k', LINE_CASES, ids=[str(n) for n in LINES['names']])
def test_microstrip(k, monkeypatch):
    """Film conductivity and surface impedance, and the characteristic
    impedance and propagation constant of microstrip lines, vs SuperMix's
    ``super_film``/``normal_film`` and ``microstrip`` classes
    (``profile/supermix/compare_lines.py``), with SuperMix's constants.

    For normal metals, the two agree to round-off. For superconductors, the
    agreement is limited by SuperMix: its integration of the Mattis-Bardeen
    integrals (errors up to ~2e-8, ~2e-6 at the gap edge; QMix agrees with the
    T = 0 closed form to ~1e-12) and, above T / Tc = 0.04, its table of the
    energy gap vs temperature (4 digits; up to ~1e-4 from BCS theory)."""

    import mattisbardeen
    import qmix.network
    import qmix.superconductor
    from qmix.network import microstrip
    from qmix.superconductor import NormalFilm, SuperconductingFilm

    constants = SimpleNamespace(e=1.60217733e-19, k=1.380658e-23, h=6.6260755e-34,
                                hbar=6.6260755e-34 / (2 * np.pi), mu_0=4e-7 * np.pi, c=299792458.)
    monkeypatch.setattr(qmix.superconductor, 'sc', constants)
    monkeypatch.setattr(mattisbardeen, 'sc', constants)
    monkeypatch.setattr(qmix.network, 'sc', constants)

    vgap, tc, rho, t1, t2, w, h, eps, tand, eps_up, tand_up, temp = LINES['case{}_inputs'.format(k)]
    freq = LINES['freq']
    if str(LINES['case{}_type'.format(k)]) == 'super':
        strip, ground = SuperconductingFilm(vgap, tc, rho, t1), SuperconductingFilm(vgap, tc, rho, t2)
        rtol = 3e-6 if temp < 0.04 * tc else 3e-4
    else:
        strip, ground = NormalFilm(rho, t1), NormalFilm(rho, t2)
        rtol = 1e-12
    zc, gamma = microstrip(freq, w, h, eps, strip=strip, ground=ground, temp=temp, tan_d=tand, eps_up=eps_up,
                           tan_up=tand_up)

    for key, value in (('sigma', strip.sigma(freq, temp)), ('zs_strip', strip.zs(freq, temp)),
                       ('zs_ground', ground.zs(freq, temp)), ('zchar', zc), ('gamma', gamma)):
        ref = LINES['case{}_{}'.format(k, key)]
        np.testing.assert_allclose(value, ref, rtol=rtol, err_msg=key)


# Passive circuit elements (qmix.network) ---------------------------------------

def qmix_element(element, z0, params, freq):
    """QMix's version of a SuperMix passive element (the cases of
    profile/supermix/compare_elements.py, which imports this function):
    returns the Network, or the inductance for 'via'."""

    import qmix.network as qn
    from qmix.superconductor import NormalFilm

    p = list(params)
    if element.startswith(('resistor', 'capacitor', 'inductor')):
        func = {'resistor': qn.resistor, 'capacitor': qn.capacitor, 'inductor': qn.inductor}[element.split('_')[0]]
        return func(freq, p[0], shunt=element.endswith('shunt'), z0=z0)
    if element.startswith('series_rlc'):
        return qn.series_rlc(freq, *p, shunt=element.endswith('shunt'), z0=z0)
    if element.startswith('parallel_rlc'):
        return qn.parallel_rlc(freq, *p, shunt=element.endswith('shunt'), z0=z0)
    simple = {'series_tee': qn.series_tee, 'circulator': qn.circulator, 'hybrid90': qn.hybrid90,
              'hybrid180': qn.hybrid180, 'power_divider': qn.power_divider}
    if element in simple:
        return simple[element](freq, z0)
    if element == 'branch':
        return qn.tee(freq, z0, int(p[0]))
    if element == 'zterm':
        return qn.load(freq, p[0] + 1j * p[1], z0)
    if element == 'yterm':
        y = p[0] + 1j * p[1]
        return qn.load(freq, np.inf if y == 0 else 1 / y, z0)
    if element == 'attenuator':
        return qn.attenuator(freq, p[0], z0)
    if element == 'time_delay':
        return qn.time_delay(freq, p[0], z0)
    if element == 'transformer':
        return qn.transformer(freq, p[0] + 1j * p[1], p[2] + 1j * p[3], z0)
    if element == 'slot_antenna':
        return qn.slot_antenna(freq, p[0] + 1j * p[1], z0)
    if element == 'twin_slot_1':
        return qn.twin_slot_antenna(qn.load(freq, p[0] + 1j * p[1], z0))
    if element == 'twin_slot_2':
        return qn.twin_slot_antenna(qn.series_rlc(freq, *p, shunt=True, z0=z0))
    if element == 'trline':
        return qn.ideal_line(freq, p[0] + 1j * p[1], p[2], p[3], p[4], z0=z0)
    if element == 'deembed':
        zc, theta, f_ref, c_out, r, ind, c = p
        inp = qn.ideal_line(freq, zc, theta, f_ref, z0=z0)
        out = qn.capacitor(freq, c_out, shunt=True, z0=z0)
        measured = inp.connect(2, qn.series_rlc(freq, r, ind, c, z0=z0), 1).connect(2, out, 1)
        return qn.deembed(measured, inp, out, z0)
    if element == 'r_waveguide':
        a, b, length, eps, tand, rho, thick = p
        wall = NormalFilm(rho, thick) if rho != 0 else None
        return qn.rectangular_waveguide_line(freq, length, a, b, z0=z0, eps_r=eps, tan_d=tand, wall=wall, temp=4.2)
    if element == 'cpw':
        width, space, height, eps, backed, length = p
        return qn.cpw_line(freq, length, width, space, height, eps, backed=bool(backed), z0=z0)
    if element == 'radial_stub':
        radius, angle, length, width, height, eps, rho, t1, t2 = p
        return qn.radial_stub(freq, radius, angle, length, width, height, eps, z0=z0, strip=NormalFilm(rho, t1),
                              ground=NormalFilm(rho, t2), temp=4.2)
    if element == 'via':
        return qn.via_inductance(*p)
    raise ValueError(element)


ELEMENTS = np.load(os.path.join(os.path.dirname(__file__), 'supermix-data', 'supermix_elements.npz'))
ELEMENT_CASES = [str(name) for name in ELEMENTS['names']]


@pytest.mark.parametrize('case', ELEMENT_CASES,
                         ids=['{}-{}'.format(c, ELEMENTS[c + '_element']) for c in ELEMENT_CASES])
def test_passive_element(case, monkeypatch):
    """S-parameters of the passive elements in qmix.network (lumped
    elements, connectors, terminations, attenuator, delay, transformer,
    circulator, hybrids, antennas, de-embedding, lines, waveguide, CPW,
    radial stub; via inductance) vs SuperMix's
    (``profile/supermix/compare_elements.py``), with SuperMix's mu_0."""

    import mattisbardeen
    import qmix.network
    import qmix.superconductor

    constants = SimpleNamespace(e=1.60217733e-19, k=1.380658e-23, h=6.6260755e-34,
                                hbar=6.6260755e-34 / (2 * np.pi), mu_0=4e-7 * np.pi, c=299792458.)
    for module in (qmix.network, qmix.superconductor, mattisbardeen):
        monkeypatch.setattr(module, 'sc', constants)

    element = str(ELEMENTS[case + '_element'])
    z0, params, freq = float(ELEMENTS[case + '_z0']), ELEMENTS[case + '_params'], ELEMENTS[case + '_freq']
    ref = ELEMENTS[case + '_s']
    out = qmix_element(element, z0, params, freq)
    if element == 'via':
        np.testing.assert_allclose(out, ref, rtol=1e-14)
    else:
        np.testing.assert_allclose(out.z0, z0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out.s, ref, rtol=0, atol=1e-13)


# Noise in networks: passive elements at different temperatures, transistors ---

def qmix_noise_network(job, z0, params, freq):
    """QMix's version of a SuperMix circuit with noise (the cases of
    profile/supermix/compare_noise_networks.py, which imports this
    function): returns the Network (with ``c``)."""

    import qmix.active as qa
    import qmix.network as qn

    p = [float(x) for x in params]
    if job == 'chain':
        t1, db, t2, zc, theta, f_ref, loss, t3, r = p
        att = qn.attenuator(freq, db, z0).passive_noise(t1)
        line = qn.ideal_line(freq, zc, theta, f_ref, loss, z0=z0).passive_noise(t2)
        shunt = qn.resistor(freq, r, shunt=True, z0=z0).passive_noise(t3)
        return att.connect(2, line, 1).connect(2, shunt, 1)
    if job == 'tee':
        t1, db1, t2, db2, t3, z_re, z_im = p
        a1 = qn.attenuator(freq, db1, z0).passive_noise(t1)
        a2 = qn.attenuator(freq, db2, z0).passive_noise(t2)
        net = a1.connect(2, qn.tee(freq, z0, 3), 1).connect(2, a2, 1)  # ports: a1.1, tee.3, a2.2
        return net.terminate(2, z_re + 1j * z_im, temp=t3)
    if job.startswith('hemt_'):
        temp, bond = p
        return qa.hemt(job[5:], freq, temp, bond_wires=bool(bond), z0=z0)
    raise ValueError(job)


NOISE_NETWORKS = np.load(os.path.join(os.path.dirname(__file__), 'supermix-data', 'supermix_noise.npz'))
NOISE_NETWORK_CASES = [str(name) for name in NOISE_NETWORKS['names']]


@pytest.mark.parametrize('case', NOISE_NETWORK_CASES,
                         ids=['{}-{}'.format(c, NOISE_NETWORKS[c + '_job']) for c in NOISE_NETWORK_CASES])
def test_noise_network(case, monkeypatch):
    """S-parameters and noise correlation matrices of circuits with noise
    (passive elements at different temperatures, connected and terminated;
    SuperMix's HEMTs) vs SuperMix (``profile/supermix/compare_noise_networks.py``),
    with SuperMix's physical constants."""

    import qmix.network

    monkeypatch.setattr(qmix.network, 'sc', SimpleNamespace(e=1.60217733e-19, k=1.380658e-23, h=6.6260755e-34,
                                                            mu_0=4e-7 * np.pi, c=299792458.))
    job = str(NOISE_NETWORKS[case + '_job'])
    z0, params, freq = float(NOISE_NETWORKS[case + '_z0']), NOISE_NETWORKS[case + '_params'], \
        NOISE_NETWORKS[case + '_freq']
    net = qmix_noise_network(job, z0, params, freq)
    np.testing.assert_allclose(net.s, NOISE_NETWORKS[case + '_s'], rtol=0, atol=1e-12)
    c_ref = NOISE_NETWORKS[case + '_c']
    np.testing.assert_allclose(net.c, c_ref, rtol=0, atol=1e-12 * np.abs(c_ref).max())


def qmix_mixer_port(vj_lo, vb, f_lo, f_if, zt_lo, temp, z0, vgap, resp=None):
    """QMix's version of SuperMix's mixer IF port with the RF sidebands
    terminated by the LO embedding impedances (``mixer::get_term_data()``;
    the cases of profile/supermix/compare_noise_networks.py): S11 at the
    reference z0 (normalized) and the noise delivered to a z0 load, in [K]."""

    import qmix.small_signal as ss
    from qmix.circuit import EmbeddingCircuit
    from qmix.qtcurrent import suggest_num_b

    resp = RESP if resp is None else resp
    num_p = len(zt_lo)
    cct = EmbeddingCircuit(1, num_p, vb_min=vb[0], vb_max=vb[-1], vb_npts=len(vb))
    cct.vb = np.array(vb, dtype=float)
    cct.freq[1] = f_lo
    vj = cct.initialize_vj()
    vj[1, 1:] = vj_lo[1:]
    num_b = suggest_num_b(vj, cct, tol=1e-15, max_b=60)[0]
    y = ss.admittance_matrix(vj, cct, resp, f_if, num_b=num_b)
    h = ss.noise_matrix(vj, cct, resp, f_if, temp, vgap=vgap, num_b=num_b)
    zt = ss.sideband_impedances(z0, list(zt_lo), list(zt_lo))
    # m_in = 0: no termination excluded but the IF load (SuperMix includes them all)
    z_out, _, v2_noise = ss.if_output(y, h, None, zt, vgap, f_lo, f_if, 0, temp_ext=temp)
    s11 = (z_out - z0) / (z_out + z0)
    c11 = v2_noise * z0 / np.abs(z_out + z0) ** 2
    return s11, c11


MIXER_PORT_CASES = [str(name) for name in NOISE_NETWORKS['mixer_names']] if 'mixer_names' in NOISE_NETWORKS else []


@pytest.mark.parametrize('case', MIXER_PORT_CASES)
def test_mixer_port(case, monkeypatch):
    """The mixer's IF output port with the RF sidebands terminated by the
    (noisy) LO embedding impedances: its reflection coefficient (output
    impedance) and output noise vs SuperMix's ``mixer::get_term_data()``,
    with SuperMix's LO state and physical constants. This is the source that
    ``receiver_noise_temperature`` connects to the IF chain."""

    import qmix.network
    import qmix.small_signal as ss
    monkeypatch.setattr(ss, 'sc', SUPERMIX_CONSTANTS)
    monkeypatch.setattr(qmix.network, 'sc', SUPERMIX_CONSTANTS)

    d = {k[len(case) + 1:]: NOISE_NETWORKS[k] for k in NOISE_NETWORKS.files if k.startswith(case + '_')}
    s11, c11 = qmix_mixer_port(d['vj_lo'], d['vb'], float(d['flo']), float(d['fif']), d['zt_lo'], float(d['temp']),
                               float(d['z0']), float(d['vgap']))
    np.testing.assert_allclose(s11, d['s11'], rtol=0, atol=1e-9)
    # (SuperMix's volt-to-frequency constant limits the embedding noise to ~1e-9, as in test_noise)
    np.testing.assert_allclose(c11, d['c11'], rtol=1e-7)


# Mixers with several ports (qmix.small_signal.mixer_network) ----------------------

def qmix_mixer_ports(job, params, vj_lo, vb, f_lo, f_if, temp, z0, vgap, rn, resp=None):
    """QMix's version of the SuperMix mixers of
    profile/supermix/compare_mixer_ports.py (``smx_mixer_ports.cc``), with
    SuperMix's LO state ``vj_lo[j, p - 1, i]`` (normalized peak phasors):
    returns the MixerNetwork (references z0, in ohms)."""

    import qmix.network as qn
    import qmix.small_signal as ss
    from qmix.circuit import MultiJunctionCircuit
    from qmix.qtcurrent import suggest_num_b

    resp = RESP if resp is None else resp
    num_j, num_p, npts = vj_lo.shape
    cct = MultiJunctionCircuit(num_j, 1, num_p, vb_min=vb[0], vb_max=vb[-1], vb_npts=npts)
    cct.vb[:] = np.array(vb, dtype=float)
    cct.freq[1] = f_lo
    vj = cct.initialize_vj()
    vj[:, 1, 1:] = vj_lo
    num_b = max(suggest_num_b(vj[j], cct.junction(j), tol=1e-15, max_b=60)[0] for j in range(num_j))
    y = ss.admittance_matrix(vj, cct, resp, f_if, num_sb=num_p, num_b=num_b)
    h = ss.noise_matrix(vj, cct, resp, f_if, temp, vgap=vgap, num_sb=num_p, num_b=num_b)

    m = np.arange(-num_p, num_p + 1)
    f_hz = np.abs(m * f_lo + f_if) * ss.sc.e * vgap / ss.sc.h
    f_rf, f_if_hz = np.sort(f_hz[m != 0]), f_hz[m == 0]
    p = [float(x) for x in params]
    if job == 'coupler':
        zc, theta, f_ref, loss, t_line, db_sig, t_sig, db_lo, t_lo, _, zc_if, theta_if, f_ref_if, loss_if, t_if = p
        rf = qn.ideal_line(f_rf, zc, theta, f_ref, loss, z0=z0).passive_noise(t_line)
        rf = rf.connect(2, qn.tee(f_rf, z0, 3), 1)  # ports: junction, tee 2, tee 3
        rf = rf.connect(2, qn.attenuator(f_rf, db_sig, z0).passive_noise(t_sig), 1)
        rf = rf.connect(2, qn.attenuator(f_rf, db_lo, z0).passive_noise(t_lo), 1)  # junction, signal, LO
        if_net = qn.ideal_line(f_if_hz, zc_if, theta_if, f_ref_if, loss_if, z0=z0).passive_noise(t_if)
    elif job == 'balanced':
        _, db_sig, t_sig, db_if, t_if = p

        def side(f, db, t):
            net = qn.hybrid180(f, z0).connect(4, qn.attenuator(f, db, z0).passive_noise(t), 1)
            return net.reorder([2, 3, 1, 4])  # junctions, sum, difference
        rf, if_net = side(f_rf, db_sig, t_sig), side(f_if_hz, db_if, t_if)
    else:  # pragma: no cover
        raise ValueError(job)

    return ss.mixer_network(y, h, rf, if_net, vgap, rn, f_lo, f_if)


MIXER_PORTS_FILE = os.path.join(os.path.dirname(__file__), 'supermix-data', 'supermix_mixer_ports.npz')
MIXER_PORTS = np.load(MIXER_PORTS_FILE) if os.path.exists(MIXER_PORTS_FILE) else None
MIXER_PORTS_CASES = [] if MIXER_PORTS is None else [str(name) for name in MIXER_PORTS['names']]


@pytest.mark.parametrize('case', MIXER_PORTS_CASES)
def test_mixer_ports(case, monkeypatch):
    """Mixers with several external ports and embedding circuits with
    elements at different temperatures (an LO coupler, a balanced mixer
    with 180 degree hybrids): the S-parameters and noise correlation
    matrices of the whole mixer vs SuperMix's ``mixer`` (with SuperMix's LO
    state and physical constants)."""

    import qmix.network
    import qmix.small_signal as ss
    monkeypatch.setattr(ss, 'sc', SUPERMIX_CONSTANTS)
    monkeypatch.setattr(qmix.network, 'sc', SUPERMIX_CONSTANTS)

    d = {k[len(case) + 1:]: MIXER_PORTS[k] for k in MIXER_PORTS.files if k.startswith(case + '_')}
    mixer = qmix_mixer_ports(str(d['job']), d['params'], d['vj_lo'], d['vb'], float(d['flo']), float(d['fif']),
                             float(d['temp']), float(d['z0']), float(d['vgap']), float(d['rn']))
    order = [mixer.port(*label) for label in d['labels']]
    s = mixer.s[:, order][:, :, order]
    c = mixer.c[:, order][:, :, order]
    np.testing.assert_allclose(s, d['s'], rtol=0, atol=1e-12)
    # (SuperMix's volt-to-frequency constant limits the noise of the terminations to ~1e-9, as in test_noise)
    np.testing.assert_allclose(c, d['c'], rtol=0, atol=1e-8 * np.abs(d['c']).max())
