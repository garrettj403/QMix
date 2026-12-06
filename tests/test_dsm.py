"""Test the module that simulates distributed SIS junctions and frequency
multipliers (qmix.dsm)."""

import os

import numpy as np
import pytest

import qmix
from qmix import dsm


# Parameters of the measured DSM (Nb/AlOx/Nb) ---------------------------------

DSM_PARAM = dict(L=20e-6,                    # length [m]
                 W=1e-6,                     # width [m]
                 N=40,                       # number of segments
                 dw=450e-9,                  # wiring layer thickness [m]
                 dg=250e-9,                  # ground layer thickness [m]
                 di=0.85e-9,                 # insulation barrier thickness [m]
                 Cs=0.3 / np.log(0.8 * 40),  # specific capacitance [F/m^2]
                 T=4.,                       # temperature [K]
                 Vgap=2.83e-3)               # gap voltage of the films [V]
NB_PARAM = dict(condn=1.57e7,                # normal-state conductivity [S/m]
                Tc=9.2)                      # critical temperature [K]
CIRCUIT_PARAM = dict(Vg=3.17e-3,             # generator voltage [V]
                     Zg=1.48 + 1j * 1.36,    # generator impedance [ohms]
                     ZL=2.3)                 # load impedance [ohms]
EXP_PARAM = dict(v_fmt='V', i_fmt='A', filter_nwind=11, i_multiplier=0.5,
                 voffset=0, ioffset=0, verbose=False, skip_header=0, area=20)

# DC I-V curve (used to initialize embedding circuits)
_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp-data', 'dsm-dciv.csv')
_data = np.genfromtxt(_path, delimiter=',')
DCIV = qmix.exp.DCData(_data, v_smear=0.018, **EXP_PARAM)


def test_embedding_circuit_properties():
    """Check the electrical properties of the embedding circuit."""

    cct = dsm.initialize_cct(DCIV, 100e9)

    # Check electrical properties
    assert cct.fgap / 1e9 == pytest.approx(DCIV.fgap / 1e9)
    assert cct.rn == DCIV.rn
    assert cct.vgap == DCIV.vgap

    # Check absolute values
    assert cct.vgap * 1e3 == pytest.approx(2.9, abs=0.1)
    assert cct.rn == pytest.approx(1.60, abs=0.05)
    assert cct.fgap / 1e9 == pytest.approx(700, abs=50)

    # Check photon voltage
    assert cct.vph[1] == pytest.approx(0.14, abs=0.01)


# Small, fast DSJ problem for the solver tests
_VB = np.linspace(0.2, 1.4, 7) * DCIV.vgap
_KW = {**DSM_PARAM, **NB_PARAM, **CIRCUIT_PARAM, 'N': 20, 'num_it': 30,
       'verbose': False}


def _solve(**kw):
    return dsm.solve_dsj(DCIV, DCIV.resp_smear, 93e9, _VB, **{**_KW, **kw})


def test_qtc_third_harmonic():
    """With no voltage at the third harmonic, adding it to the embedding
    circuit doesn't change the other tunneling currents."""

    cct2 = dsm.initialize_cct(DCIV, 93e9, Vb=_VB)
    cct3 = dsm.initialize_cct(DCIV, 93e9, Vb=_VB, num_p=3)
    assert cct3.num_p == 3
    assert cct3.comment[1][3] == 'Tripled'

    v1, v2 = 1e-3, 1e-4 * np.exp(0.7j)
    i2 = dsm.calculate_qtc(cct2, DCIV.resp_smear, v1, v2, num_b=20)
    i3 = dsm.calculate_qtc(cct3, DCIV.resp_smear, vj_val=(v1, v2, 0.),
                           num_b=20)
    assert len(i2) == 3 and len(i3) == 4
    for a, b in zip(i2, i3):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)

    # The non-linearity generates a third-harmonic current
    assert np.abs(i3[3]).max() > 0.01 * np.abs(i3[1]).max()

    with pytest.raises(ValueError):
        dsm.calculate_qtc(cct2, DCIV.resp_smear, vj_val=(v1, v2, 0.))


def test_solve_dsj_third_harmonic():
    """Solve the DSJ with the third harmonic included."""

    V2, I2, idc2, p2, m2 = _solve(output='W')
    V3, I3, idc3, p3, m3 = _solve(output='W', num_p=3, ZL=(2.3, 2.3))
    assert m2.all() and m3.all()

    # Shapes are indexed by harmonic; num_p=2 output is unchanged
    assert V2.shape == I2.shape == (3, 21, 7) and p2.shape == (7,)
    assert V3.shape == I3.shape == (4, 21, 7) and p3.shape == (4, 7)
    assert np.isnan(p3[:2]).all() and (p3[2:] > 0).all()

    # The third harmonic is a perturbation: it changes the second-harmonic
    # power and the DC current, but only a little
    assert np.abs(10 * np.log10(p3[2] / p2)).max() < 2.
    np.testing.assert_allclose(idc3, idc2, atol=0.01 * idc2.max())
    assert p3[3].max() < p3[2].max()

    # A single ZL is used at every harmonic
    _, _, _, p3b, _ = _solve(output='W', num_p=3, ZL=2.3)
    np.testing.assert_allclose(p3b, p3)

    # The num_p=2 solution can be used as the initial guess
    *_, m = _solve(num_p=3, ZL=(2.3, 2.3), V0=(V2[1, 0], V2[2, 0]))
    assert m.all()


def test_solve_dsj_short_load():
    """A short circuit at the third harmonic converges and absorbs ~no
    power, even though its voltage is only zero to within the tolerance."""

    V, I, _, p, m = _solve(output='W', num_p=3, ZL=(2.3, 1e-9))
    assert m.all()
    assert np.abs(V[3, -1]).max() < 1e-5 * np.abs(V[1, -1]).max()
    assert np.abs(I[3, -1]).min() > 0
    assert (p[3] < 1e-15).all()


def test_solve_dsj_bad_arguments():
    with pytest.raises(ValueError):
        _solve(num_p=1)
    with pytest.raises(ValueError):
        _solve(num_p=3, ZL=(1., 2., 3.))
    with pytest.raises(ValueError):
        _solve(output='dB')
    with pytest.raises(ValueError):
        _solve(V0=(1e-3, 1e-4, 1e-5))  # more harmonics than num_p
    with pytest.raises(ValueError):
        dsm.initialize_cct(DCIV, 93e9, Vb=_VB[[0, 1, 3]])  # not evenly spaced


def test_solve_dsj_output_units():
    """The output power in each unit is the same power."""

    out_w = _solve(output='W')
    p_w = out_w[3]
    assert (p_w > 0).all()
    for unit, expected in (('mW', p_w * 1e3), ('dBm', 10 * np.log10(p_w * 1e3)), ('dBW', 10 * np.log10(p_w))):
        out = _solve(output=unit)
        np.testing.assert_allclose(out[3], expected, rtol=1e-12)
        for a, b in zip(out[:3] + out[4:], out_w[:3] + out_w[4:]):  # V, I, idc, mask don't depend on the unit
            np.testing.assert_array_equal(a, b)


def test_solve_dsj_num_b_warning():
    with pytest.warns(UserWarning, match="num_b"):
        _solve(num_b=10, num_it=3)


@pytest.mark.parametrize("processes", [1, 2])
def test_solve_dsj_sweep(processes, monkeypatch):
    """A sweep gives the same results as separate solves, in order (serially
    and in worker processes), and restores the thread variables."""

    monkeypatch.setenv('OMP_NUM_THREADS', '3')
    monkeypatch.delenv('MKL_NUM_THREADS', raising=False)
    sweep = [{'ZL': 2.0}, {'ZL': 2.6, 'freq1': 95e9}]
    kw = {k: v for k, v in _KW.items() if k != 'ZL'}
    results = dsm.solve_dsj_sweep(DCIV, DCIV.resp_smear, 93e9, _VB, sweep, processes=processes, ZL=99.,
                                  output='W', **kw)
    assert len(results) == len(sweep)
    for res, params in zip(results, sweep):
        freq1 = params.get('freq1', 93e9)
        expected = dsm.solve_dsj(DCIV, DCIV.resp_smear, freq1, _VB, **{**kw, 'ZL': params['ZL'], 'output': 'W'})
        for a, b in zip(res, expected):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-20)
    assert os.environ['OMP_NUM_THREADS'] == '3'
    assert 'MKL_NUM_THREADS' not in os.environ
