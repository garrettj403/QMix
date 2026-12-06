""" Test the models of active devices (qmix.active)."""

import numpy as np
import pytest

import qmix.network as qn
from qmix.active import HEMT_MODELS, fet, hemt, transconductance

FREQ = np.array([1e9, 4e9, 8e9, 15e9])


def _y_from_s(net):
    z0 = net.z0[0, 0].real
    eye = np.eye(2)[None]
    return np.linalg.solve(eye + net.s, eye - net.s) / z0


def test_transconductance():
    """Ideal transconductance: open ports, Y21 = g exp(-j w tau), noiseless."""

    net = transconductance(FREQ, 0.05, 1e-12)
    np.testing.assert_allclose(net.s[:, 1, 0], -2 * 0.05 * 50 * np.exp(-2j * np.pi * FREQ * 1e-12))
    np.testing.assert_allclose(net.s[:, 0, 0], 1)
    assert np.all(net.c == 0)


def test_intrinsic_fet():
    """Intrinsic FET (no parasitics): the admittance matrix of the standard
    equivalent circuit, and Pospieszalski's minimum noise temperature
    (with cgd = 0, f_T = gm / 2 pi cgs)."""

    gm, cgs, rgs, rds, cgd, cds, tau = 0.08, 0.2e-12, 2., 150., 0.03e-12, 0.02e-12, 0.6e-12
    net = fet(FREQ, gm, cgs, rgs, rds, tau=tau, cgd=cgd, cds=cds, temp=10., t_drain=600.)
    w = 2 * np.pi * FREQ
    d = 1 + 1j * w * cgs * rgs
    y = np.empty((FREQ.size, 2, 2), dtype=complex)
    y[:, 0, 0] = 1j * w * cgs / d + 1j * w * cgd
    y[:, 0, 1] = -1j * w * cgd
    y[:, 1, 0] = gm * np.exp(-1j * w * tau) / d - 1j * w * cgd
    y[:, 1, 1] = 1 / rds + 1j * w * (cds + cgd)
    np.testing.assert_allclose(_y_from_s(net), y, rtol=1e-10)

    # Pospieszalski (1989): minimum noise temperature of the intrinsic device
    net = fet(FREQ, gm, cgs, rgs, rds, tau=tau, temp=10., t_drain=600.)
    tg, td = qn._callen_welton(FREQ, 10.), qn._callen_welton(FREQ, 600.)  # the resistors' noise temperatures
    t_min = qn.noise_parameters(net)[0]
    ratio = FREQ / (gm / (2 * np.pi * cgs))
    gds = 1 / rds
    expected = 2 * ratio * np.sqrt(gds * rgs * tg * td + (ratio * rgs * gds * td) ** 2) + 2 * ratio ** 2 * rgs * gds * td
    np.testing.assert_allclose(t_min, expected, rtol=1e-12)


def test_fet_passive_limit():
    """With gm = 0 and all resistors at one temperature, the FET is a
    passive network in thermal equilibrium (Bosma); the noise rises with the
    drain temperature; zero impedances are short circuits."""

    p = dict(cgs=0.2e-12, rgs=2., rds=150., cgd=0.03e-12, cds=0.02e-12, rg=0.5, rs=1., rd=2., lg=0.07e-9,
             ls=0.08e-9, ld=0.1e-9, cpg=0.01e-12, cpd=0.03e-12)
    net = fet(FREQ, 0., temp=20., **p)
    t_cw = qn._callen_welton(FREQ, 20.)[:, None, None]
    np.testing.assert_allclose(net.c, t_cw * (np.eye(2)[None] - net.s @ np.conj(net.s).transpose(0, 2, 1)),
                               atol=1e-10)
    hot = fet(FREQ, 0.07, temp=20., t_drain=800., **p)
    cold = fet(FREQ, 0.07, temp=20., t_drain=20., **p)
    assert np.all(qn.noise_parameters(hot)[0] > qn.noise_parameters(cold)[0])
    # rs = ls = 0: source grounded
    short = fet(FREQ, 0.07, cgs=0.2e-12, rgs=2., rds=np.inf, temp=4.)
    assert np.all(np.isfinite(short.s))
    # rgs = 0: the gate and the internal node merge
    merged = fet(FREQ, 0.07, cgs=0.2e-12, rgs=0., rds=100.)
    w = 2 * np.pi * FREQ
    np.testing.assert_allclose(_y_from_s(merged)[:, 0, 0], 1j * w * 0.2e-12, rtol=1e-10)
    # Ports shorted to ground or to each other
    from qmix.active import _Nodal
    ckt = _Nodal(3, FREQ)
    ckt.impedance(0, -1, 0.)
    with pytest.raises(AssertionError):
        ckt.ports(2)
    ckt = _Nodal(3, FREQ)
    ckt.impedance(0, 1, 0.)
    with pytest.raises(AssertionError):
        ckt.ports(2)


@pytest.mark.parametrize('name', HEMT_MODELS)
def test_hemt(name):
    """SuperMix's transistors: gain at a few GHz, a noise temperature of a
    few K at 4 K and much more at room temperature."""

    cold = hemt(name, FREQ, temp=4.)
    warm = hemt(name, FREQ, temp=297.)
    assert np.all(np.abs(cold.s[:, 1, 0]) > 1)
    t_cold = qn.noise_parameters(cold)[0]
    t_warm = qn.noise_parameters(warm)[0]
    assert np.all((t_cold > 0) & (t_cold < 30) & (t_warm > t_cold))
    if name.startswith('jpltrw'):
        assert not np.allclose(hemt(name, FREQ, bond_wires=False).s, cold.s)
    else:
        with pytest.raises(AssertionError):
            hemt(name, FREQ, bond_wires=False)
    with pytest.raises(AssertionError):
        hemt('unknown', FREQ)


def test_nodal_short_to_ground():
    """A zero impedance to ground merges the node into ground, whichever
    order the nodes are given in."""

    from qmix.active import _Nodal

    y1, y2 = 0.02 + 0.01j, 0.03 - 0.02j
    expected = y1 * y2 / (y1 + y2)  # y1 and y2 in series from the port to ground
    for nodes in ((-1, 2), (2, -1)):
        nodal = _Nodal(3, FREQ)
        nodal.admittance(0, 1, y1)
        nodal.impedance(*nodes, 0.)
        nodal.admittance(1, 2, y2)
        assert nodal._find(2) == -1
        y, _ = nodal.ports(1)
        np.testing.assert_allclose(y[:, 0, 0], expected, rtol=1e-12)

    # A port shorted to ground is an error
    nodal = _Nodal(2, FREQ)
    nodal.admittance(0, 1, y1)
    nodal.impedance(-1, 0, 0.)
    with pytest.raises(AssertionError):
        nodal.ports(1)
