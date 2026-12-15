""" Test the S-parameter networks (qmix.network) against analytic circuits."""

import numpy as np
import scipy.constants as sc
import pytest

from qmix.circuit import EmbeddingCircuit, MultiJunctionCircuit
from qmix.network import (Network, embedding_impedance, impedance_matrix, microstrip, microstrip_line, read_touchstone,
                          set_thevenin, tee, thevenin, transmission_line)
from qmix.superconductor import NormalFilm, SuperconductingFilm

FREQ = np.linspace(1e9, 300e9, 300)


def _line(zc, length, freq=FREQ, eps=1., loss=0.):
    """Transmission line (characteristic impedance zc, length in m), with
    reference impedance zc at both ports."""
    beta = 2 * np.pi * freq * np.sqrt(eps) / 299792458. * (1 - 1j * loss)
    t = np.exp(-1j * beta * length)
    s = np.zeros((freq.size, 2, 2), dtype=complex)
    s[:, 0, 1] = s[:, 1, 0] = t
    return Network(freq, s, zc), beta


def _zin_line(zc, beta, length, z_load):
    tan = np.tan(beta * length)
    return zc * (z_load + 1j * zc * tan) / (zc + 1j * z_load * tan)


def _random_network(n, seed=1, nf=5):
    rng = np.random.default_rng(seed)
    s = (rng.normal(size=(nf, n, n)) + 1j * rng.normal(size=(nf, n, n))) * 0.3
    return Network(np.linspace(1e9, 5e9, nf), s, 50.)


def _z_matrix(ntwk):
    """Impedance matrix (power waves)."""
    out = []
    for s, g in zip(ntwk.s, ntwk.z0):
        f = np.diag(1 / (2 * np.sqrt(g.real)))
        sp = np.linalg.inv(f) @ s @ f
        out.append(np.linalg.solve(np.eye(len(g)) - sp, np.diag(np.conj(g)) + sp @ np.diag(g)))
    return np.array(out)


def test_line_impedance():
    """Terminated line, renormalized to 50 ohms, vs the textbook formula."""

    zc, length, z_load = 30., 2.3e-3, 12. - 7j
    line, beta = _line(zc, length, loss=0.01)
    line50 = line.renormalize(50.)
    assert np.allclose(line50.z0, 50.)
    z_in = line50.terminate(2, z_load).impedance(1)
    np.testing.assert_allclose(z_in, _zin_line(zc, beta, length, z_load), rtol=1e-12)
    np.testing.assert_allclose(line50.impedance(1, {2: z_load}), z_in, rtol=1e-12)

    # Open circuit and short circuit
    np.testing.assert_allclose(line50.impedance(1, {2: 0.}), _zin_line(zc, beta, length, 0.), rtol=1e-10)
    np.testing.assert_allclose(line50.impedance(1, {2: np.inf}), -1j * zc / np.tan(beta * length), rtol=1e-9)

    # Unlisted ports are matched (here: to the reference impedance of the line itself)
    np.testing.assert_allclose(line.impedance(1), zc, rtol=1e-12)


def test_renormalize():
    """Renormalizing preserves the impedance matrix and is reversible,
    including complex reference impedances."""

    ntwk = _random_network(3)
    z0_new = np.array([25., 75. + 10j, 13.3 - 2j])
    new = ntwk.renormalize(z0_new)
    np.testing.assert_allclose(_z_matrix(new), _z_matrix(ntwk), rtol=1e-10)
    np.testing.assert_allclose(new.renormalize(50.).s, ntwk.s, atol=1e-12)

    # Per-frequency reference impedances
    z0_f = np.linspace(20, 80, 5)[:, None] * np.ones(3)
    np.testing.assert_allclose(_z_matrix(ntwk.renormalize(z0_f)), _z_matrix(ntwk), rtol=1e-10)


def test_connect():
    """Two lines connected = one long line; mismatched references are
    handled; port order of the result."""

    zc, l1, l2 = 30., 1.1e-3, 0.7e-3
    line1, beta = _line(zc, l1)
    line2, _ = _line(zc, l2)
    both = line1.renormalize(50.).connect(2, line2.renormalize([75., 20.]), 1)
    z_in = both.impedance(1, {2: 10.})
    np.testing.assert_allclose(z_in, _zin_line(zc, beta, l1 + l2, 10.), rtol=1e-10)
    np.testing.assert_allclose(both.z0[:, 1], 20.)

    # Three-port tee from a random network: connecting a load via a line = terminating
    # with the transformed load
    tee = _random_network(3, nf=FREQ.size)
    tee.freq = FREQ
    z_load = 40. + 5j
    via_line = tee.connect(2, line1.renormalize(50.), 1).terminate(3, z_load)  # ports: 1, 3(tee)
    direct = tee.terminate(2, _zin_line(zc, beta, l1, z_load))
    np.testing.assert_allclose(via_line.s, direct.s, atol=1e-12)

    with pytest.raises(AssertionError):
        line1.connect(2, _random_network(2), 1)


def test_connect_below_cutoff():
    """Ports with imaginary reference impedances (waveguide below cutoff) are
    connected directly, and the other ports are not renormalized."""

    a, b = _random_network(2, seed=3), _random_network(2, seed=4)
    a.z0[:, 1] = b.z0[:, 0] = 0.2j
    a.z0[:, 0] = 30j
    both = a.connect(2, b, 1)
    np.testing.assert_allclose(both.z0[:, 0], 30j)
    # Direct connection: same as with real references of any (equal) value
    a.z0[:, 1] = b.z0[:, 0] = 50.
    a.z0[:, 0] = 50.
    np.testing.assert_allclose(both.s, a.connect(2, b, 1).s, atol=1e-12)
    assert np.isfinite(both.s).all()


def test_embedding_impedance():
    """Junction capacitance in parallel; interpolation between frequencies;
    range check."""

    zc, length = 20., 3e-3
    line, beta = _line(zc, length)
    cap = 100e-15
    z_emb = embedding_impedance(line.renormalize(50.), 1, cap=cap, terminations={2: 50.})
    f = np.array([100e9, 222.2e9])
    z_line = _zin_line(zc, 2 * np.pi * f / 299792458., length, 50.)
    expected = 1 / (1 / z_line + 2j * np.pi * f * cap)
    np.testing.assert_allclose(z_emb(f), expected, rtol=2e-4)
    np.testing.assert_allclose(z_emb(FREQ[10]), 1 / (1 / _zin_line(zc, beta[10], length, 50.)
                                                     + 2j * np.pi * FREQ[10] * cap), rtol=1e-12)
    with pytest.raises(ValueError):
        z_emb(400e9)


def test_interpolate():

    line, _ = _line(30., 1e-3)
    new = line.interpolate([10e9, 20.5e9])
    assert new.s.shape == (2, 2, 2)
    np.testing.assert_allclose(new.s[0], line.s[np.argmin(abs(FREQ - 10e9))], atol=1e-12)
    with pytest.raises(ValueError):
        line.interpolate(0.5e9)


@pytest.mark.parametrize("fmt", ['MA', 'DB', 'RI'])
def test_read_touchstone(tmp_path, fmt):
    """Write networks in each format and read them back (2-port column order,
    multi-line 3-port records, option line)."""

    for n in (2, 3):
        ntwk = _random_network(n, seed=n)
        lines = ['! test file', '# MHz S {} R 75'.format(fmt)]
        for f, s in zip(ntwk.freq, ntwk.s):
            vals = s.T.flatten() if n == 2 else s.flatten()
            if fmt == 'MA':
                pairs = [(abs(v), np.angle(v, deg=True)) for v in vals]
            elif fmt == 'DB':
                pairs = [(20 * np.log10(abs(v)), np.angle(v, deg=True)) for v in vals]
            else:
                pairs = [(v.real, v.imag) for v in vals]
            nums = ['{:.15e} {:.15e}'.format(*p) for p in pairs]
            if n == 2:
                lines.append('{:.6f} '.format(f / 1e6) + ' '.join(nums) + ' ! comment')
            else:
                for row in range(n):
                    prefix = '{:.6f} '.format(f / 1e6) if row == 0 else '   '
                    lines.append(prefix + ' '.join(nums[row * n:(row + 1) * n]))
        path = tmp_path / 'test.s{}p'.format(n)
        path.write_text('\n'.join(lines) + '\n')
        new = read_touchstone(str(path))
        np.testing.assert_allclose(new.freq, ntwk.freq)
        np.testing.assert_allclose(new.s, ntwk.s, atol=1e-12)
        np.testing.assert_allclose(new.z0, 75.)


def test_read_touchstone_hfss_port_impedance(tmp_path):
    """HFSS files that are not renormalized: per-frequency port impedances in
    comments, no R in the option line."""

    text = """! Exported from HFSS
# GHZ S MA
! Modal data exported
1.0 0.5 10 0.1 20 0.1 20 0.4 30
! Gamma  !      1 0 2 0
! Port Impedance  288.4 0 60.7 -0.003
2.0 0.6 11 0.2 21 0.2 21 0.3 31
! Gamma  !      1 0 2 0
! Port Impedance  280.0 0 60.0 -0.002
"""
    path = tmp_path / 'hfss.s2p'
    path.write_text(text)
    ntwk = read_touchstone(str(path))
    np.testing.assert_allclose(ntwk.z0, [[288.4, 60.7 - 0.003j], [280., 60. - 0.002j]])
    np.testing.assert_allclose(ntwk.s[1, 0, 1], 0.2 * np.exp(1j * np.deg2rad(21)))

    # Renormalized files keep the R of the option line
    path.write_text(text.replace('# GHZ S MA', '# GHZ S MA R 50'))
    np.testing.assert_allclose(read_touchstone(str(path)).z0, 50.)

    with pytest.raises(ValueError):
        path.write_text(text.replace('# GHZ S MA', '# GHZ Y MA'))
        read_touchstone(str(path))
    path.write_text(text)
    with pytest.raises(AssertionError):
        read_touchstone(str(path), num_ports=3)


def test_thevenin_matched_line():
    """Source through a matched line: Z_T = Z_c and |V_T|^2 / (8 Z_c) = P,
    with the phase delay of the line."""

    zc, length, power = 50., 3.1e-3, 40e-9
    line, beta = _line(zc, length)
    f = FREQ[10:20]
    vt, zt = thevenin(line, f, port=2, source_port=1, power=power, phase=0.3)
    np.testing.assert_allclose(zt, zc, rtol=1e-10)
    v_expected = 2 * np.sqrt(zc) * np.sqrt(2 * power) * np.exp(0.3j) * np.exp(-1j * beta[10:20] * length)
    np.testing.assert_allclose(vt, v_expected, rtol=1e-9)
    np.testing.assert_allclose(np.abs(vt) ** 2 / (8 * zc), power, rtol=1e-9)

    # No source
    vt, zt = thevenin(line, f, port=2)
    assert np.all(vt == 0)


@pytest.mark.parametrize("port,source,other", [(1, 3, 2), (3, 1, 2), (2, 3, 1)])
def test_thevenin_vs_circuit(port, source, other):
    """Random 3-port with complex reference impedances: the Thevenin
    equivalent vs solving the circuit from the impedance matrix (generator
    with internal impedance Z_ref at the source port, a load at the third
    port, the junction port open)."""

    ntwk = _random_network(3, seed=4).renormalize(np.array([25. + 3j, 75. - 10j, 13.3]))
    z_load, power = 7. - 4j, 1e-6
    vt, zt = thevenin(ntwk, ntwk.freq, port, source, power=power, terminations={other: z_load})
    np.testing.assert_allclose(zt, ntwk.impedance(port, {other: z_load}), rtol=1e-10)
    z_mat = _z_matrix(ntwk)
    j, s_, o = port - 1, source - 1, other - 1
    for k, z in enumerate(z_mat):  # Z_T: source replaced by its internal impedance
        zo = z[[s_, o]][:, [s_, o]] + np.diag([ntwk.z0[k, s_], z_load])
        x = np.linalg.solve(zo, -z[[s_, o], j])
        np.testing.assert_allclose(zt[k], z[j, j] + z[j, [s_, o]] @ x, rtol=1e-9)

    for k, z in enumerate(z_mat):
        zg = ntwk.z0[k, s_]
        vg = np.sqrt(8 * power * zg.real)
        # Unknown currents I_s, I_o (I_j = 0): V_s = vg - zg I_s, V_o = -z_load I_o
        a = np.array([[z[s_, s_] + zg, z[s_, o]], [z[o, s_], z[o, o] + z_load]])
        i_s, i_o = np.linalg.solve(a, [vg, 0.])
        v_open = z[j, s_] * i_s + z[j, o] * i_o
        np.testing.assert_allclose(vt[k], v_open, rtol=1e-9)


def test_thevenin_capacitance_and_set_thevenin():
    """Junction capacitance in parallel; set_thevenin normalizes and keeps the
    available power."""

    zc, length, power, cap = 20., 1.7e-3, 25e-9, 100e-15
    line, beta = _line(zc, length)
    f = 230e9
    vt0, zt0 = thevenin(line, f, 2, 1, power=power)
    vt, zt = thevenin(line, f, 2, 1, power=power, cap=cap)
    np.testing.assert_allclose(zt, 1 / (1 / zt0 + 2j * np.pi * f * cap), rtol=1e-12)
    np.testing.assert_allclose(vt, vt0 * zt / zt0, rtol=1e-12)
    np.testing.assert_allclose(zt, embedding_impedance(line, 2, cap=cap)(f), rtol=1e-12)

    cct = EmbeddingCircuit(1, 2, vgap=2.8e-3, rn=14.)
    cct.freq[1] = f / 2 / cct.fgap  # p = 2 is at 230 GHz
    vt_n, zt_n = set_thevenin(cct, line, f=1, p=2, port=2, source_port=1, power=power)
    np.testing.assert_allclose(vt_n * cct.vgap, vt0, rtol=1e-12)
    np.testing.assert_allclose(zt_n * cct.rn, zt0, rtol=1e-12)
    np.testing.assert_allclose(cct.available_power(1, 2), power, rtol=1e-9)

    with pytest.raises(AssertionError):
        thevenin(line, f, 2, 2, power=power)          # source at the junction port
    with pytest.raises(AssertionError):
        thevenin(line, f, 2, power=power)             # power without a source
    with pytest.raises(AssertionError):
        set_thevenin(EmbeddingCircuit(1, 1), line, source_port=1)  # no vgap / rn
    with pytest.raises(ValueError):
        thevenin(line, 500e9, 2, 1, power=power)      # outside the frequency range


def test_terminations_complex_reference():
    """Loads at ports with complex reference impedances vs the impedance
    matrix (this used to use the conjugate reference impedance)."""

    ntwk = _random_network(3, seed=4).renormalize(np.array([25. + 3j, 75. - 10j, 13.3 - 6j]))
    zl2, zl3 = 7. - 4j, 30. + 12j
    zin = ntwk.impedance(1, {2: zl2, 3: zl3})
    zin_t = ntwk.terminate(3, zl3).terminate(2, zl2).impedance(1)
    for k, z in enumerate(_z_matrix(ntwk)):
        x = np.linalg.solve(z[1:, 1:] + np.diag([zl2, zl3]), -z[1:, 0])
        np.testing.assert_allclose(zin[k], z[0, 0] + z[0, 1:] @ x, rtol=1e-10)
        np.testing.assert_allclose(zin_t[k], zin[k], rtol=1e-10)

    # Matched (unlisted) ports are terminated by their reference impedance
    np.testing.assert_allclose(ntwk.impedance(1), ntwk.impedance(1, {2: 75. - 10j, 3: 13.3 - 6j}), rtol=1e-12)


def test_thevenin_source_below_cutoff():
    """No source power below the cutoff of a waveguide port (imaginary
    reference impedance); above cutoff it works."""

    line, _ = _line(50., 2e-3)
    z0 = np.ones((FREQ.size, 2), dtype=complex) * 50.
    z0[FREQ < 100e9, 0] = 300j  # port 1 below cutoff
    ntwk = Network(line.freq, line.s, z0)
    with pytest.raises(ValueError):
        thevenin(ntwk, 50e9, port=2, source_port=1, power=1e-9)
    vt, zt = thevenin(ntwk, 200e9, port=2, source_port=1, power=1e-9)
    np.testing.assert_allclose(np.abs(vt) ** 2 / (8 * zt.real), 1e-9, rtol=1e-6)


def test_thevenin_multiple_ports_vs_circuit():
    """Several junction ports (random 4-port with complex reference
    impedances): the multi-port Thevenin equivalent vs solving the circuit
    from the impedance matrix (junction ports open, generator with internal
    impedance Z_ref at the source port, a load at the other port)."""

    ntwk = _random_network(4, seed=7).renormalize(np.array([25. + 3j, 75. - 10j, 13.3, 40. + 20j]))
    ports, source, other, z_load, power, phase = [3, 1], 4, 2, 7. - 4j, 1e-6, 0.4
    vt, zt = thevenin(ntwk, ntwk.freq, ports, source, power=power, phase=phase, terminations={other: z_load})
    assert vt.shape == (ntwk.freq.size, 2) and zt.shape == (ntwk.freq.size, 2, 2)
    jj, oo = [p - 1 for p in ports], [source - 1, other - 1]
    for k, z in enumerate(_z_matrix(ntwk)):
        zg = ntwk.z0[k, source - 1]
        z_oo = z[oo][:, oo] + np.diag([zg, z_load])
        z_th = z[jj][:, jj] - z[jj][:, oo] @ np.linalg.solve(z_oo, z[oo][:, jj])
        np.testing.assert_allclose(zt[k], z_th, rtol=1e-9)
        vg = np.sqrt(8 * power * zg.real) * np.exp(1j * phase)
        i_o = np.linalg.solve(z_oo, [vg, 0.])
        np.testing.assert_allclose(vt[k], z[jj][:, oo] @ i_o, rtol=1e-9)

    # One port in a list: the same as the single-port function
    for port in (1, 3):
        vt_1, zt_1 = thevenin(ntwk, 2.2e9, [port], source, power=power, cap=3e-12, terminations={other: z_load})
        vt_s, zt_s = thevenin(ntwk, 2.2e9, port, source, power=power, cap=3e-12, terminations={other: z_load})
        np.testing.assert_allclose(vt_1, [vt_s], rtol=1e-12)
        np.testing.assert_allclose(zt_1, [[zt_s]], rtol=1e-12)

    # Junction capacitances in parallel with the junction ports
    cap, f = np.array([2e-12, 5e-12]), 3.1e9
    vt_0, zt_0 = thevenin(ntwk, f, ports, source, power=power)
    vt_c, zt_c = thevenin(ntwk, f, ports, source, power=power, cap=cap)
    y = np.linalg.inv(zt_0) + np.diag(2j * np.pi * f * cap)
    np.testing.assert_allclose(zt_c, np.linalg.inv(y), rtol=1e-10)
    np.testing.assert_allclose(vt_c, np.linalg.inv(y) @ np.linalg.solve(zt_0, vt_0), rtol=1e-10)

    # No source
    vt_n, zt_n = thevenin(ntwk, f, ports)
    np.testing.assert_equal(vt_n, 0.)
    np.testing.assert_allclose(zt_n, thevenin(ntwk, f, ports, source, power=power)[1], rtol=1e-12)

    with pytest.raises(AssertionError):
        thevenin(ntwk, f, [1, 1])                       # the same port twice
    with pytest.raises(AssertionError):
        thevenin(ntwk, f, [1, 2], 2, power=power)       # source at a junction port
    with pytest.raises(ValueError), np.errstate(invalid='ignore'):
        thevenin(ntwk.renormalize(np.array([1j, 50., 50., 50.])), f, [1, 2])  # invalid junction reference


def test_set_thevenin_multiple_junctions():
    """Two identical junctions in parallel, fed through an ideal tee from a
    source: the harmonic balance gives the same voltage as one junction with
    twice the area."""

    from qmix.harmonic_balance import harmonic_balance
    from qmix.respfn import RespFnPolynomial

    freq = np.linspace(200e9, 260e9, 4)
    s_tee = np.full((4, 3, 3), 2 / 3, dtype=complex)
    s_tee[:, [0, 1, 2], [0, 1, 2]] = -1 / 3
    tee = Network(freq, s_tee, 10.)
    power, cap = 30e-9, 50e-15

    cct = MultiJunctionCircuit(2, 1, 1, vb_npts=41, vgap=2.8e-3, rn=14.)
    cct.freq[1] = 230e9 / cct.fgap
    vt, zt = set_thevenin(cct, tee, port=[1, 2], source_port=3, power=power, cap=[cap, cap])
    assert vt.shape == (2,) and zt.shape == (2, 2)
    np.testing.assert_allclose(cct.vt[:, 1, 1], vt)
    single = EmbeddingCircuit(1, 1, vb_npts=41, vgap=2.8e-3, rn=7.)  # two junctions in parallel: Rn / 2
    single.freq[1] = cct.freq[1]
    set_thevenin(single, tee.terminate(2, np.inf), port=1, source_port=2, power=power, cap=2 * cap)
    np.testing.assert_allclose(single.available_power(), power, rtol=1e-9)

    resp = RespFnPolynomial(50, verbose=False)
    vj = harmonic_balance(cct, resp, 15, stop_rerror=1e-6, verbose=False)
    vj_1 = harmonic_balance(single, resp, 15, stop_rerror=1e-6, verbose=False)
    np.testing.assert_allclose(vj[0], vj_1, rtol=0, atol=1e-6)
    np.testing.assert_allclose(vj[1], vj_1, rtol=0, atol=1e-6)

    with pytest.raises(AssertionError):
        set_thevenin(cct, tee, port=1, source_port=3, power=power)  # need a port per junction


def test_impedance_matrix():
    """Impedance matrix of several ports vs the Z-matrix (other ports
    terminated), with capacitances in parallel; only frequencies where all
    ports have valid references are used."""

    ntwk = _random_network(4, seed=11).renormalize(np.array([25. + 3j, 75. - 10j, 13.3, 40. + 20j]))
    ports, z_load = [4, 1, 3], 9. + 2j
    z = impedance_matrix(ntwk, ntwk.freq, ports, terminations={2: z_load})
    kk = [p - 1 for p in ports]
    for k, zf in enumerate(_z_matrix(ntwk)):
        expected = zf[kk][:, kk] - np.outer(zf[kk, 1], zf[1, kk]) / (zf[1, 1] + z_load)
        np.testing.assert_allclose(z[k], expected, rtol=1e-9)

    f, cap = 2.5e9, np.array([1e-12, 0., 4e-12])
    z0 = impedance_matrix(ntwk, f, ports)
    zc = impedance_matrix(ntwk, f, ports, cap=cap)
    np.testing.assert_allclose(zc, np.linalg.inv(np.linalg.inv(z0) + np.diag(2j * np.pi * f * cap)), rtol=1e-10)
    np.testing.assert_allclose(impedance_matrix(ntwk, f, [1], cap=2e-12)[0, 0],
                               embedding_impedance(ntwk, 1, cap=2e-12)(f), rtol=1e-10)

    # Port 2 below cutoff at the lowest frequency: only the others are used
    z0_ref = ntwk.z0.copy()
    z0_ref[0, 1] = 30j
    cut = Network(ntwk.freq, ntwk.s, z0_ref)
    impedance_matrix(cut, 3e9, [1, 2])
    with pytest.raises(ValueError):
        impedance_matrix(cut, 1.2e9, [1, 2])
    with pytest.raises(AssertionError):
        impedance_matrix(ntwk, f, [1, 1])


# Circuit elements -------------------------------------------------------------

def test_transmission_line():
    """Lines from zc and gamma: matched lossless line, a lossy line with a
    complex zc vs its Z-matrix, and the old ideal line."""

    zc, length = 30., 2.3e-3
    ideal, beta = _line(zc, length, eps=4.)
    line = transmission_line(FREQ, zc, 1j * beta, length)
    np.testing.assert_allclose(line.s, ideal.s, atol=1e-15)
    np.testing.assert_allclose(line.z0, zc)

    # Lossy line with a complex characteristic impedance: Z11 = zc coth(gl), Z21 = zc / sinh(gl)
    zc = 20. - 3j * FREQ / FREQ.max()
    gamma = 0.1 * beta + 1j * beta
    line = transmission_line(FREQ, zc, gamma, length)
    z = _z_matrix(line)
    gl = gamma * length
    np.testing.assert_allclose(z[:, 0, 0], zc / np.tanh(gl), rtol=1e-10)
    np.testing.assert_allclose(z[:, 1, 1], zc / np.tanh(gl), rtol=1e-10)
    np.testing.assert_allclose(z[:, 1, 0], zc / np.sinh(gl), rtol=1e-10)
    np.testing.assert_allclose(z[:, 0, 1], zc / np.sinh(gl), rtol=1e-10)
    # Terminated in zc: input impedance zc
    np.testing.assert_allclose(line.impedance(1, {2: zc}), zc, rtol=1e-12)
    # Passive: singular values of S below 1
    assert np.linalg.svd(line.s, compute_uv=False).max() < 1

    # Other reference impedances
    line50 = transmission_line(FREQ, zc, gamma, length, z0=50.)
    np.testing.assert_allclose(line50.z0, 50.)
    np.testing.assert_allclose(_z_matrix(line50), z, rtol=1e-10)


def test_tee():
    """Ideal tee: the other two ports in parallel."""

    t = tee(FREQ, 50.)
    assert t.num_ports == 3
    np.testing.assert_allclose(t.impedance(1, {2: 30., 3: 70. - 5j}), 1 / (1 / 30. + 1 / (70. - 5j)), rtol=1e-12)
    np.testing.assert_allclose(t.impedance(2), 25., rtol=1e-12)
    t4 = tee(FREQ[:3], 10., num_ports=4)
    np.testing.assert_allclose(t4.impedance(1), 10. / 3, rtol=1e-12)


def test_microstrip():
    """Microstrip lines: lossless with perfect conductors, dispersion,
    kinetic inductance of superconducting films (Swihart's parallel-plate
    formula for a wide line), loss above the gap, and normal metal loss."""

    freq = np.array([1e9, 100e9, 300e9, 1e12])
    zc, gamma = microstrip(freq, 1e-3, 1e-3, 4., thickness=1e-6)
    np.testing.assert_equal(gamma.real, 0)
    np.testing.assert_equal(zc.imag, 0)
    eps_eff = (gamma.imag * 299792458. / (2 * np.pi * freq)) ** 2
    assert eps_eff[0] == pytest.approx(2.92, abs=0.02)  # w = h, eps 4: textbook ~2.9
    assert zc[0] == pytest.approx(74., rel=0.03)        # textbook ~73-74 ohm
    assert np.all(np.diff(eps_eff) > 0) and eps_eff[-1] < 4  # dispersion: eps_eff -> eps_r

    # Wide superconducting line at low frequency: (beta / beta_0)^2 = 1 + 2 lambda / h coth(t / lambda)
    h, t = 0.25e-6, 400e-9
    nb = SuperconductingFilm(2.8e-3, 9.2, 5e-8, t)
    lam = nb.penetration_depth(0.5)
    _, gamma = microstrip(10e9, 100 * h, h, 4., strip=nb, ground=nb, temp=0.5)
    _, gamma0 = microstrip(10e9, 100 * h, h, 4., thickness=t)
    assert (gamma.imag / gamma0.imag) ** 2 == pytest.approx(1 + 2 * lam / h / np.tanh(t / lam), rel=0.015)

    # A typical Nb tuning line: low loss below the gap, lossy above
    freq = np.array([200e9, 600e9, 800e9, 1e12])
    zc, gamma = microstrip(freq, 5e-6, 0.25e-6, 3.8, strip=nb, ground=nb, temp=4.2)
    q = gamma.imag / (2 * gamma.real)  # quality factor of the line
    assert q[0] > 200 and q[1] > 200 and q[2] < 20 and q[3] < 10   # 4.2 K: Q ~ 300 below the gap, ~10 above
    _, gamma = microstrip(freq, 5e-6, 0.25e-6, 3.8, strip=nb, ground=nb, temp=2.)
    assert np.all(gamma.imag[:2] / (2 * gamma.real[:2]) > 1e4)       # 2 K: few thermal quasiparticles
    assert np.all(np.abs(zc.imag) < 0.2 * zc.real)

    # Normal metal, thicker than the skin depth, on a thick (low-loss) line: attenuation ~ sqrt(f)
    al = NormalFilm(5e-9, 5e-6)
    _, gamma = microstrip(np.array([1e9, 4e9]), 100e-6, 100e-6, 3.8, strip=al, ground=al)
    assert gamma.real[1] / gamma.real[0] == pytest.approx(2, rel=0.05)

    # Dielectric loss
    _, g1 = microstrip(100e9, 5e-6, 0.25e-6, 3.8, thickness=t, tan_d=1e-3)
    assert g1.real / g1.imag == pytest.approx(0.5e-3, rel=0.1)  # mostly in the dielectric

    # Network
    line = microstrip_line(freq, 100e-6, 5e-6, 0.25e-6, 3.8, strip=nb, ground=nb, temp=4.2)
    ref = transmission_line(freq, *microstrip(freq, 5e-6, 0.25e-6, 3.8, strip=nb, ground=nb, temp=4.2), 100e-6)
    np.testing.assert_allclose(line.s, ref.s, rtol=1e-14)
    np.testing.assert_allclose(line.s[:, 0, 1], line.s[:, 1, 0], rtol=1e-14)  # reciprocal
    assert np.linalg.svd(line.s, compute_uv=False).max() < 1                  # passive
    with pytest.raises(AssertionError):
        microstrip(freq, 5e-6, 0.25e-6, 3.8)  # no thickness


# Passive elements (as in SuperMix; also checked against SuperMix in
# tests/test_supermix_reference.py) -------------------------------------------

import qmix.network as qn  # noqa: E402

F_EL = np.geomspace(1e9, 1e12, 7)


def test_lumped_elements():
    """Series elements add their impedance to a load, shunt elements their
    admittance; RLC combinations equal the elements connected separately."""

    w = 2 * np.pi * F_EL
    z_load = 30 - 20j
    r, l, c = 12., 40e-12, 200e-15
    for net, z in ((qn.resistor(F_EL, r), r), (qn.inductor(F_EL, l), 1j * w * l),
                   (qn.capacitor(F_EL, c), 1 / (1j * w * c)),
                   (qn.series_rlc(F_EL, r, l, c), r + 1j * w * l + 1 / (1j * w * c)),
                   (qn.series_impedance(F_EL, 7 + 3j, z0=75.), 7 + 3j)):
        np.testing.assert_allclose(net.impedance(1, {2: z_load}), z + z_load, rtol=1e-12)
    y_load = 1 / z_load
    for net, y in ((qn.resistor(F_EL, r, shunt=True), 1 / r), (qn.capacitor(F_EL, c, shunt=True), 1j * w * c),
                   (qn.parallel_rlc(F_EL, r, l, c, shunt=True), 1 / r + 1j * w * c + 1 / (1j * w * l))):
        np.testing.assert_allclose(net.impedance(1, {2: z_load}), 1 / (y + y_load), rtol=1e-12)

    # Limits: open and short circuits
    np.testing.assert_allclose(qn.capacitor(F_EL, 0.).s[:, 1, 0], 0)                # series open
    np.testing.assert_allclose(qn.series_impedance(F_EL, np.inf).s[:, 0, 0], 1)
    np.testing.assert_allclose(qn.shunt_impedance(F_EL, np.inf).s[:, 1, 0], 1)      # no element
    np.testing.assert_allclose(qn.parallel_rlc(F_EL, 0., l, c).s[:, 1, 0], 1)        # short in series
    np.testing.assert_allclose(qn.parallel_rlc(F_EL, l=l).impedance(1, {2: z_load}), 1j * w * l + z_load, rtol=1e-12)
    np.testing.assert_allclose(qn.load(F_EL, np.inf).s[:, 0, 0], 1)
    np.testing.assert_allclose(qn.load(F_EL, z_load, 30.).impedance(1), z_load, rtol=1e-12)
    with pytest.raises(AssertionError):
        qn.resistor(F_EL, 10., z0=50 + 1j)  # reference must be real


def test_series_tee():
    """Port 3 sees the loads of ports 1 and 2 in series."""

    net = qn.series_tee(F_EL, 50.)
    np.testing.assert_allclose(net.impedance(3, {1: 20 + 5j, 2: 7 - 30j}), 27 - 25j, rtol=1e-12)
    np.testing.assert_allclose(net.s[0] @ net.s[0].conj().T, np.eye(3), atol=1e-15)  # lossless


def test_ideal_components():
    """Attenuator, delay, circulator and hybrids: the defining S-parameters;
    the lossless ones are unitary; transformers match z1 and z2."""

    np.testing.assert_allclose(np.abs(qn.attenuator(F_EL, 10.).s[:, 1, 0]) ** 2, 0.1, rtol=1e-14)
    np.testing.assert_allclose(qn.time_delay(F_EL, 1e-12).s[:, 1, 0], np.exp(-2j * np.pi * F_EL * 1e-12))
    for net in (qn.circulator(F_EL), qn.hybrid90(F_EL), qn.hybrid180(F_EL), qn.time_delay(F_EL, 1e-12),
                qn.transformer(F_EL, 20 + 5j, 80 - 10j)):
        n = net.num_ports
        np.testing.assert_allclose(net.s @ np.conj(np.swapaxes(net.s, 1, 2)), np.broadcast_to(np.eye(n), net.s.shape),
                                   atol=1e-14)
    z1, z2 = 20 + 5j, 80 - 10j
    t = qn.transformer(F_EL, z1, z2)
    np.testing.assert_allclose(t.impedance(1, {2: np.conj(z2)}), z1, rtol=1e-12)
    np.testing.assert_allclose(t.impedance(2, {1: np.conj(z1)}), z2, rtol=1e-12)


def test_antennas():
    """Slot antenna: with the RF port terminated by z0, the outputs see the
    antenna impedance. Power divider: equal outputs. Twin slot antenna: the
    RF power is split equally between the four outputs."""

    z = 35 + 20j
    sa = qn.slot_antenna(F_EL, z)
    # Between ports 2 and 3 (port 1 terminated by z0): look into port 2 with
    # port 3 shorted
    np.testing.assert_allclose(sa.impedance(2, {3: 0.}), z, rtol=1e-12)
    np.testing.assert_allclose(sa.impedance(3, {2: 0.}), z, rtol=1e-12)
    pd = qn.power_divider(F_EL)
    np.testing.assert_allclose(np.abs(pd.s[:, 1:, 0]) ** 2, 0.5)
    tsa = qn.twin_slot_antenna(qn.load(F_EL, z))
    assert tsa.num_ports == 5
    np.testing.assert_allclose(np.abs(tsa.s[:, 0, 1:]), np.abs(tsa.s[:, 0, 1:2]) * np.ones(4), rtol=1e-12)


def test_deembed():
    """De-embedding recovers the device between known input and output
    networks (also with complex reference impedances)."""

    inp = qn.microstrip_line(F_EL, 50e-6, 3e-6, 0.25e-6, 3.8, thickness=0.3e-6)
    out = qn.capacitor(F_EL, 30e-15, shunt=True, z0=20.)
    dut = qn.series_rlc(F_EL, 10., 20e-12, 500e-15)
    measured = inp.connect(2, dut, 1).connect(2, out, 1)
    np.testing.assert_allclose(qn.deembed(measured, inp, out).s, dut.s, rtol=0, atol=1e-10)


def test_rectangular_waveguide():
    """Lossless TE10: beta = sqrt(k^2 - kc^2), power-voltage impedance
    2 b / a * k Z_free / beta; evanescent below cutoff; losses attenuate."""

    a, b = 1e-3, 0.5e-3
    fc = qn.waveguide_cutoff(a)
    np.testing.assert_allclose(fc, 299792458. / 2e-3)
    freq = np.array([0.8, 1.5, 2.5]) * fc
    zc, gamma = qn.rectangular_waveguide(freq, a, b)
    k, kc = 2 * np.pi * freq / 299792458., np.pi / a
    above = freq > fc
    np.testing.assert_allclose(gamma[above], 1j * np.sqrt(k[above] ** 2 - kc ** 2), rtol=1e-14)
    np.testing.assert_allclose(zc[above], 2 * b / a * k[above] * 376.730313 / np.sqrt(k[above] ** 2 - kc ** 2),
                               rtol=1e-8)
    np.testing.assert_allclose(gamma[~above], np.sqrt(kc ** 2 - k[~above] ** 2), rtol=1e-14)
    assert (zc[~above].real == 0).all()
    wg = qn.rectangular_waveguide_line(freq, 5e-3, a, b, z0=50.)
    assert np.abs(wg.s[0, 1, 0]) < 1e-3                    # evanescent
    kw = dict(wall=NormalFilm(1.7e-8, 2e-6), tan_d=1e-3)
    _, gamma_lossy = qn.rectangular_waveguide(freq[above], a, b, **kw)
    lossy = qn.rectangular_waveguide_line(freq[above], 5e-3, a, b, **kw)
    np.testing.assert_allclose(np.abs(lossy.s[:, 1, 0]), np.exp(-gamma_lossy.real * 5e-3), rtol=1e-4)  # ~matched
    assert (gamma_lossy.real > 0).all()


def test_cpw():
    """Lossless CPW: real impedance, TEM-like propagation with
    1 < eps_eff < eps_r; a narrower gap lowers the impedance."""

    zc, gamma = qn.cpw(F_EL, 10e-6, 5e-6, 200e-6, 11.9)
    eps_eff = (gamma.imag * 299792458. / (2 * np.pi * F_EL)) ** 2
    assert np.allclose(zc.imag, 0) and np.allclose(gamma.real, 0)
    assert 1 < eps_eff[0] < 11.9 and np.allclose(eps_eff, eps_eff[0])
    assert qn.cpw(F_EL, 10e-6, 2e-6, 200e-6, 11.9)[0][0].real < zc[0].real
    line = qn.cpw_line(F_EL, 1e-3, 10e-6, 5e-6, 200e-6, 11.9, backed=True)
    np.testing.assert_allclose(np.abs(line.s[:, 1, 0]), 1, rtol=1e-14)


def test_cpw_losses():
    """CPW with conductor and dielectric losses: the geometric factors equal
    the integral of the squared current density of a thin CPW (edges cut off
    at t / (4 pi e^pi)); perfect conductors and no loss tangent give the
    lossless line; superconductors add kinetic inductance (slower waves) with
    little loss below the gap frequency, and lose more above it; dielectric
    loss gives alpha = k tan_eff / 2."""

    from scipy.integrate import quad
    from scipy.special import ellipk

    w, s, t = 10e-6, 6e-6, 200e-9
    a, b = w / 2, w / 2 + s
    k = a / b
    cut = t / (4 * np.pi * np.exp(np.pi))
    c2 = (b / (2 * ellipk(k ** 2))) ** 2  # (J sqrt((a^2 - x^2)(b^2 - x^2)) / I)^2

    def j2(x):
        return c2 / abs((a ** 2 - x ** 2) * (b ** 2 - x ** 2))

    center = 2 * quad(j2, 0, a - cut, limit=200, points=[a - 10 * cut])[0]
    grounds = 2 * (quad(j2, b + cut, 10 * b, limit=200, points=[b + 10 * cut])[0] + quad(j2, 10 * b, np.inf)[0])
    g_c, g_g = qn._cpw_geometry(w, s, t)
    # The surface impedance of a thin film (both faces) is twice its sheet
    # impedance; the closed forms drop terms of order cut / w
    np.testing.assert_allclose([2 * g_c, 2 * g_g], [center, grounds], rtol=1e-4)

    zc0, gamma0 = qn.cpw(F_EL, w, s, 500e-6, 11.7)
    perfect = NormalFilm(1e-30, t)
    zc, gamma = qn.cpw(F_EL, w, s, 500e-6, 11.7, center=perfect, ground=perfect)
    np.testing.assert_allclose(zc, zc0, rtol=1e-9)
    np.testing.assert_allclose(gamma, gamma0, rtol=1e-9, atol=1e-9 * abs(gamma0).max())

    # Superconducting films: kinetic inductance, low loss below the gap (~680 GHz)
    nb = SuperconductingFilm(2.8e-3, 9.2, 5e-8, t)
    zc, gamma = qn.cpw(F_EL, w, s, 500e-6, 11.7, center=nb, ground=nb, temp=1.)
    ratio = gamma.imag / gamma0.imag
    below = F_EL < 600e9
    assert np.all((1.01 < ratio) & (ratio < 1.1))
    assert np.all(zc[below].real > zc0[below].real)
    assert np.all(gamma.real[below] < 1e-3 * gamma.imag[below])
    assert gamma.real[-1] > 0.01 * gamma.imag[-1]
    # Small loss: alpha = (R / 2 Z0) with R from both films and the geometric factors
    zs = nb.zs(F_EL, 1., excitation='symmetric')
    np.testing.assert_allclose(gamma.real[below], (g_c + g_g) * zs.real[below] / (2 * zc0[below].real), rtol=0.05)
    # The center conductor only
    zc_c, _ = qn.cpw(F_EL, w, s, 500e-6, 11.7, center=nb, temp=1.)
    assert np.all((zc0.real < zc_c.real) & (zc_c.real < zc.real))

    # Dielectric loss
    zc, gamma = qn.cpw(F_EL, w, s, 500e-6, 11.7, tan_d=1e-4)
    eps_eff = (gamma0.imag * 299792458. / (2 * np.pi * F_EL)) ** 2
    tan_eff = (eps_eff - 1) / (11.7 - 1) * 11.7 * 1e-4 / eps_eff
    np.testing.assert_allclose(gamma.real, gamma0.imag * tan_eff / 2, rtol=1e-6)
    line = qn.cpw_line(F_EL, 1e-3, w, s, 500e-6, 11.7, center=nb, ground=nb, temp=1.)
    assert np.all(np.abs(line.s[:, 1, 0]) < 1)

    with pytest.raises(AssertionError):  # no losses with a conducting backing
        qn.cpw(F_EL, w, s, 500e-6, 11.7, backed=True, center=nb)


def test_stripline():
    """Stripline: Wheeler's impedance is within 0.5% of the exact result for
    a strip of zero thickness (Cohn, elliptic integrals) and decreases with
    the thickness; the conductor loss from the incremental inductance rule
    matches Pozar's closed form (copper, 10 GHz), the complex-step
    derivatives match finite differences; propagation in the homogeneous
    dielectric is TEM; superconducting strips add kinetic inductance."""

    from scipy.special import ellipk

    b, eps_r = 1.6e-3, 2.2
    for wb in [0.1, 0.5, 1., 2., 5.]:
        kk = 1 / np.cosh(np.pi * wb / 2)
        z_exact = 30 * np.pi / np.sqrt(eps_r) * ellipk(kk ** 2) / ellipk(1 - kk ** 2)
        zc, gamma = qn.stripline(10e9, wb * b, b, eps_r)
        np.testing.assert_allclose(zc.real, z_exact, rtol=5e-3)
        np.testing.assert_allclose(gamma, 2j * np.pi * 10e9 * np.sqrt(eps_r) / 299792458., rtol=1e-14)
    z_thin = qn.stripline(10e9, 0.5 * b, b, eps_r)[0].real
    assert qn.stripline(10e9, 0.5 * b, b, eps_r, thickness=0.1 * b)[0].real < z_thin

    # Copper: Pozar's conductor attenuation (valid for sqrt(eps_r) Z0 < 120)
    w, t, freq = 0.8e-3, 35e-6, 10e9
    cu = NormalFilm(1 / 5.8e7, t)
    zc, gamma = qn.stripline(freq, w, b, eps_r, strip=cu, ground=cu)
    z0 = qn.stripline(freq, w, b, eps_r, thickness=t)[0].real
    rs = np.sqrt(np.pi * freq * 4e-7 * np.pi / 5.8e7)
    big_a = 1 + 2 * w / (b - t) + (b + t) / (b - t) / np.pi * np.log((2 * b - t) / t)
    alpha_pozar = 2.7e-3 * rs * eps_r * z0 * big_a / (30 * np.pi * (b - t))
    np.testing.assert_allclose(gamma.real, alpha_pozar, rtol=5e-3)

    # Complex-step derivatives vs central differences
    g_s, g_g = qn._stripline_geometry(w, b, t)
    h, z_vac = 1e-9, 4e-7 * np.pi * 299792458.
    fd_s = (qn._stripline_z0(w - 2 * h, b, t - 2 * h) - qn._stripline_z0(w + 2 * h, b, t + 2 * h)) / (2 * h)
    fd_g = (qn._stripline_z0(w, b + 2 * h, t) - qn._stripline_z0(w, b - 2 * h, t)) / (2 * h)
    np.testing.assert_allclose([g_s, g_g], np.array([fd_s, fd_g]) / z_vac, rtol=1e-5)
    assert g_s > 0 and g_g > 0

    # Dielectric loss
    zc, gamma = qn.stripline(F_EL, w, b, eps_r, tan_d=1e-3)
    k = 2 * np.pi * F_EL * np.sqrt(eps_r) / 299792458.
    np.testing.assert_allclose(gamma.real, k * 1e-3 / 2, rtol=1e-6)

    # Superconducting stripline (thin dielectric): slower waves, low loss below the gap
    nb = SuperconductingFilm(2.8e-3, 9.2, 5e-8, 200e-9)
    zc, gamma = qn.stripline(F_EL, 5e-6, 1e-6, 4.)
    zc_s, gamma_s = qn.stripline(F_EL, 5e-6, 1e-6, 4., strip=nb, ground=nb, temp=1.)
    below = F_EL < 600e9
    assert np.all(gamma_s.imag[below] > 1.1 * gamma.imag[below])
    assert np.all(gamma_s.real[below] < 1e-3 * gamma_s.imag[below])
    line = qn.stripline_line(F_EL, 1e-3, 5e-6, 1e-6, 4., strip=nb, ground=nb, temp=1.)
    assert np.all(np.abs(line.s[:, 1, 0]) <= 1)

    from qmix.superconductor import Multilayer
    with pytest.raises(ValueError):  # a stack of films can't be excited from both sides
        qn.stripline(F_EL, 5e-6, 1e-6, 4., strip=Multilayer([nb]))
    with pytest.raises(AssertionError):
        qn.stripline(F_EL, 5e-6, 1e-6, 4., thickness=2e-6)


def test_radial_stub_and_via():
    """An open radial stub looks like a short circuit near a quarter
    wavelength; the via inductance is ~ tens of pH for a typical hole."""

    freq = np.linspace(50e9, 800e9, 751)
    stub = qn.radial_stub(freq, 60e-6, 70 * np.pi / 180, 10e-6, 3e-6, 0.25e-6, 3.8, thickness=0.3e-6)
    z = stub.terminate(2, np.inf).impedance(1)
    assert np.abs(z).min() < 0.05 * np.abs(z).max()
    assert stub.num_ports == 2
    with pytest.raises(AssertionError):
        qn.radial_stub(freq, 1e-6, 0.5, 10e-6, 3e-6, 0.25e-6, 3.8, thickness=0.3e-6)  # smaller than the feed
    lv = qn.via_inductance(200e-6, 300e-6)
    assert 20e-12 < lv < 200e-12
    with pytest.warns(UserWarning):
        qn.via_inductance(10e-6, 50e-6)


def test_ideal_line():
    """ideal_line: electrical length theta at f_ref, loss per wavelength."""

    net = qn.ideal_line(F_EL, 50., np.pi / 2, 230e9, loss=0.1)
    assert net.num_ports == 2
    # Power after one wavelength (theta = 2 pi): 1 - loss
    one_wl = qn.ideal_line(np.array([230e9]), 50., 2 * np.pi, 230e9, loss=0.1)
    np.testing.assert_allclose(np.abs(one_wl.s[0, 1, 0]) ** 2, 0.9, rtol=1e-14)
    np.testing.assert_allclose(np.angle(qn.ideal_line(np.array([230e9]), 50., 1.0, 230e9).s[0, 1, 0]), -1.0)


# Noise -----------------------------------------------------------------------

def _passive_network(n, seed=3, nf=4, z0=50.):
    """Random passive network: S = U diag(sigma) V^dagger with sigma < 1."""
    rng = np.random.default_rng(seed)
    s = np.empty((nf, n, n), dtype=complex)
    for k in range(nf):
        u, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
        v, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
        s[k] = u @ np.diag(rng.uniform(0.2, 0.95, n)) @ v.conj().T
    return Network(np.linspace(1e9, 4e9, nf), s, z0)


def _bosma(net, temp):
    t_cw = qn._callen_welton(net.freq, temp)[:, None, None]
    return t_cw * (np.eye(net.num_ports)[None] - net.s @ np.conj(net.s).transpose(0, 2, 1))


def test_passive_noise():
    """Thermal noise of passive networks (Bosma): a matched attenuator at T
    has T (L - 1) referred to its input; noiseless networks have no noise;
    the Callen-Welton temperature includes the zero-point fluctuations."""

    f = np.array([1e9, 10e9, 100e9])
    att = qn.attenuator(f, 3.).passive_noise(300.)
    loss = 10 ** 0.3
    t_cw = qn._callen_welton(f, 300.)
    np.testing.assert_allclose(att.noise_temperature(2, 1), t_cw * (loss - 1), rtol=1e-12)
    np.testing.assert_allclose(att.c[:, 1, 1], t_cw * (1 - 1 / loss), rtol=1e-12)
    assert np.allclose(qn.attenuator(f, 3.).noise_temperature(), 0) and not qn.attenuator(f, 3.).noisy
    assert np.allclose(qn.time_delay(f, 1e-9).passive_noise(300.).c, 0, atol=1e-12)  # lossless
    np.testing.assert_allclose(qn._callen_welton(f, 0.), sc.h * f / (2 * sc.k), rtol=1e-14)
    np.testing.assert_allclose(qn._callen_welton(1e3, 4.), 4., rtol=1e-9)
    np.testing.assert_allclose(qn._callen_welton(0., 4.), 4.)


def test_noise_connect_and_terminate():
    """Noise through connections: cascaded matched attenuators at different
    temperatures follow Friis; a passive network in thermal equilibrium
    (network and loads at the same temperature) stays in equilibrium after
    any connection, termination or renormalization (Bosma for the result);
    the order of the reductions doesn't matter."""

    f = np.array([1e9, 5e9])
    a1 = qn.attenuator(f, 2.).passive_noise(20.)
    a2 = qn.attenuator(f, 6.).passive_noise(300.)
    l1, l2 = 10 ** 0.2, 10 ** 0.6
    t1, t2 = qn._callen_welton(f, 20.), qn._callen_welton(f, 300.)
    cascade = a1.connect(2, a2, 1)
    np.testing.assert_allclose(cascade.noise_temperature(2, 1), t1 * (l1 - 1) + t2 * (l2 - 1) * l1, rtol=1e-12)
    # Only one network noisy
    half = a1.connect(2, qn.attenuator(f, 6.), 1)
    np.testing.assert_allclose(half.noise_temperature(2, 1), t1 * (l1 - 1), rtol=1e-12)

    # Equilibrium at T: Bosma for any result
    temp = 77.
    net = _passive_network(4).passive_noise(temp)
    other = _passive_network(3, seed=5, z0=30.).passive_noise(temp)
    np.testing.assert_allclose(net.c, _bosma(net, temp), atol=1e-12 * temp)
    joined = net.connect(2, other, 1)
    np.testing.assert_allclose(joined.c, _bosma(joined, temp), atol=1e-10 * temp)
    ended = joined.terminate(3, 20. + 15j, temp=temp).terminate(1, np.inf, temp=temp)
    np.testing.assert_allclose(ended.c, _bosma(ended, temp), atol=1e-10 * temp)
    renorm = joined.renormalize([10., 75., 20. + 5j, 50., 100.])
    np.testing.assert_allclose(renorm.c, _bosma(renorm, temp), atol=1e-10 * temp)
    # A noiseless load on a noisy network: less noise than equilibrium
    cold = net.terminate(1, 20., temp=0.)
    warm = net.terminate(1, 20., temp=temp)
    assert np.all(np.diagonal(cold.c, axis1=1, axis2=2).real < np.diagonal(warm.c, axis1=1, axis2=2).real)

    # Order of the reductions
    x = net.connect(1, other, 2).terminate(1, 30., temp=10.)  # port 1 of the result = port 2 of net
    y = net.terminate(2, 30., temp=10.).connect(1, other, 2)
    np.testing.assert_allclose(x.s, y.s, atol=1e-12)
    np.testing.assert_allclose(x.c, y.c, atol=1e-10 * temp)

    # Noise is carried by copy and interpolate; noiseless networks stay noiseless
    np.testing.assert_allclose(net.copy().c, net.c)
    assert net.interpolate(net.freq[1:3]).c.shape == (2, 4, 4)
    assert _passive_network(3).connect(1, _passive_network(2), 1).c is None
    assert _passive_network(3).terminate(1, 50.).c is None
    assert _passive_network(3).terminate(1, 50., temp=4.).noisy


def test_noise_parameters(tmp_path):
    """Two-port noise parameters: round trip from noise parameters to the
    noise correlation matrix and back; the noise temperature for any source
    follows the standard formula, equals the result of terminating port 1
    with the (noiseless) source, and is t_min at gamma_opt; a matched
    attenuator at T has t_min = T (L - 1); Touchstone noise data."""

    f = np.array([2e9, 4e9, 6e9])
    s = np.array([[0.3 - 0.2j, 0.05 + 0.01j], [4. + 2.j, 0.4 + 0.1j]])
    t_min, r_n, g_opt = np.array([3., 4., 6.]), np.array([5., 8., 12.]), np.array([0.3 + 0.2j, 0.4j, -0.2 + 0.1j])
    amp = qn.amplifier(f, s, t_min, r_n, g_opt)
    t_min2, r_n2, g_opt2 = qn.noise_parameters(amp)
    np.testing.assert_allclose(t_min2, t_min, rtol=1e-12)
    np.testing.assert_allclose(r_n2, r_n, rtol=1e-12)
    np.testing.assert_allclose(g_opt2, g_opt, rtol=1e-12)
    # c is Hermitian and positive semidefinite
    np.testing.assert_allclose(amp.c, np.conj(amp.c).transpose(0, 2, 1), atol=1e-12)
    assert np.all(np.linalg.eigvalsh(amp.c) > -1e-9)

    for z_s in [50., 20. - 30j, 120. + 40j]:
        g_s = (z_s - 50.) / (z_s + 50.)
        expected = t_min + 4 * 290. * r_n / 50. * np.abs(g_s - g_opt) ** 2 / ((1 - abs(g_s) ** 2) *
                                                                         np.abs(1 + g_opt) ** 2)
        np.testing.assert_allclose(qn.noise_temperature_source(amp, z_s), expected, rtol=1e-12)
        # Terminate port 1 with the noiseless source: output noise / transducer gain into a matched load
        out = amp.terminate(1, z_s)
        gain = np.abs(s[1, 0]) ** 2 * (1 - abs(g_s) ** 2) / np.abs(1 - s[0, 0] * g_s) ** 2
        np.testing.assert_allclose(out.c[:, 0, 0].real / gain, expected, rtol=1e-12)
    z_opt = 50. * (1 + g_opt) / (1 - g_opt)
    np.testing.assert_allclose(qn.noise_temperature_source(amp, z_opt), t_min, rtol=1e-12)
    np.testing.assert_allclose(qn.noise_temperature_source(amp, 50.), amp.noise_temperature(2, 1), rtol=1e-12)

    att = qn.attenuator(f, 3.).passive_noise(290.)
    t_att, _, g_att = qn.noise_parameters(att)
    np.testing.assert_allclose(t_att, qn._callen_welton(f, 290.) * (10 ** 0.3 - 1), rtol=1e-12)
    np.testing.assert_allclose(g_att, 0, atol=1e-12)
    np.testing.assert_allclose(qn.available_gain(att, 50.), 10 ** -0.3, rtol=1e-12)
    g_s = (10. + 20j - 50.) / (60. + 20j)  # mismatched source, reflected back through the attenuator
    loss = 10 ** 0.3
    np.testing.assert_allclose(qn.available_gain(att, 10. + 20j),
                               (1 - abs(g_s) ** 2) / loss / (1 - abs(g_s) ** 2 / loss ** 2), rtol=1e-12)
    assert np.all(qn.stability_k(att) > 1)
    # Available gain = transducer gain for a conjugate-matched load
    g_s = (30. - 50.) / 80.
    g_out = s[1, 1] + s[0, 1] * s[1, 0] * g_s / (1 - s[0, 0] * g_s)
    g_l = np.conj(g_out)
    g_t = (np.abs(s[1, 0]) ** 2 * (1 - g_s ** 2) * (1 - np.abs(g_l) ** 2) /
           np.abs((1 - s[0, 0] * g_s) * (1 - s[1, 1] * g_l) - s[0, 1] * s[1, 0] * g_s * g_l) ** 2)
    np.testing.assert_allclose(qn.available_gain(amp, 30.), g_t, rtol=1e-12)
    assert np.all(qn.stability_k(amp) > 0)

    # Touchstone file with noise parameters (MA, R 50): frequency, NFmin (dB), |gopt|, angle, rn
    lines = ["# GHZ S MA R 50"]
    for k, fk in enumerate(f):
        lines.append("{} {} {} {} {} {} {} {} {}".format(
            fk / 1e9, abs(s[0, 0]), np.degrees(np.angle(s[0, 0])), abs(s[1, 0]), np.degrees(np.angle(s[1, 0])),
            abs(s[0, 1]), np.degrees(np.angle(s[0, 1])), abs(s[1, 1]), np.degrees(np.angle(s[1, 1]))))
    lines.append("! noise parameters")
    for fk, tm, rn, go in zip(f[:2], t_min[:2], r_n[:2], g_opt[:2]):
        lines.append("{} {!r} {!r} {!r} {!r}".format(fk / 1e9, 10 * np.log10(1 + tm / 290.), abs(go),
                                                    np.degrees(np.angle(go)), rn / 50.))
    path = tmp_path / 'amp.s2p'
    path.write_text("\n".join(lines) + "\n")
    data = qn.read_touchstone(str(path))
    np.testing.assert_allclose(data.s, amp.s, rtol=1e-12)
    np.testing.assert_allclose(data.c[:2], amp.c[:2], rtol=1e-10, atol=1e-10)
    assert np.all(np.isnan(data.c[2]))  # outside the noise data


def test_noise_matrix_broadcast():
    """One noise correlation matrix is used at every frequency."""

    ntwk = _random_network(2)
    c = np.array([[10., 1j], [-1j, 20.]])
    new = Network(ntwk.freq, ntwk.s, 50., c)
    assert new.c.shape == (ntwk.freq.size, 2, 2)
    np.testing.assert_array_equal(new.c, np.broadcast_to(c, new.c.shape))
    new.c[0, 0, 0] = 0.  # a copy, not a view of the same matrix
    assert new.c[1, 0, 0] == 10.


def test_read_touchstone_version_2(tmp_path):
    path = tmp_path / 'test.s1p'
    path.write_text('# GHz S RI R 50\n[Version] 2.0\n1.0 0.1 0.2\n')
    with pytest.raises(ValueError, match="version 1"):
        read_touchstone(str(path))


def test_reference_impedance_checks():
    """Ports whose reference impedance has no positive real part (e.g., a
    waveguide below cutoff) over a band that isn't contiguous, or at the
    requested frequency, are rejected."""

    ntwk = _random_network(3)
    f_mid = ntwk.freq[2]

    # Source port with a gap in the middle of its valid band
    z0 = np.full((ntwk.freq.size, 3), 50., dtype=complex)
    z0[2, 2] = 300j
    gap = Network(ntwk.freq, ntwk.s, z0)
    with pytest.raises(ValueError, match="contiguous"):
        thevenin(gap, f_mid, port=1, source_port=3, power=1e-9)
    with pytest.raises(ValueError, match="contiguous"):
        thevenin(gap, f_mid, port=[1, 2], source_port=3, power=1e-9)

    # Source port below cutoff at the lowest frequencies
    z0 = np.full((ntwk.freq.size, 3), 50., dtype=complex)
    z0[:2, 2] = 300j
    cutoff = Network(ntwk.freq, ntwk.s, z0)
    with pytest.raises(ValueError, match="no positive reference"):
        thevenin(cutoff, ntwk.freq[0], port=[1, 2], source_port=3, power=1e-9)
    vt, zt = thevenin(cutoff, ntwk.freq[3], port=[1, 2], source_port=3, power=1e-9)
    assert np.all(np.isfinite(vt)) and np.abs(vt).max() > 0
    z0[:, 2] = 300j  # below cutoff everywhere
    with pytest.raises(ValueError, match="no positive reference"):
        thevenin(Network(ntwk.freq, ntwk.s, z0), f_mid, port=1, source_port=3, power=1e-9)

    # Junction ports (impedance_matrix)
    z0 = np.full((ntwk.freq.size, 3), 50., dtype=complex)
    z0[2, 0] = 300j
    with pytest.raises(ValueError, match="contiguous"):
        impedance_matrix(Network(ntwk.freq, ntwk.s, z0), f_mid, [1, 2])
    z0[:, 0] = 300j
    with pytest.raises(ValueError, match="positive real part"):
        impedance_matrix(Network(ntwk.freq, ntwk.s, z0), f_mid, [1, 2])


def test_reorder():
    """Network.reorder permutes S, the reference impedances and the noise."""

    freq = np.array([1e9, 2e9])
    net = qn.attenuator(freq, 3.).connect(2, qn.tee(freq, 75.), 1).passive_noise(300.)  # z0 50, 75, 75
    new = net.reorder([3, 1, 2])
    order = [2, 0, 1]
    np.testing.assert_array_equal(new.s, net.s[:, order][:, :, order])
    np.testing.assert_array_equal(new.z0, net.z0[:, order])
    np.testing.assert_array_equal(new.c, net.c[:, order][:, :, order])
    np.testing.assert_array_equal(new.reorder([2, 3, 1]).s, net.s)
    with pytest.raises(AssertionError):
        net.reorder([1, 1, 2])


def test_join():
    """Network.join (two ports of one network) = Network.connect of two
    networks, incl. noise and different reference impedances; closing a
    loop: a line in a ring between two tees."""

    freq = np.array([1e9, 3e9])
    a = qn.attenuator(freq, 2., 50.).passive_noise(300.)
    b = qn.ideal_line(freq, 30., 70., 2e9, 0.1, z0=75.).passive_noise(77.)
    joined = a.connect(2, qn.attenuator(freq, 0., 50.), 1).connect(2, b, 1)  # a, through, b
    combined = Network(freq, np.zeros((2, 4, 4)), 50.)
    combined.s[:, :2, :2] = a.s
    combined.s[:, 2:, 2:] = b.s
    combined.z0[:, 2:] = 75.
    combined.c = np.zeros((2, 4, 4), dtype=complex)
    combined.c[:, :2, :2] = a.c
    combined.c[:, 2:, 2:] = b.c
    loop = combined.join(2, 3)
    np.testing.assert_allclose(loop.s, joined.s, atol=1e-14)
    np.testing.assert_allclose(loop.c, joined.c, atol=1e-12)
    np.testing.assert_allclose(loop.z0, joined.z0)

    # A ring: two tees joined by two lines; lossless, so S is unitary
    t1, t2 = qn.tee(freq, 50.), qn.tee(freq, 50.)
    line = qn.ideal_line(freq, 50., 40., 2e9)
    ring = t1.connect(2, line, 1).connect(3, t2, 1)  # t1.1, t1.3, t2.2, t2.3
    ring = ring.connect(2, line, 1).join(3, 4)       # t1.1, t2.2
    assert ring.num_ports == 2
    np.testing.assert_allclose(ring.s @ np.conj(ring.s).transpose(0, 2, 1), np.broadcast_to(np.eye(2), (2, 2, 2)),
                               atol=1e-13)
    with pytest.raises(AssertionError):
        ring.join(1, 1)
