""" This module contains models of active devices (transistors), as
``qmix.network.Network`` objects with noise, e.g., for the IF amplifier of a
mixer.

Description:

    ``fet`` is a field-effect transistor (e.g., a HEMT) in a common-source
    configuration, with the small-signal equivalent circuit and the noise
    model of Pospieszalski (1989): the intrinsic gate resistance ``rgs`` is
    at the gate temperature (about the ambient temperature), and the
    output resistance ``rds`` at the (much higher) drain temperature; all
    other resistors are at the ambient temperature. The circuit is the same
    as SuperMix's ``fet`` class, and ``hemt`` has SuperMix's ready-made
    transistors (``hemt.h``), so that, e.g., ``hemt('fhx13x', freq, 4.)`` is
    a Fujitsu FHX13X at 4 K::

        amp = hemt('fhx13x', freq, temp=4.)
        t_min, r_n, gamma_opt = qmix.network.noise_parameters(amp)

    ``transconductance`` is SuperMix's ideal (noiseless) voltage-controlled
    current source.

    The transistors are 2-ports (port 1: gate, port 2: drain), with real
    reference impedances, and can be connected with any other network (e.g.,
    matching circuits; see ``qmix.network``). The noise is carried by the
    noise correlation matrix of the network (``Network.c``).

Note:

    Unlike most of QMix, the values here are not normalized: frequencies in
    [Hz], temperatures in [K], resistances in [ohms], capacitances in [F],
    inductances in [H] and transconductances in [S].

"""

import numpy as np

from qmix.network import Network, _callen_welton, _element_inputs


def transconductance(freq, g, tau=0., z0=50.):
    """Ideal transconductance (a voltage-controlled current source): the
    current ``g exp(-j w tau) V1`` flows into port 2, and port 1 draws no
    current (SuperMix's ``transconductance``: ``S11 = S22 = 1``,
    ``S21 = -2 g z0 exp(-j w tau)``). Noiseless.

    Args:
        freq (ndarray): Frequencies, in [Hz]
        g (float): Transconductance, in [S]
        tau (float, optional): Transit time, in [s], default is 0
        z0 (float, optional): Reference impedance, in [ohms], default is 50

    Returns:
        Network: 2-port network

    """

    freq, z0 = _element_inputs(freq, z0)
    s = np.zeros((freq.size, 2, 2), dtype=complex)
    s[:, 0, 0] = s[:, 1, 1] = 1.
    s[:, 1, 0] = -2 * g * z0 * np.exp(-2j * np.pi * freq * tau)

    return Network(freq, s, z0, np.zeros_like(s))


def fet(freq, gm, cgs, rgs, rds, tau=0., cgd=0., cds=0., rg=0., rs=0., rd=0., lg=0., ls=0., ld=0., cpg=0., cpd=0.,
        temp=4., t_gate=None, t_drain=None, z0=50.):
    """Field-effect transistor (e.g., a HEMT) with the noise model of
    Pospieszalski, in a common-source configuration (as SuperMix's ``fet``).

    The circuit, from the gate (port 1) to the drain (port 2): the gate lead
    ``lg``, ``rg`` and the pad capacitance ``cpg`` to ground; the intrinsic
    transistor between the internal gate, drain and source nodes (``rgs`` in
    series with ``cgs`` from gate to source, the current
    ``gm exp(-j w tau) V_cgs`` from drain to source, ``rds`` and ``cds`` from
    drain to source, ``cgd`` from gate to drain); the source lead ``rs``,
    ``ls`` from the internal source to ground; and the drain pad capacitance
    ``cpd`` to ground and the drain lead ``rd``, ``ld``.

    Noise (Pospieszalski, 1989): ``rgs`` is at the gate temperature
    ``t_gate``, ``rds`` at the drain temperature ``t_drain``, and ``rg``,
    ``rs``, ``rd`` at the ambient temperature ``temp``; each resistor has
    the thermal noise of its temperature (Callen-Welton). Elements with zero
    impedance (e.g., ``lg = rg = 0``) are short circuits; an infinite
    ``rds`` is an open circuit.

    Args:
        freq (ndarray): Frequencies, in [Hz]
        gm (float): Transconductance, in [S]
        cgs (float): Gate-source capacitance, in [F]
        rgs (float): Gate-source (channel) resistance, in [ohms]
        rds (float): Drain-source (output) resistance, in [ohms]
        tau (float, optional): Transit time, in [s]
        cgd (float, optional): Gate-drain capacitance, in [F]
        cds (float, optional): Drain-source capacitance, in [F]
        rg, rs, rd (float, optional): Gate, source and drain resistances, in
            [ohms]
        lg, ls, ld (float, optional): Gate, source and drain inductances, in
            [H]
        cpg, cpd (float, optional): Gate and drain pad capacitances, in [F]
        temp (float, optional): Ambient (physical) temperature, in [K],
            default is 4
        t_gate (float, optional): Gate temperature, in [K]; default is
            ``temp``
        t_drain (float, optional): Drain temperature, in [K]; default is
            ``temp`` (usually much higher, e.g., several hundred K at 4 K)
        z0 (float, optional): Reference impedance of the ports, in [ohms],
            default is 50

    Returns:
        Network: 2-port network (gate, drain) with its noise correlation
        matrix

    """

    freq, z0 = _element_inputs(freq, z0)
    t_gate = temp if t_gate is None else t_gate
    t_drain = temp if t_drain is None else t_drain
    w = 2 * np.pi * freq

    # Nodes (ground = -1): ports first
    P1, P2, G, D, S, X = range(6)
    ckt = _Nodal(6, freq)
    ckt.impedance(P1, G, rg + 1j * w * lg, temp)
    ckt.admittance(G, -1, 1j * w * cpg)
    ckt.admittance(G, D, 1j * w * cgd)
    ckt.impedance(G, X, rgs + 0j * w, t_gate)
    ckt.admittance(X, S, 1j * w * cgs)
    ckt.admittance(D, S, 1 / rds + 0j * w, t_drain)
    ckt.admittance(D, S, 1j * w * cds)
    ckt.vccs(D, S, X, S, gm * np.exp(-1j * w * tau))
    ckt.admittance(D, -1, 1j * w * cpd)
    ckt.impedance(D, P2, rd + 1j * w * ld, temp)
    ckt.impedance(S, -1, rs + 1j * w * ls, temp)
    y, c_i = ckt.ports(2)

    return _from_admittance(freq, y, c_i, z0)


# Parameters of SuperMix's transistors (hemt.h): element values, and the
# drain temperature (td_min below t_low, rising linearly from 5 K to td_297k at
# 297 K)
_HEMTS = {
    'fhx13x': dict(gm=73.1621e-3, tau=0.7e-12, cgs=0.18305e-12, rds=166.21, cgd=0.0242041e-12,
                   cds=0.0230908e-12, rgs=1.47226, rg=0.382871, rs=1.90601, rd=5.0, lg=0.0676668e-9,
                   ls=0.0810802e-9, ld=0.103801e-9, cpg=0.00548683e-12, cpd=0.0300508e-12,
                   td_min=500., td_297k=4158., t_low=5.),
    'fhr02x': dict(gm=69.3646e-3, tau=0.895616e-12, cgs=0.22726e-12, rds=146.598, cgd=0.0204e-12,
                   cds=0.018567e-12, rgs=0.4, rg=0.15023, rs=4.67118, rd=0.0453676, lg=0.067903e-9,
                   ls=0.0867215e-9, ld=0.0810266e-9, cpg=0.0255152e-12, cpd=0.0349169e-12,
                   td_min=500., td_297k=2426., t_low=5.),
    'kukje': dict(gm=109.0e-3, tau=0.6e-12, cgs=0.155e-12, rds=112., cgd=0.031e-12, cds=0.006e-12,
                  rgs=2.9, rg=1.2, rs=2.5, rd=3.6, lg=0.032e-9, ls=0.008e-9, ld=0.011e-9, cpg=0.008e-12,
                  cpd=0.051e-12, td_min=500., td_297k=3000., t_low=5.),
    'jpltrw160': dict(gm=111.7e-3, tau=0.680e-12, cgs=0.126e-12, rds=78.81, cgd=0.038e-12, cds=0.056e-12,
                      rgs=2.0, rg=2.0, rs=1.0, rd=1.0, lg=0.189e-9, ls=0.037e-9, ld=0.158e-9, cpg=0., cpd=0.,
                      td_min=430., td_297k=2000., t_low=12.5),
    'jpltrw300': dict(gm=138.9e-3, tau=0.796e-12, cgs=0.140e-12, rds=43.21, cgd=0.063e-12, cds=0.080e-12,
                      rgs=1.451, rg=3.0, rs=0.5, rd=2.0, lg=0.16e-9, ls=0.034e-9, ld=0.17e-9, cpg=0., cpd=0.,
                      td_min=430., td_297k=2000., t_low=12.5),
}
HEMT_MODELS = tuple(_HEMTS)
"""Names of the ready-made transistors for ``hemt``."""


def hemt(name, freq, temp=4., bond_wires=True, z0=50.):
    """One of SuperMix's ready-made transistors (``hemt.h``), see ``fet``.

    - ``'fhx13x'``, ``'fhr02x'``: Fujitsu FHX13X and FHR02X HEMTs (fits of
      Pospieszalski's model to the room-temperature data sheets, by J. Ward
      and J. Kooi)
    - ``'kukje'``: Kukje KH1032-C00 HEMT (S. Weinreb)
    - ``'jpltrw160'``, ``'jpltrw300'``: TRW 160 x 0.1 um and 300 x 0.1 um
      chip transistors (D. Gallego), including gold bond wires on the gate,
      drain and source (``bond_wires=False`` removes them, as SuperMix's
      ``remove_bond_wires``)

    The drain temperature depends on the ambient temperature as in
    SuperMix: constant (``td_min``, 500 K or 430 K) up to 5 K (12.5 K for
    the TRW devices), and rising linearly from ``td_min`` at 5 K to the
    room-temperature value at 297 K.

    Args:
        name (str): Transistor, one of ``HEMT_MODELS``
        freq (ndarray): Frequencies, in [Hz]
        temp (float, optional): Ambient temperature, in [K], default is 4
        bond_wires (bool, optional): Include the bond wires of the TRW
            devices, default is True
        z0 (float, optional): Reference impedance, in [ohms], default is 50

    Returns:
        Network: 2-port network (gate, drain) with its noise correlation
        matrix

    """

    assert name in _HEMTS, "Unknown transistor: {} (one of {})".format(name, ", ".join(HEMT_MODELS))
    p = dict(_HEMTS[name])
    td_min, td_297k, t_low = p.pop('td_min'), p.pop('td_297k'), p.pop('t_low')
    t_drain = td_min if temp <= t_low else td_min + (temp - 5.) * (td_297k - td_min) / 292.
    if not bond_wires:
        assert name.startswith('jpltrw'), "Only the TRW devices have bond wires to remove"
        p.update(lg=0.012e-9, ls=0.008e-9, ld=0.015e-9)

    return fet(freq, temp=temp, t_drain=t_drain, z0=z0, **p)


# Helper functions ------------------------------------------------------------

class _Nodal(object):
    """Nodal admittance matrix of a circuit, with the correlation matrix of
    the thermal noise currents (per unit bandwidth, divided by k_B, i.e., in
    [K / ohm]: ``4 T_cw Re(Y)`` for a two-terminal element at temperature
    T). Elements with zero impedance merge their nodes."""

    def __init__(self, num_nodes, freq):
        self.freq = freq
        self.n = num_nodes
        self.parent = list(range(num_nodes))
        self.elements = []  # (kind, nodes, value, temp)

    def _find(self, i):
        while i >= 0 and self.parent[i] != i:
            i = self.parent[i]
        return i

    def impedance(self, n1, n2, z, temp=None):
        z = np.broadcast_to(np.asarray(z, dtype=complex), self.freq.shape)
        if np.all(z == 0):
            a, b = self._find(n1), self._find(n2)
            if a != b:
                if a < 0:
                    a, b = b, a
                self.parent[a] = b  # merge a into b (b may be ground, -1)
            return
        assert np.all(z != 0), "An impedance can't be zero at some frequencies only"
        self.admittance(n1, n2, 1 / z, temp)

    def admittance(self, n1, n2, y, temp=None):
        y = np.broadcast_to(np.asarray(y, dtype=complex), self.freq.shape)
        if np.all(y == 0):
            return
        self.elements.append(('y', (n1, n2), y, temp))

    def vccs(self, n_out, n_ref, c_pos, c_neg, g):
        """Current g (V[c_pos] - V[c_neg]) from n_out to n_ref (through the
        source)."""
        g = np.broadcast_to(np.asarray(g, dtype=complex), self.freq.shape)
        self.elements.append(('g', (n_out, n_ref, c_pos, c_neg), g, None))

    def ports(self, num_ports):
        """Admittance matrix and noise current correlation matrix of the
        first num_ports nodes, with all other nodes eliminated."""
        # Map nodes to their representatives; ground = -1
        rep = [self._find(i) for i in range(self.n)]
        port_reps = rep[:num_ports]
        assert min(port_reps) >= 0, "A port is shorted to ground"
        assert len(set(port_reps)) == num_ports, "Two ports are shorted together"
        nodes = sorted(set(r for r in rep if r >= 0), key=lambda r: (r not in rep[:num_ports], rep.index(r)))
        idx = {r: k for k, r in enumerate(nodes)}
        m = len(nodes)
        nf = self.freq.size
        y = np.zeros((nf, m, m), dtype=complex)
        c = np.zeros((nf, m, m), dtype=complex)

        def node(i):  # index in the matrix (None for ground, i = -1)
            r = rep[i] if i >= 0 else -1
            return idx[r] if r >= 0 else None

        for kind, nn, val, temp in self.elements:
            if kind == 'y':
                a, b = node(nn[0]), node(nn[1])
                vec = np.zeros(m)
                if a is not None:
                    vec[a] += 1
                if b is not None:
                    vec[b] -= 1
                y += val[:, None, None] * np.outer(vec, vec)[None]
                if temp is not None:
                    t_cw = _callen_welton(self.freq, temp)
                    c += (4 * t_cw * val.real)[:, None, None] * np.outer(vec, vec)[None]
            else:
                o, r, cp, cn = (node(i) for i in nn)
                out = np.zeros(m)
                ctl = np.zeros(m)
                if o is not None:
                    out[o] += 1
                if r is not None:
                    out[r] -= 1
                if cp is not None:
                    ctl[cp] += 1
                if cn is not None:
                    ctl[cn] -= 1
                y += val[:, None, None] * np.outer(out, ctl)[None]

        # Kron reduction to the ports: I_p = (Y_pp - Y_pi Y_ii^-1 Y_ip) V_p, noise T = [1, -Y_pi Y_ii^-1]
        p = num_ports
        y_pp, y_pi, y_ip, y_ii = y[:, :p, :p], y[:, :p, p:], y[:, p:, :p], y[:, p:, p:]
        if m == p:
            return y_pp, c
        t_pi = -np.linalg.solve(y_ii.transpose(0, 2, 1), y_pi.transpose(0, 2, 1)).transpose(0, 2, 1)
        y_red = y_pp + t_pi @ y_ip
        t = np.concatenate((np.broadcast_to(np.eye(p)[None], y_pp.shape), t_pi), axis=2)
        c_red = t @ c @ np.conj(t).transpose(0, 2, 1)
        return y_red, c_red


def _from_admittance(freq, y, c_i, z0):
    """Network from an admittance matrix (``I = Y V + i_n``, currents into
    the ports) and the correlation matrix of the short-circuit noise
    currents (``<i_n i_n^dagger> / k_B`` per unit bandwidth, rms): with power
    waves at a real reference ``z0``, ``S = (1 + z0 Y)^-1 (1 - z0 Y)`` and
    ``b_n = -sqrt(z0) (1 + z0 Y)^-1 i_n``."""

    eye = np.eye(y.shape[1])[None]
    a = np.linalg.inv(eye + z0 * y)
    s = a @ (eye - z0 * y)
    c = z0 * a @ c_i @ np.conj(a).transpose(0, 2, 1)

    return Network(freq, s, z0, c)
