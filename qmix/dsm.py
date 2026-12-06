""" This module contains functions for simulating distributed SIS junctions
(DSJs) and distributed SIS frequency multipliers (DSMs).

The distributed junction is treated as a lossy transmission line, cut into N
segments, with the non-linear quasiparticle tunneling current (from
``qmix.qtcurrent``) injected at each segment boundary. ``solve_dsj`` solves
for the voltage and current along the line with Newton's method, with the
generator at the fundamental and the load at every higher harmonic.

By default, the fundamental frequency and the second harmonic are simulated.
Higher harmonics (e.g., the third harmonic, for frequency triplers) can be
included with the ``num_p`` argument.

Note: unlike the rest of QMix, the inputs and outputs of this module are in SI
units. Voltages and currents are only normalized at the call to
``qmix.qtcurrent.qtcurrent``. Arrays are indexed ``[harmonic, segment, bias]``,
with harmonic 1 being the fundamental (index 0 is unused).

"""

import copy
import multiprocessing
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import qmix.circuit
import qmix.qtcurrent
import numpy as np
import scipy.constants as sc
import mattisbardeen as mb


# Calculate tunneling currents -----------------------------------------------

def initialize_cct(dciv, freq, Vb=None, num_p=2):
    """Initialize the embedding circuit.

    Sets the number of harmonics, the frequency of the fundamental tone and
    the bias voltage sweep. The embedding circuit class is used by QMix to
    calculate the tunneling current.

    Args:
        dciv (qmix.exp.DCData): instance of the DC I-V curve class
        freq (float): frequency in units Hz
        Vb (ndarray): bias voltage sweep, in units [V]. Must be evenly
            spaced. If not given, QMix's default sweep is used (201 points
            from 0 to 2*Vgap).
        num_p (int): number of harmonics, including the fundamental
            (default 2: fundamental and second harmonic)

    Returns:
        qmix.circuit.EmbeddingCircuit: embedding circuit

    """

    # Number of frequencies
    num_f = 1

    # Bias voltage sweep (QMix uses a linearly spaced, normalized sweep)
    bias = {}
    if Vb is not None:
        vb = np.atleast_1d(np.asarray(Vb, dtype=float)) / dciv.vgap
        grid = np.linspace(vb[0], vb[-1], len(vb))
        if vb.ndim != 1 or not np.allclose(vb, grid, rtol=0, atol=1e-9):
            raise ValueError("Vb must be an evenly spaced, increasing 1-D sweep")
        bias = dict(vb_min=vb[0], vb_max=vb[-1], vb_npts=len(vb))

    # Initialize embedding circuit
    cct = qmix.circuit.EmbeddingCircuit(num_f, num_p, vgap=dciv.vgap,
                                        rn=dciv.rn, **bias)

    # Set photon voltage (equivalent to normalized frequency)
    cct.vph[1] = freq / dciv.fgap

    # Describe each signal
    names = {1: 'Fundamental', 2: 'Doubled', 3: 'Tripled'}
    for p in range(1, num_p + 1):
        cct.comment[1][p] = names.get(p, 'Harmonic {:d}'.format(p))

    return cct


def calculate_qtc(cct, resp, vj1_val=0., vj2_val=0., num_b=15, resp_matrix=None,
                  vj_val=None):
    """Calculate the quasiparticle tunneling currents.

    This includes the DC tunneling current, and the AC tunneling current at
    each harmonic of the embedding circuit (``cct.num_p``). They are all
    calculated in a single QMix call, so the phase factor coefficients are
    only calculated once.

    Args:
        cct (qmix.circuit.EmbeddingCircuit): instance of the embedding circuit
            class
        resp (qmix.resp.RespFn): instance of the response function class
        vj1_val (ndarray): AC voltage across the junction at the first
            harmonic, in units V
        vj2_val (ndarray): AC voltage across the junction at the second
            harmonic, in units V
        num_b (int): Number of Bessel functions to include in summation
        resp_matrix (ndarray): interpolated response function matrix from
            ``qmix.qtcurrent.interpolate_respfn(cct, resp, num_b)``. It only
            depends on the circuit and num_b, so pass it when calling this
            function repeatedly. Calculated if not given.
        vj_val (sequence): AC voltage across the junction at every harmonic,
            ``(fundamental, second harmonic, ...)``, in units V. Harmonics
            that are left out are zero. Overrides ``vj1_val`` and
            ``vj2_val`` if given.

    Returns:
        tuple: tunneling currents (DC, then the AC current at each harmonic),
        i.e., ``cct.num_p + 1`` values. By default this is (DC, fundamental,
        second harmonic).

    """

    num_p = cct.num_p
    if vj_val is None:
        vj_val = (vj1_val, vj2_val)[:num_p]
    if len(vj_val) > num_p:
        raise ValueError("vj_val has {:d} harmonics, but the embedding "
                         "circuit only has {:d}".format(len(vj_val), num_p))

    # Initialize AC voltage drop across junction (normalized to gap voltage)
    vj = cct.initialize_vj()
    for p, val in enumerate(vj_val, start=1):
        vj[1, p] = val / cct.vgap

    # Calculate tunneling currents (DC, fundamental, harmonics)
    freq_list = [cct.vph[1] * p for p in range(num_p + 1)]
    current = qmix.qtcurrent.qtcurrent(vj, cct, resp, freq_list, num_b=num_b,
                                       verbose=False, resp_matrix=resp_matrix)

    # Current in units A (i.e, de-normalize the current)
    current = current * cct.igap

    return (current[0].real,) + tuple(current[1:])


def _sub_circuit(cct, idx):
    """Copy of the embedding circuit restricted to the bias points ``idx``.

    QMix evaluates the tunneling current at every bias point of the circuit;
    this lets the solver skip bias points that have already converged.
    """
    sub = copy.copy(cct)
    sub.vb = cct.vb[idx]
    sub.vb_npts = len(idx)
    return sub


# Transmission line model: series terms --------------------------------------

def calculate_z_term(freq, *, W, di, dw, dg, T, Vgap, Tc, condn, **kw):
    """Calculate the impedance term of the DSJ transmission line model.

    This is all of the series components added together, i.e., the
    parallel-plate waveguide inductance and the surface impedance of the
    wiring and ground layers.

    The impedance term is linear, i.e., it does not change with DC or AC
    voltage magnitude.

    Args:
        freq (ndarray): frequency, in units [Hz]
        W (float): DSJ width, in units [m]
        di (float): insulation barrier thickness, in units [m]
        dw (float): wiring layer thickness, in units [m]
        dg (float): ground layer thickness, in units [m]
        T (float): ambient temperature of the DSJ, in units [K]
        Vgap (float): gap voltage, in units [V]
        Tc (float): critical temperature, in units [K]
        condn (float): normal-state conductivity, in units [S/m]
        **kw: other keyword arguments (ignored, so that parameter dicts can
            be passed in directly)

    Note: all arguments after ``freq`` are required and keyword-only.

    Returns:
        ndarray: Impedance term

    """

    # Angular frequency, in units [rad/s]
    w = 2 * sc.pi * freq

    # Inductance per unit length of the parallel-plate waveguide
    Lppw = sc.mu_0 * di

    # Surface impedance of the wiring and ground layers
    param = dict(Tc=Tc, sigma_n=condn)
    zss_sq = mb.surface_impedance(freq, dw, T, Vgap, **param)
    zsg_sq = mb.surface_impedance(freq, dg, T, Vgap, **param)

    # Add together all impedance terms
    Zterms = (1j * w * Lppw + zss_sq + zsg_sq) / W

    return Zterms


# Solve the DSJ --------------------------------------------------------------

def solve_dsj(dciv, resp, freq1, Vb, dV=1e-6, num_it=5, output='dBm',
              verbose=True, damp_coeff=1., max_error=1e-3, num_b=20, V0=None,
              W=None, L=None, di=None, dw=None, dg=None, T=None, Tc=None,
              condn=None, N=None, Cs=None, ZL=None, Vg=None, Zg=None,
              num_p=2, **kw):
    """Solve the DSJ transmission line.

    Solve for the AC voltage and current at each position along the DSJ. Also
    solve for the DC tunneling current and the power delivered to the load at
    each harmonic.

    The fundamental is driven by the generator (Vg, Zg) and every higher
    harmonic is terminated by the load (ZL).

    Args:
        dciv (qmix.exp.DCData): DC I-V curve + metadata
        resp (qmix.resp.RespFn): instance of the response function class
        freq1 (float): frequency of the fundamental tone, in [Hz]
        Vb (ndarray): bias voltage sweep, in [V] (must be evenly spaced)

    Keyword Args:
        dV (float): voltage perturbation, used in Newton method
        num_it (int): maximum number of iterations. Iteration stops early
            once every bias point has converged, and converged points are
            no longer updated.
        output (str): units for output power: 'dBm', 'dBW', 'mW' or 'W'
            (case-insensitive). Zero power gives -inf in dBm/dBW.
        verbose (bool): print info to terminal?
        damp_coeff (float): dampening coefficient for optimization method
        max_error (float): maximum allowable relative error
        num_b (int): number of Bessel functions to include (see QMix docs).
            The truncation error is negligible (<1e-12) when num_b exceeds
            the largest pump level, ``alpha = |V_1| / V_ph``, by ~12; a warning
            is raised if the solution gets within 10 of it.
        V0 (tuple): initial guess for the AC voltage at the open-circuit end
            (index 0), as (fundamental, second harmonic, ...) in [V]. Each
            value may be a scalar or an array with one value per bias point.
            Harmonics that are left out use the default seed below, so the
            solution of a ``num_p=2`` solve can be used to start a
            ``num_p=3`` solve. If not given, the fundamental is estimated
            from the linear transmission line (tunneling current neglected)
            and harmonic p is seeded with 0.05^(p-1) times that value.
        W (float): DSJ width, in units [m]
        L (float): DSJ length, in units [m]
        di (float): insulation barrier thickness, in units [m]
        dw (float): wiring layer thickness, in units [m]
        dg (float): ground layer thickness, in units [m]
        T (float): temperature, in units [K]
        Tc (float): critical temperature, in units [K]
        condn (float): normal-state conductivity, in units [S/m]
        N (int): number of segments in DSJ model
        Cs (float): specific capacitance of the SIS junction, in units
            [F/m^2]
        ZL (complex or sequence): load impedance, in units [ohms]. Either a
            single value, used at every harmonic above the fundamental, or
            one value per harmonic, ``(ZL at 2f, ZL at 3f, ...)``.
        Vg (complex): generator voltage (fundamental), in units [V]
        Zg (complex): generator impedance (fundamental), in units [ohms]
        num_p (int): number of harmonics, including the fundamental (default
            2: fundamental and second harmonic; 3 adds the third harmonic)
        **kw: other keyword arguments. ``Vgap`` (gap voltage of the films,
            in [V]) is used if given, otherwise ``dciv.vgap``; the rest are
            ignored.

    Returns:
        tuple: AC voltage along the DSJ, AC current along the DSJ, DC
        tunneling current, power delivered to the load in specified units,
        and a boolean array denoting the converged values. Bias points where
        the Jacobian was singular are left at their last estimate and marked
        as not converged. For ``num_p=2`` the power is the power at the
        second harmonic, shape ``(npts,)``. For ``num_p > 2`` it has shape
        ``(num_p+1, npts)`` and is indexed by harmonic like V and I (rows 0
        and 1 are NaN, since no power is delivered to the load there).

    Note: the tunneling current is distributed along the line with the
    trapezoidal rule, i.e., weight 1/N at each interior node and 1/(2N) at
    the two ends (index 0 and index N). The current at index N is the current
    delivered to the generator/load, after the junction current at that node.

    """

    # Check arguments before doing any work
    output = output.lower()
    if output not in ('dbm', 'dbw', 'mw', 'w'):
        raise ValueError("output must be 'dBm', 'dBW', 'mW' or 'W'")
    num_p = int(num_p)
    if num_p < 2:
        raise ValueError("num_p must be at least 2")
    ZL = np.atleast_1d(np.asarray(ZL, dtype=complex))
    if ZL.ndim != 1 or ZL.size not in (1, num_p - 1):
        raise ValueError("ZL must be a single value or one value per "
                         "harmonic above the fundamental ({:d})".format(num_p - 1))

    # Unpack arguments
    npts = Vb.shape[0]      # number of points in bias sweep
    dl = L / N              # length of each segment, in [m]
    harm = range(1, num_p + 1)

    # Impedance at the end of the line (index N) and source voltage, for
    # each harmonic: generator at the fundamental, load at the harmonics
    Zend = np.zeros(num_p + 1, dtype=complex)
    Zend[1] = Zg
    Zend[2:] = ZL
    Vsrc = np.zeros(num_p + 1, dtype=complex)
    Vsrc[1] = Vg

    # Initialize AC voltage and AC current
    # Indices: harmonic number, segment number, bias number
    V = np.zeros((num_p+1, N+1, npts), dtype=complex)
    I = np.zeros((num_p+1, N+1, npts), dtype=complex)

    # Initialize embedding circuit (with the requested bias sweep)
    cct = initialize_cct(dciv, freq1, Vb=Vb, num_p=num_p)

    # Calculate linear components of the transmission line, at each harmonic
    # Gap voltage of the films (use measured value from DC I-V if not given)
    Vgap = kw.get('Vgap', dciv.vgap)
    param = dict(W=W, di=di, dw=dw, dg=dg, T=T, Tc=Tc, condn=condn, Vgap=Vgap)
    gamma = np.zeros(num_p + 1, dtype=complex)  # propagation constant
    Z0 = np.zeros(num_p + 1, dtype=complex)     # characteristic impedance
    for p in harm:
        Zterm = calculate_z_term(p * freq1, **param)  # series components
        Yterm = W * (1j * (2 * sc.pi * p * freq1) * Cs)  # shunt components
        gamma[p] = np.sqrt(Zterm * Yterm)
        Z0[p] = np.sqrt(Zterm / Yterm)

    # Calculate ABCD transmission matrices for each harmonic
    # See:  Table 4.1 in Pozar
    # Note: ABCD         -> [a] matrix
    #       inverse ABCD -> [b] matrix
    #       [b] = [[A, -B], [-C, D]] for a reciprocal, symmetric section
    # Shape: (num_p, 1), i.e., harmonics 1..num_p, broadcast over bias
    bmatA =  np.cosh(gamma[1:] * dl)[:, None]
    bmatB = -(np.sinh(gamma[1:] * dl) * Z0[1:])[:, None]
    bmatC = -(np.sinh(gamma[1:] * dl) / Z0[1:])[:, None]
    bmatD =  np.cosh(gamma[1:] * dl)[:, None]

    # Initial guess for voltage at index 0 -----------------------------------

    # Linear estimate of the fundamental (tunneling current neglected):
    # with I_0 = 0 at the open-circuit end, V_N = A_tot V_0 and I_N = C_tot
    # V_0, where [A_tot, C_tot] is the first column of the full cascaded [b]
    # matrix. The generator condition V_N = Vg + I_N Zg then gives
    # V_0 = Vg / (A_tot - C_tot Zg).
    a_tot = np.cosh(gamma[1] * L)
    c_tot = -np.sinh(gamma[1] * L) / Z0[1]
    V[1, 0, :] = Vg / (a_tot - c_tot * Zg)
    # Small seeds for the harmonics (they are driven by the non-linearity, so
    # Newton's method needs a non-zero starting point)
    for p in harm[1:]:
        V[p, 0, :] = 0.05 ** (p - 1) * V[1, 0, :]
    if V0 is not None:
        if len(V0) > num_p:
            raise ValueError("V0 has more harmonics than num_p")
        for p, val in enumerate(V0, start=1):
            V[p, 0, :] = val

    # Trapezoidal weights for the tunneling current at each node
    weight = np.full(N+1, 1. / N)
    weight[0] = weight[N] = 0.5 / N

    # The interpolated response function only depends on the bias sweep,
    # the frequency and num_b, so calculate it once
    resp_matrix = qmix.qtcurrent.interpolate_respfn(cct, resp, num_b,
                                                    method='direct')
    all_idx = np.arange(npts)

    def _cascade(V_0, idx):
        """Cascade V_0 down the DSJ to get V_N and I_N.

        I.e., cascade the signal from index 0 to index N.

        Args:
            V_0: AC voltage at index 0, shape (num_p+1, len(idx))
            idx: indices of the bias points to calculate

        Returns:
            tuple: AC voltage, AC current and DC current (for bias points idx)

        """

        # Only evaluate the tunneling current at the requested bias points
        if len(idx) == npts:
            sub_cct, sub_resp = cct, resp_matrix
        else:
            sub_cct, sub_resp = _sub_circuit(cct, idx), resp_matrix[..., idx]

        # Only V_0 is an input, and the current at the open-circuit end is
        # zero
        Vn = np.zeros((num_p+1, N+1, len(idx)), dtype=complex)
        Vn[:, 0, :] = V_0
        In = np.zeros_like(Vn)

        # DC tunneling current
        Idc = np.zeros(len(idx), dtype=float)

        # Cascade Vn and In going from O/C -> embedding circuit
        # i.e., from index 0 to index N
        for n in range(N+1):

            # Tunneling currents at node n (DC, then each harmonic)
            ij = calculate_qtc(sub_cct, resp, vj_val=Vn[1:, n, :],
                               num_b=num_b, resp_matrix=sub_resp)

            # Current leaving node n (after the junction current is removed)
            i_out = In[1:, n, :] - np.array(ij[1:]) * weight[n]

            # DC tunneling current
            Idc += ij[0] * weight[n]

            if n == N:
                # Current delivered to the generator/load
                In[1:, N, :] = i_out
            else:
                # AC voltage and current at node n+1
                Vn[1:, n+1, :] = bmatA * Vn[1:, n, :] + bmatB * i_out
                In[1:, n+1, :] = bmatC * Vn[1:, n, :] + bmatD * i_out

        return Vn, In, Idc

    def _calc_error(V_0, idx):
        """Calculate the voltage error at index N.

        Args:
            V_0: AC voltage at index 0, shape (num_p+1, len(idx))
            idx: indices of the bias points to calculate

        Returns:
            tuple: voltage error (one row per harmonic), relative error, and
            the cascaded voltage, current and DC current (for bias points
            idx)

        """

        # Cascade voltage and current to get values at index N
        _V, _I, _idc = _cascade(V_0, idx)

        # Calculate error: V_N = Vsrc + I_N Zend at every harmonic
        error = (_I[1:, N, :] * Zend[1:, None] - _V[1:, N, :]
                 + Vsrc[1:, None])

        # Error relative to the voltage at index N. The voltage is ~zero
        # for a (near) short-circuit load, so it is bounded below by the
        # current times the characteristic impedance of the line.
        scale = np.maximum(np.abs(_V[1:, N, :]),
                           np.abs(_I[1:, N, :] * Z0[1:, None]))
        with np.errstate(divide='ignore', invalid='ignore'):
            rel_error = np.abs(error) / scale

        return error, rel_error, _V, _I, _idc

    def _converged(rel_error):
        """Bias points where every harmonic meets the error criterion."""
        return (rel_error < max_error).all(axis=0)

    # Iterate for solution ---------------------------------------------------

    # Converged points (and points with a singular Jacobian) are frozen, so
    # they are dropped from the active set and no longer recalculated
    V_0 = V[:, 0, :].copy()
    active = np.ones(npts, dtype=bool)
    singular = np.zeros(npts, dtype=bool)
    for it in range(num_it):

        # Voltage error based on current voltage estimate (V_0 and V'_0)
        idx = np.flatnonzero(active)
        error_0, rel_error, _, _, _ = _calc_error(V_0[:, idx], idx)

        # Stop once every point has converged
        done = _converged(rel_error)
        active[idx[done]] = False
        idx, error_0 = idx[~done], error_0[:, ~done]
        if verbose:
            print('Iteration: ', it+1)
            if idx.size:
                print(" - Median error (unconverged):  {:.1e}".format(np.median(np.abs(error_0))))
                print(" - Average error (unconverged): {:.1e}".format(np.mean(np.abs(error_0))))
            print(" - Converged:     {:d}/{:d}".format((~active & ~singular).sum(), npts))
        if not idx.size:
            break

        # Build Jacobian matrix (i.e., how the error changes with respect to
        # small perturbations to the voltage at index 0)
        # Rows/columns: [Re h1, Im h1, Re h2, Im h2, ...];
        # shape (n_active, 2*num_p, 2*num_p)
        jacobian = np.zeros((idx.size, num_p * 2, num_p * 2), dtype=float)
        for q in range(num_p):
            for k, step in enumerate((dV, 1j * dV)):  # real, imaginary
                dvj = np.zeros((num_p+1, idx.size), dtype=complex)
                dvj[q+1, :] = step
                derr = (_calc_error(V_0[:, idx] + dvj, idx)[0] - error_0) / dV
                jacobian[:, 0::2, q*2+k] = derr.real.T
                jacobian[:, 1::2, q*2+k] = derr.imag.T

        # Points with a singular (or near-singular, or non-finite) Jacobian
        # can't be updated (they would stay singular, so stop trying)
        ok = np.isfinite(jacobian).all(axis=(1, 2))
        if ok.any():
            with np.errstate(divide='ignore', invalid='ignore'):
                cond = np.linalg.cond(jacobian[ok])
            ok[ok] = np.isfinite(cond) & (cond < 1 / np.finfo(float).eps)
        singular[idx[~ok]] = True
        active[idx[~ok]] = False
        idx, error_0, jacobian = idx[ok], error_0[:, ok], jacobian[ok]

        # Newton step: solve J * delta = -error for each bias point
        rhs = np.zeros((idx.size, num_p * 2), dtype=float)
        rhs[:, 0::2] = -error_0.real.T
        rhs[:, 1::2] = -error_0.imag.T
        if idx.size:
            delta = np.linalg.solve(jacobian, rhs[..., None])[..., 0]
            corr = (delta[:, 0::2] + 1j * delta[:, 1::2]).T

            # Update voltage for next iteration
            V_0[1:, idx] += corr * damp_coeff

    # Cascade final values and find which values actually converged
    _, rel_error, V, I, idc = _calc_error(V_0, all_idx)
    mask = _converged(rel_error)

    # Check that enough Bessel functions were included
    alpha_max = np.nanmax(np.abs(V[1]) / (sc.h * freq1 / sc.e), initial=0)
    if alpha_max > num_b - 10:
        warnings.warn("Pump level reaches alpha = {:.1f}; num_b = {:d} may be "
                      "too small (use num_b >= alpha + 12)".format(alpha_max, num_b))

    if verbose and singular.any():
        print(" - Singular Jacobian at {:d} bias point(s)".format(singular.sum()))

    # Power delivered to the load at each harmonic
    # P = 0.5 |I|^2 Re(ZL) = 0.5 |V|^2 Re(ZL) / |ZL|^2 (valid for complex ZL)
    # Both are equal at the exact solution, but the solution only meets the
    # boundary condition to within max_error, and the voltage form divides
    # the residual by |ZL|^2. So use the current form for small loads (e.g.,
    # a short at the third harmonic) and the voltage form for large loads.
    pload = np.full((num_p+1, npts), np.nan)
    for p in harm[1:]:
        z = Zend[p]
        if np.abs(z) < np.abs(Z0[p]):
            pload[p] = 0.5 * np.abs(I[p, N, :])**2 * z.real
        else:
            pload[p] = 0.5 * np.abs(V[p, N, :])**2 * z.real / np.abs(z)**2
    if num_p == 2:
        pload = pload[2]

    # Set units for output power (zero power -> -inf, without a warning)
    with np.errstate(divide='ignore'):
        if output == 'dbm':
            pload = 10 * np.log10(pload * 1e3)
        elif output == 'dbw':
            pload = 10 * np.log10(pload)
        elif output == 'mw':
            pload = pload * 1e3

    return V, I, idc, pload, mask


# Parallel sweeps ------------------------------------------------------------

# Environment variables that limit the number of threads used by the numeric
# libraries in each worker process (one solve per core is much faster than
# letting every process spawn a thread per core)
_THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS')

_worker = {}


def _init_worker(dciv, resp, freq1, Vb, kw):
    _worker.update(dciv=dciv, resp=resp, freq1=freq1, Vb=Vb, kw=kw)


def _solve_one(params):
    w = _worker
    kw = {**w['kw'], **params}
    freq1 = kw.pop('freq1', w['freq1'])
    return solve_dsj(w['dciv'], w['resp'], freq1, w['Vb'], **kw)


def solve_dsj_sweep(dciv, resp, freq1, Vb, sweep, processes=None, **kw):
    """Run solve_dsj for several parameter sets in parallel.

    Each solve runs in its own process (one per core by default).

    Args:
        dciv, resp, freq1, Vb: as for solve_dsj
        sweep (list of dict): keyword arguments that change between solves,
            e.g. ``[{'ZL': 1.}, {'ZL': 2.}]``. These override ``**kw``.
            ``freq1`` can also be given here to sweep the frequency.
        processes (int): number of worker processes; default is the number
            of CPUs. ``processes=1`` runs serially in this process.
        **kw: keyword arguments shared by every solve (see solve_dsj).
            ``verbose`` is forced to False.

    Returns:
        list: the output of solve_dsj for each entry of ``sweep``, in order

    """

    kw = {**kw, 'verbose': False}
    sweep = list(sweep)
    if processes is None:
        processes = os.cpu_count() or 1
    processes = max(1, min(processes, len(sweep)))

    if processes == 1:
        _init_worker(dciv, resp, freq1, Vb, kw)
        return [_solve_one(p) for p in sweep]

    # Worker processes inherit the environment, so limit their threads here
    saved = {v: os.environ.get(v) for v in _THREAD_VARS}
    os.environ.update({v: '1' for v in _THREAD_VARS})
    try:
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(processes, mp_context=ctx,
                                 initializer=_init_worker,
                                 initargs=(dciv, resp, freq1, Vb, kw)) as ex:
            return list(ex.map(_solve_one, sweep))
    finally:
        for v, val in saved.items():
            if val is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = val
