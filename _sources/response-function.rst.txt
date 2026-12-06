.. _response-function:

The Response Function
=====================

In Tucker's theory, everything about the junction itself is contained in its response function, :math:`\tilde{I}(V) = I_{kk}(V) + j \, I_{dc}(V)` (see :ref:`mtsda`): the DC I-V curve of the unpumped junction, :math:`I_{dc}`, and its Kramers-Kronig transform, :math:`I_{kk}`. Every tunneling current, harmonic balance and small-signal calculation evaluates the response function at many voltages, so it must be accurate, smooth and fast to evaluate. This page describes how :mod:`qmix.respfn` builds it.

All values are normalized (voltages to :math:`V_\mathrm{gap}`, currents to :math:`I_\mathrm{gap} = V_\mathrm{gap} / R_n`), so the normal-state I-V curve is :math:`I = V`.

The DC I-V curve
----------------

The DC I-V curve can come from a model or from measurements:

- **Ideal junction** (:class:`qmix.respfn.RespFnPerfect`): no current below the gap and :math:`I = V` above it. Its Kramers-Kronig transform has an analytic form, with logarithmic singularities at :math:`|V| = 1`. Without smearing, QMix evaluates the analytic functions directly (and the response function is defined at any voltage).
- **Polynomial model** (:class:`qmix.respfn.RespFnPolynomial`; Kennedy, 1999): :math:`I = V^{2n+1} / (1 + V^{2n})`, where the order :math:`n` (typically 30-50) sets the sharpness of the gap. It has no leakage current.
- **Exponential model** (:class:`qmix.respfn.RespFnExponential`; Rashid et al., 2016), with a subgap (leakage) resistance and a parameter for the sharpness of the gap.
- **Measured I-V data** (:class:`qmix.respfn.RespFnFromIVData`, usually through :class:`qmix.exp.exp_data.DCData`; see :ref:`experimental-data`). Above the measured range, the curve is extended with a slope of 1, keeping its offset from :math:`I = V` (the *excess current* of real junctions).

The I-V curve of an SIS junction is odd, :math:`I_{dc}(-V) = -I_{dc}(V)`. QMix reflects the data to a voltage grid that is symmetric about zero and chooses the interpolation knots on :math:`V \ge 0` and mirrors them, so that :math:`I_{dc}` is odd and :math:`I_{kk}` even to round-off.

**Smearing.** Measured photon steps are usually less sharp than simulated ones (e.g., from heating, noise, or a spread in the gap voltage). The argument ``v_smear`` convolves :math:`I_{dc}(V) - V` with a Gaussian of that width (normalized voltage), which smears the gap but leaves the normal-state part unchanged. :class:`qmix.exp.exp_data.DCData` provides a smeared response function as ``resp_smear``.

The Kramers-Kronig transform
----------------------------

The Kramers-Kronig transform of the I-V curve is

.. math::

   I_{kk}(V) = \frac{1}{\pi} \, \mathrm{P} \!\! \int_{-\infty}^{\infty} \frac{I_{dc}(V') - V'}{V' - V} \, \mathrm{d}V',

where the normal-state current :math:`V'` is subtracted so that the integral converges (its transform is a constant, which cancels out of all currents). :func:`qmix.mathfn.kktrans.kk_trans` calculates it as a Hilbert transform with the FFT, on a uniform voltage grid with zero padding.

The FFT assumes that :math:`I_{dc}(V) - V` goes to zero at the ends of the grid. Real I-V curves don't: the excess current gives :math:`I_{dc}(V) - V \to \pm b` for :math:`V \to \pm \infty`, and a truncated step at the ends of the grid would cause large errors. QMix therefore subtracts the asymptotic offset as a smooth odd step,

.. math::

   b \, s(V), \qquad s(V) = \frac{2}{\pi} \left( \arctan V + \frac{V}{1 + V^2} \right),

which approaches :math:`\pm 1` as :math:`1 / V^3`, so that the rest decays quickly. The step has an analytic Kramers-Kronig transform, :math:`-\frac{1}{\pi} \ln(1 + V^2) + \frac{2}{\pi} \frac{1}{1 + V^2}` (up to a constant), which is added back. (This is the same idea as SuperMix's logarithmic tail for :math:`I_{kk}`.)

Interpolation
-------------

Both curves are interpolated with splines, which are fitted once when the response function is created. The knots are placed more densely where the curves bend (near the gap and the photon steps of the data), so that the interpolation is accurate with few knots. For speed, :meth:`~qmix.respfn.RespFn.resp` evaluates both splines together as one complex piecewise polynomial (``_setup_resp_poly``), with a vectorized lookup of the interval. The derivatives of both curves are available (``didc``, ``dikk``), which the small-signal analysis needs at an IF of zero.

The response function is defined for :math:`|V| \le v_\mathrm{max}` (35 by default). The tunneling current needs it at the bias voltage shifted by up to :math:`B` photons of each tone, so :func:`qmix.qtcurrent.interpolate_respfn` warns if :math:`V_0 + B \omega` exceeds this range.

The smoothness of the splines also sets the accuracy of the :ref:`fourier-shift-method` (~1e-7 with cubic splines, ~1e-9 with ``spline_order=5``).

Several junctions
-----------------

Junctions in one circuit can have different I-V curves (a list of response functions), different areas (which scale their currents), and different gap voltages. A junction with the gap voltage :math:`r V_\mathrm{gap}` (normalized to the circuit's gap voltage) has the response function :math:`r \, \tilde{I}(V / r)` in the circuit's units (:class:`qmix.respfn.GapScaledRespFn`). Since the phase factors depend only on :math:`V / \omega`, this is the same as simulating the junction in its own units (see :ref:`harmonic-balance`).
