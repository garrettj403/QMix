.. _mtsda:

Multi-Tone Spectral Domain Analysis
===================================

This page describes how QMix calculates the quasiparticle tunneling current through an SIS junction when the voltage across the junction is known. The voltage can contain any number of tones (e.g., a local oscillator, an RF signal and the IF), each with any number of harmonics.

All quantities are normalized, as everywhere in QMix: voltages to the gap voltage :math:`V_\mathrm{gap}`, currents to the gap current :math:`I_\mathrm{gap} = V_\mathrm{gap} / R_n`, impedances to the normal-state resistance :math:`R_n`, and frequencies to the gap frequency :math:`f_\mathrm{gap} = e V_\mathrm{gap} / h`. In these units, a frequency is equal to the photon voltage :math:`h f / e` (also normalized to the gap voltage).

The response function
---------------------

In Tucker's theory of quasiparticle tunneling (Tucker and Feldman, 1985), everything about the junction itself is contained in its *response function*

.. math::

   \tilde{I}(V) = I_{kk}(V) + j \, I_{dc}(V),

where :math:`I_{dc}(V)` is the DC I-V curve of the unpumped junction and :math:`I_{kk}(V)` is its Kramers-Kronig transform. The DC I-V curve gives the in-phase (dissipative) part of the response, and the Kramers-Kronig transform gives the quadrature (reactive) part. The reactive part is what makes the junction impedance complex near the gap.

In QMix, the response function is built by the classes in :mod:`qmix.respfn`, either from an I-V curve model (e.g., :class:`qmix.respfn.RespFnPolynomial`) or from experimental data (:class:`qmix.respfn.RespFnFromIVData`). The Kramers-Kronig transform is calculated with an FFT-based Hilbert transform (:func:`qmix.mathfn.kktrans.kk_trans`), and both curves are interpolated with splines so that :math:`\tilde{I}` can be evaluated at any voltage.

One tone
--------

Consider a junction with a DC bias voltage :math:`V_0` and a sinusoidal voltage at frequency :math:`\omega`:

.. math::

   V(t) = V_0 + |V_\omega| \cos(\omega t + \phi).

The voltage modulates the phase of the quasiparticle wavefunctions on one side of the barrier by the *phase factor*

.. math::

   W(t) = \exp\left[ -j \int |V_\omega| \cos(\omega t' + \phi) \, \mathrm{d}t' \right]
        = \sum_{n=-\infty}^{\infty} J_n(\alpha) \, e^{-j n \phi} \, e^{-j n \omega t},

where the second form follows from the Jacobi-Anger expansion, :math:`J_n` is a Bessel function of the first kind, and

.. math::

   \alpha = \frac{|V_\omega|}{\omega}

is the *drive level* (in physical units, :math:`\alpha = e |V_\omega| / \hbar \omega`). Each term in the sum is a quasiparticle that has absorbed (:math:`n > 0`) or emitted (:math:`n < 0`) :math:`|n|` photons. The DC current is the classic photon-assisted tunneling result of Tien and Gordon:

.. math::

   I_{dc}^{\mathrm{pumped}}(V_0) = \sum_{n=-\infty}^{\infty} J_n^2(\alpha) \, I_{dc}(V_0 + n \omega).

This produces the photon steps in the pumped I-V curve, at :math:`V_0 = 1 - n \omega` below the gap.

One tone with harmonics
-----------------------

In general, the voltage at a tone also has harmonics, :math:`p = 1, 2, \ldots, P`:

.. math::

   V(t) = V_0 + \sum_{p=1}^{P} |V_{p}| \cos(p \omega t + \phi_p).

The phase factor is then a product of one Jacobi-Anger series per harmonic, each with its own drive level :math:`\alpha_p = |V_p| / (p \omega)` and coefficients

.. math::

   c^{(p)}_n = J_n(\alpha_p) \, e^{-j n \phi_p}

(Eqns. 5.5 and 5.7 in Kittara's thesis). Collecting the terms by their overall frequency :math:`k \omega` gives

.. math::

   W(t) = \sum_{k} C_k \, e^{-j k \omega t},
   \qquad
   C_k = \sum_{n_1 + 2 n_2 + \cdots + P n_P = k} \; \prod_{p=1}^{P} c^{(p)}_{n_p},

where :math:`C_k` are the *phase factor coefficients* of the tone (Eqn. 5.12). QMix calculates them in :func:`qmix.qtcurrent.calculate_phase_factor_coeff`, by convolving the coefficients of the harmonics one at a time. The sum over :math:`k` is truncated at :math:`|k| \le B`, where :math:`B` is the summation limit (``num_b``). Since :math:`J_n(\alpha)` falls off quickly once :math:`|n| > \alpha`, :math:`B` must be somewhat larger than the drive level; :func:`qmix.qtcurrent.suggest_num_b` estimates it from a solved junction voltage.

Multiple tones
--------------

Now consider :math:`F` tones with frequencies :math:`\omega_1, \ldots, \omega_F` that are not harmonically related (e.g., an LO and an RF signal), each with its own harmonics. The phase factor of the total voltage is the product of the phase factors of the individual tones, so it is described by the coefficients :math:`C^{(f)}_k` of each tone :math:`f`, calculated as above:

.. math::

   W(t) = \prod_{f=1}^{F} \sum_{k_f} C^{(f)}_{k_f} \, e^{-j k_f \omega_f t}.

This is the central idea of *multi-tone spectral domain analysis*: the phase factor is never formed in the time domain. Each tone is described by its own set of coefficients, and the tunneling current is assembled directly at the frequencies of interest.

The tunneling current
---------------------

The tunneling current at an output frequency :math:`\omega` (e.g., 0 for the DC current, the LO frequency, or the IF) comes from every combination of tone harmonics :math:`\mathbf{a} = (a_1, \ldots, a_F)` that lands on that frequency,

.. math::

   a_1 \omega_1 + a_2 \omega_2 + \cdots + a_F \omega_F = \omega.

For each combination, the contribution is given by a sum over the summation indices of all tones (Eqns. 5.25 and 5.35 in Kittara's thesis):

.. math::
   :label: mtsda-sum

   R_{\mathbf{a}} + j S_{\mathbf{a}} = \sum_{k_1 = -B_1}^{B_1} \cdots \sum_{k_F = -B_F}^{B_F}
   \left[ \prod_{f=1}^{F} C^{(f)}_{k_f} \, C^{(f)*}_{k_f + a_f} \right]
   \tilde{I}\!\left( V_0 + \sum_{f=1}^{F} k_f \omega_f \right).

The response function is evaluated at the bias voltage shifted by every combination of photon energies, and each value is weighted by products of the phase factor coefficients. The current phasor at :math:`\omega` is then (Eqn. 5.36)

.. math::

   I_{\omega} = \sum_{\mathbf{a}} \left[ \left( S_{\mathbf{a}} + S_{-\mathbf{a}} \right) - j \left( R_{\mathbf{a}} - R_{-\mathbf{a}} \right) \right],

and the DC current is :math:`I_{0} = S_{\mathbf{0}}`. For one tone and one harmonic, :math:`S_{\mathbf{0}}` reduces to the Tien-Gordon formula above.

With commensurate tones, combinations :math:`\mathbf{a} \ne \mathbf{0}` can land on DC too (e.g., :math:`\omega_{USB} + \omega_{LSB} - 2 \, \omega_{LO} = 0`). Then :math:`-\mathbf{a}` lands on DC as well, but the term for :math:`\mathbf{a}` already contains :math:`-\mathbf{a}`, so each pair is counted once, and only its real part, :math:`S_{\mathbf{a}} + S_{-\mathbf{a}}`, contributes (the imaginary parts of the two terms cancel):

.. math::

   I_0 = S_{\mathbf{0}} + \sum_{\{\mathbf{a}, -\mathbf{a}\}} \left( S_{\mathbf{a}} + S_{-\mathbf{a}} \right).

Three practical points follow:

- **Which combinations contribute.** QMix includes all combinations with :math:`|a_f| \le P` (the number of harmonics). When the tones are commensurate, combinations with larger indices can land on the same output frequency, e.g., :math:`2 \, \omega_{LO} - \omega_{LSB} = \omega_{USB}` for a mixer with the LO, both sidebands and the IF as tones. Some of these are first order in the signals, so QMix also includes every combination whose contribution could exceed a small fraction (``MIXING_TOL``) of the current at that frequency. To decide which frequencies are equal, QMix rounds them to 4 decimal places (normalized), so tones closer together than about :math:`10^{-4} f_\mathrm{gap}` cannot be told apart.
- **Cost.** Equation :eq:`mtsda-sum` has :math:`\prod_f (2 B_f + 1)` terms for every bias voltage and every combination :math:`\mathbf{a}`. QMix evaluates the response function once at all of the shifted voltages (:func:`qmix.qtcurrent.interpolate_respfn`) and then evaluates all of the combinations together, in batches. The cost still grows *multiplicatively* with the number of tones. With five or more tones, or with large summation limits, the Fourier-shift method (:ref:`below <fourier-shift-method>`) is more efficient.
- **The junction voltage must be known.** These equations give the current for a given voltage across the junction, :math:`V_{f,p}` for every tone :math:`f` and harmonic :math:`p`. In a real circuit, this voltage depends on the current that the junction draws. Harmonic balance (next page) solves this.

In QMix, the voltages are stored in an array ``vj[f, p, i]`` (tone, harmonic, bias voltage) with the tone and harmonic axes indexed from 1. The current is calculated with :func:`qmix.qtcurrent.qtcurrent`, which takes the junction voltage, the embedding circuit (for the frequencies), the response function, and the output frequencies.

.. _fourier-shift-method:

The Fourier-shift method
------------------------

QMix provides two ways to evaluate the sum over the phase factor coefficients that gives the quasiparticle tunneling current: the *direct* summation, which is the method described by Kittara (2002) and used by QMix since its first release, and the *Fourier-shift* method, which was added to make simulations with many tones (or large summation limits) practical. This section describes the Fourier-shift method, when to use it, and what accuracy to expect.

The sum that has to be evaluated
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In multi-tone spectral domain analysis, the junction is driven by :math:`F` non-harmonically related tones with frequencies :math:`\omega_1, \ldots, \omega_F`. For each tone :math:`f`, the phase factor coefficients :math:`C^{(f)}_k` (Eqn. 5.12 in Kittara's thesis) are known for :math:`k = -B_f, \ldots, B_f`, where :math:`B_f` is the summation limit (``num_b`` in QMix). The tunneling current at an output frequency :math:`\omega` is assembled from the harmonic combinations :math:`\mathbf{a} = (a_1, \ldots, a_F)` for which :math:`a_1 \omega_1 + \cdots + a_F \omega_F = \omega`. For each such combination, Eqn. 5.25 (and its generalization, Eqn. 5.35) gives

.. math::
   :label: direct-sum

   R_{\mathbf{a}} + j S_{\mathbf{a}} = \sum_{k_1 = -B_1}^{B_1} \cdots \sum_{k_F = -B_F}^{B_F}
   \left[ \prod_{f=1}^{F} P^{(f)}_{a_f}(k_f) \right]
   \tilde{I}\!\left( V_b + \sum_{f=1}^{F} k_f \omega_f \right),

where :math:`V_b` is the bias voltage, :math:`\tilde{I}(V) = I_{kk}(V) + j I_{dc}(V)` is the response function, and

.. math::

   P^{(f)}_{a}(k) = C^{(f)}_{k} \, C^{(f)*}_{k+a}

are the *pair products* of one tone. The current at :math:`\omega` then follows from Eqn. 5.36:

.. math::

   \tilde{I}_{\omega} = \sum_{\mathbf{a}} \left[ \left( S_{\mathbf{a}} + S_{-\mathbf{a}} \right) - j \left( R_{\mathbf{a}} - R_{-\mathbf{a}} \right) \right].

The weight in square brackets in :eq:`direct-sum` factorizes into one term per tone, but the response function does not: its argument contains all of the summation indices at once. The direct method therefore has to evaluate :math:`\tilde{I}` on the full grid of index combinations. For every bias point this is

.. math::

   N_{\mathrm{direct}} = \prod_{f=1}^{F} \left( 2 B_f + 1 \right)

values, which are stored in the response function matrix (``resp_matrix`` in QMix) and visited once per harmonic combination. Both the memory and the time per current calculation grow *multiplicatively* with the number of tones. For four tones with ``num_b = (15, 10, 10, 15)`` and 201 bias points, the matrix is 1.4 GB; for five tones with ``num_b = (15, 10, 10, 15, 15)`` it would be 42 GB.

Factorizing the shift
~~~~~~~~~~~~~~~~~~~~~

The Fourier-shift method removes the coupling through the response function by writing :math:`\tilde{I}` as a Fourier series over a period :math:`L` that starts at a voltage :math:`v_0`:

.. math::
   :label: fourier-series

   \tilde{I}(V) \approx \sum_{n=-N}^{N} c_n \, e^{j \tau_n (V - v_0)},
   \qquad \tau_n = \frac{2 \pi n}{L}.

(How the series is constructed, and what "approximately" means, is the subject of the next section.) A shift of the argument is now a product of phase factors:

.. math::

   \tilde{I}\!\left( V_b + \sum_f k_f \omega_f \right)
   = \sum_{n} c_n \, e^{j \tau_n (V_b - v_0)} \prod_{f=1}^{F} e^{j \tau_n k_f \omega_f}.

Substituting this into :eq:`direct-sum` and exchanging the order of summation, the sum over each tone's index can be done on its own:

.. math::
   :label: fourier-sum

   R_{\mathbf{a}} + j S_{\mathbf{a}} = \sum_{n=-N}^{N} c_n \, e^{j \tau_n (V_b - v_0)}
   \prod_{f=1}^{F} M^{(f)}_{a_f}(\tau_n),
   \qquad
   M^{(f)}_{a}(\tau) = \sum_{k=-B_f}^{B_f} P^{(f)}_{a}(k) \, e^{j \tau k \omega_f}.

Each :math:`M^{(f)}_a` is a one-dimensional sum over :math:`2 B_f + 1` terms, evaluated at the :math:`2N + 1` values of :math:`\tau_n`. Over all bias points this is one matrix product between the per-tone *shift matrix* :math:`E^{(f)}_{nk} = e^{j \tau_n k \omega_f}`, which depends only on the frequencies and the summation limits, and the pair products :math:`P^{(f)}_a(k)`, which depend on the junction voltage. The product over tones and the final sum over :math:`n` cost :math:`F` multiplications per mode and bias point. For every bias point, the work is therefore

.. math::

   N_{\mathrm{fourier}} \approx (2N + 1) \left[ \sum_{f=1}^{F} n_{a,f} \left( 2 B_f + 1 \right) + F \, n_{\mathbf{a}} \right],

where :math:`n_{a,f}` is the number of distinct values of :math:`a_f` that occur (at most :math:`2 \, p_{\max} + 1`, with :math:`p_{\max}` the number of harmonics) and :math:`n_{\mathbf{a}}` is the number of harmonic combinations. The cost is *additive* in the tones, and no multi-dimensional response function matrix exists at all: the largest arrays are the :math:`M^{(f)}_a`, with one row per mode and one column per bias point. QMix processes the modes in blocks (``FOURIER_BLOCK``) so that even these stay small.

The structure of :eq:`fourier-sum` is worth a remark. The variable :math:`\tau` is conjugate to voltage, so it plays the role of time: the Fourier transform of the response function with respect to voltage is, up to constants, the time-domain response function :math:`\psi(t)` of Withington and Kollberg (1989). The sum over :math:`n` is therefore a time integral, and :math:`M^{(f)}_a(\tau)` is the time-domain autocorrelation of one tone's phase factor. Withington and Kollberg rejected a time-domain analysis because the response function has to be sampled over many gap-frequency cycles for every current evaluation, and because a multi-tone waveform has no short period over which the output frequency could be extracted. The Fourier-shift method keeps the spectral part of their argument: the output frequency is still selected analytically through the index tuples :math:`\mathbf{a}`, and only the shift of the response function is moved to the :math:`\tau` domain. The number of modes :math:`N` is the counterpart of their number of time samples, which is why, for one or two tones, the direct sum is still cheaper, exactly as they found. With many tones the multiplicative cost of the direct sum takes over and the additive cost of :eq:`fourier-sum` wins.

Constructing the Fourier series
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The response function is not periodic: :math:`I_{dc}(V)` grows linearly for large :math:`|V|`. It is therefore multiplied by a window :math:`w(V)` before the series is formed. The window is exactly one on the interval

.. math::

   \left[ v_{lo}, \, v_{hi} \right] = \left[ \min V_b - \sum_f B_f \omega_f, \;\; \max V_b + \sum_f B_f \omega_f \right],

which contains every voltage at which :eq:`direct-sum` evaluates :math:`\tilde{I}`, and it falls smoothly to zero over a taper of width :math:`T` (``FOURIER_TAPER``, 3 by default) on either side. The period is :math:`L = v_{hi} - v_{lo} + 2T` and it starts at :math:`v_0 = v_{lo} - T`. The taper is built from the infinitely differentiable step

.. math::

   h(x) = \frac{e^{-1/x}}{e^{-1/x} + e^{-1/(1-x)}}, \qquad 0 < x < 1,

with :math:`h = 0` for :math:`x \le 0` and :math:`h = 1` for :math:`x \ge 1`, so that

.. math::

   w(V) = h\!\left( \frac{V - v_0}{T} \right) h\!\left( \frac{v_0 + L - V}{T} \right).

The windowed function :math:`w \tilde{I}` vanishes with all of its derivatives at both ends of the period, so its periodic extension is as smooth as :math:`\tilde{I}` itself. Its Fourier coefficients are obtained from a single FFT of :math:`M = 2N + 1` equally spaced samples,

.. math::

   c_n = \frac{1}{M} \sum_{m=0}^{M-1} w(v_m) \, \tilde{I}(v_m) \, e^{-2 \pi j n m / M},
   \qquad v_m = v_0 + \frac{m}{M} L,

which is the trapezoidal rule and is spectrally accurate for a smooth periodic function.

Two points follow from this construction. First, inside :math:`[v_{lo}, v_{hi}]` the window is exactly one, so it introduces no approximation whatsoever; the only approximation in the whole method is the truncation of the series at :math:`|n| \le N` in :eq:`fourier-series`. Second, the series is built once per response function, bias voltage grid, set of frequencies and set of summation limits, and it does not depend on the junction voltage. QMix therefore builds it in :func:`qmix.qtcurrent.interpolate_respfn`, which returns a :class:`qmix.qtcurrent.FourierResp` object in place of the response function matrix, and reuses it across all of the current calculations in a harmonic balance run.

Accuracy
~~~~~~~~

How quickly the series converges depends on how smooth the response function is. In QMix the response function is a spline through the DC I-V curve and its Kramers-Kronig transform. A cubic spline has jumps in its third derivative at the knots, so its Fourier coefficients decay only like :math:`n^{-4}`; a quintic spline (``spline_order=5`` when constructing the :class:`qmix.respfn.RespFn`) has jumps in the fifth derivative and its coefficients decay like :math:`n^{-6}`. The table lists the largest error of the truncated series, relative to the spline it represents, over a window from -5 to 8 for the polynomial I-V model (``RespFnPolynomial(50)``). The error is always largest at the gap voltage, where the knots are densest.

===========  ===============  ===============
:math:`N`    cubic spline     quintic spline
===========  ===============  ===============
2000         3e-5             1e-6
4000         8e-6             1e-7
8000         8e-7             3e-9
16000        8e-8             5e-11
32000        1e-8             2e-12
===========  ===============  ===============

With the default of :math:`N = 8000` modes (``qmix.qtcurrent.NUM_MODES``), the tunneling currents from the Fourier-shift method differ from the direct method by roughly one part in :math:`10^6` with cubic splines and by less than one part in :math:`10^7` with quintic splines. For comparison, the splines themselves represent the underlying I-V data to a default tolerance of :math:`10^{-3}` (``max_interp_error``), so both methods are far more accurate than the response function is a representation of the junction. If the Fourier-shift method is going to be used, quintic splines are recommended: they cost nothing extra at run time and remove most of the difference between the two methods.

Two limitations follow from the dependence on smoothness. The method cannot be used with :class:`qmix.respfn.RespFnPerfect` without smearing, whose DC I-V curve is discontinuous at the gap: the series then converges too slowly to be useful (Gibbs oscillations). And the direct method remains the reference for the stored benchmark values, which are checked to 14 decimal places.

Cost
~~~~

The two methods have opposite scaling, so neither is best everywhere. For a small number of tones with modest summation limits, the direct method is faster: for the four-tone benchmark (``num_b = (10, 5, 5, 5)``, 201 bias points) it takes about 40 ms where the Fourier-shift method takes about 0.6 s. The Fourier-shift method takes over when the product of the summation limits becomes large, which is what happens with five or more tones, or with large ``num_b`` on several tones (for example, a strongly driven IF tone in a saturation study). The following were measured on the same machine for five tones at 201 bias points.

=============================  ===========================  =============================
``num_b``                      direct                       Fourier-shift (:math:`N = 8000`)
=============================  ===========================  =============================
(6, 4, 4, 4, 4)                0.3 s, 270 MB matrix         1.2 s
(8, 5, 5, 5, 5)                0.9 s, 800 MB matrix         1.3 s
(15, 10, 10, 15, 15)           42 GB matrix (not feasible)  1.4 s
=============================  ===========================  =============================

The time of the Fourier-shift method is almost independent of ``num_b``, because the shift matrices are small and the work is dominated by the :math:`(2N+1) \times n_{pts}` products over the modes.

Using it
~~~~~~~~

The method is selected with the ``method`` argument of :func:`qmix.qtcurrent.qtcurrent`, :func:`qmix.qtcurrent.interpolate_respfn` and :func:`qmix.harmonic_balance.harmonic_balance`:

- ``'direct'``: the direct summation.
- ``'fourier'``: the Fourier-shift method.
- ``'auto'`` (the default): the direct method, unless the response function matrix would be larger than ``qmix.qtcurrent.MAX_RESP_MATRIX_BYTES`` (2 GB by default), in which case the Fourier-shift method is used and a notice is printed when ``verbose`` is true.

For example, a five-tone simulation with quintic splines:

.. code-block:: python

   import qmix

   resp = qmix.respfn.RespFnPolynomial(50, spline_order=5)

   cct = qmix.circuit.EmbeddingCircuit(5, 1)
   cct.freq[1:] = [0.30, 0.33, 0.27, 0.03, 0.07]
   # ... set cct.vt and cct.zt ...

   num_b = (15, 10, 10, 15, 15)
   vj = qmix.harmonic_balance.harmonic_balance(cct, resp, num_b, method='fourier')
   idc = qmix.qtcurrent.qtcurrent(vj, cct, resp, 0., num_b, method='fourier')

As with the direct method, the response function representation can be built once and reused when ``qtcurrent`` is called repeatedly with the same circuit:

.. code-block:: python

   fresp = qmix.qtcurrent.interpolate_respfn(cct, resp, num_b, method='fourier', num_modes=16000)
   idc = qmix.qtcurrent.qtcurrent(vj, cct, resp, 0., num_b, resp_matrix=fresp)

The number of modes is set by ``num_modes`` (default ``qmix.qtcurrent.NUM_MODES``, 8000). Doubling it roughly doubles the run time, and improves the accuracy by the factors in the table above. The :class:`qmix.qtcurrent.FourierResp` object has a ``resp`` method that evaluates the truncated series, which is a convenient way to check the accuracy of a given ``num_modes`` against the response function directly:

.. code-block:: python

   import numpy as np

   v = np.linspace(-1, 3, 1001)
   error = np.abs(fresp.resp(v) - resp(v)).max()

:doc:`many-tones` compares the two methods on three- and five-tone simulations (speed, memory and accuracy).
