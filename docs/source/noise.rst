.. _noise:

Noise
=====

This page describes how QMix calculates noise: the noise of the junctions, the thermal noise of passive circuits, the noise of amplifiers and transistors, how noise is carried through connected networks, and how a mixer and its IF chain combine into the noise temperature of a receiver. The last section describes how the noise of measured receivers is analyzed (:mod:`qmix.exp`).

The functions are in :mod:`qmix.small_signal` (junctions and mixers), :mod:`qmix.network` (noise in networks, two-port noise parameters) and :mod:`qmix.active` (transistors). The methods follow SuperMix (Ward et al., 1999), and the results agree with it (see the end of this page).

Conventions
-----------

All noise in QMix is a power per unit bandwidth, given as a temperature: a one-sided spectral density divided by Boltzmann's constant :math:`k_B`, so that a matched resistor at the (classical) temperature :math:`T` delivers the noise power :math:`k_B T \Delta f` to a matched load. Noise voltages and currents are RMS values.

Every noise source has a *physical* temperature :math:`T`. Its noise is set by the Callen-Welton (1951) temperature at the frequency :math:`f` of the noise,

.. math::

   T_\mathrm{CW} = \frac{h f}{2 k_B} \coth\left( \frac{h f}{2 k_B T} \right),

which tends to :math:`T` when :math:`h f \ll k_B T`, and to the zero-point fluctuations :math:`h f / 2 k_B` at :math:`T = 0` (e.g., 5.5 K at 230 GHz). QMix uses :math:`T_\mathrm{CW}` for every thermal noise source (embedding impedances, lossy networks, terminations, resistors in transistors, hot and cold loads), so the noise temperatures include the quantum limit consistently. At the IF (a few GHz) and at cryogenic temperatures, :math:`T_\mathrm{CW}` differs from :math:`T` by less than 1%.

Noise sources at different frequencies are uncorrelated, except for the shot noise of a pumped junction, whose sidebands are correlated (below).

Noise of the junctions
----------------------

A pumped junction generates shot noise at all sidebands of the LO, :math:`\omega_m = m \omega_\mathrm{LO} + \omega_\mathrm{IF}`, and since the noise at all sidebands comes from the same time-dependent tunneling current, it is correlated between sidebands. Its correlation matrix :math:`\mathbf{H}` (Tucker and Feldman, 1985; Eqn. :eq:`ss-noise` in :ref:`small-signal`) has the noise of the unpumped junction, :math:`I_{dc}(V) \coth(eV / 2 k_B T)`, at its core: shot noise :math:`2 e I` for :math:`eV \gg k_B T`, the thermal (Johnson) noise of the junction's resistance for :math:`eV \ll k_B T`, and the LO mixes these together at the different sidebands. :func:`qmix.small_signal.noise_matrix` calculates :math:`\mathbf{H}`, one matrix per junction (scaled by the area of the junction; the junctions are uncorrelated).

The junction's noise currents :math:`\delta \mathbf{I}` add to its small-signal currents, :math:`\mathbf{I} = \mathbf{Y} \mathbf{V} + \delta \mathbf{I}`, and reach the IF load through the embedding circuit, as described in :ref:`small-signal`: :func:`qmix.small_signal.output_noise` for one junction with an embedding impedance at each sideband, and :func:`qmix.small_signal.network_output_noise` for one or several junctions in an embedding network.

Thermal noise of passive circuits
---------------------------------

A passive circuit at a physical temperature :math:`T` generates thermal noise that is fixed by its loss (fluctuation-dissipation theorem). QMix uses it in two equivalent forms:

- **Impedance form (Twiss, 1955).** The open-circuit noise voltages of an :math:`N`-port with impedance matrix :math:`\mathbf{Z}` have the correlation matrix

  .. math::

     \langle \mathbf{e} \, \mathbf{e}^\dagger \rangle = 2 k_B T_\mathrm{CW} \left( \mathbf{Z} + \mathbf{Z}^\dagger \right) \Delta f.

  For one port, this is the Johnson-Nyquist noise :math:`4 k_B T_\mathrm{CW} \mathrm{Re}(Z) \Delta f`. The small-signal analysis uses this form for the embedding impedances (:func:`qmix.small_signal.embedding_noise`) and for the embedding networks (``temp`` in :func:`qmix.small_signal.network_output_noise`). The admittance form, :math:`2 k_B T_\mathrm{CW} (\mathbf{Y} + \mathbf{Y}^\dagger)` for the short-circuit noise currents, is used inside the transistor models (below).

- **Wave form (Bosma, 1967).** The noise waves that leave the ports of a network with scattering matrix :math:`\mathbf{S}` (power waves) have the correlation matrix

  .. math::

     \mathbf{C} = T_\mathrm{CW} \left( \mathbf{1} - \mathbf{S} \mathbf{S}^\dagger \right),

  in units of temperature (:meth:`qmix.network.Network.passive_noise`). A lossless network (:math:`\mathbf{S}` unitary) has no noise, and a matched attenuator with loss :math:`L` emits :math:`T_\mathrm{CW} (1 - 1 / L)` from each port, i.e., a noise temperature of :math:`T_\mathrm{CW} (L - 1)` referred to its input. A load with the reflection coefficient :math:`\Gamma` emits a noise wave with :math:`T_\mathrm{CW} (1 - |\Gamma|^2)`.

The two forms describe the same noise. They give a simple check of any noise calculation: a circuit in thermal equilibrium, with every element at one temperature, must deliver exactly :math:`k_B T_\mathrm{CW} (1 - |\Gamma|^2)` to a load (with :math:`\Gamma` the mismatch), however it is connected. The test suite checks this for the small-signal analysis (unpumped junctions at zero bias in a lossy network), and for networks connected, terminated and renormalized in any order.

Noise waves in networks
-----------------------

A :class:`qmix.network.Network` describes a linear circuit by its S-parameters, with power waves :math:`\mathbf{a}` (into the ports) and :math:`\mathbf{b}` (out of the ports), and optionally by the noise waves :math:`\mathbf{b}_n` that leave its ports:

.. math::

   \mathbf{b} = \mathbf{S} \mathbf{a} + \mathbf{b}_n, \qquad
   \mathbf{C} = \frac{\langle \mathbf{b}_n \mathbf{b}_n^\dagger \rangle}{k_B \Delta f}
   \quad \text{(in K; ``net.c``, as SuperMix's C)}.

The diagonal of :math:`\mathbf{C}` is the noise power that leaves each port into a matched (noiseless) load, and the off-diagonal terms are the correlations between ports. Networks without noise have ``c = None`` (noiseless). Every element of a circuit can have its own temperature: ``passive_noise(T)`` gives a passive network its thermal noise (Bosma), :func:`qmix.network.amplifier` gives an amplifier its noise parameters (below), and :mod:`qmix.active` gives transistors their noise.

**Connections.** Connecting two ports, or terminating a port with a load, eliminates *internal* ports :math:`c` and keeps the *external* ports :math:`e`. The waves that enter the internal ports are :math:`\mathbf{a}_c = \boldsymbol{\Gamma} \mathbf{b}_c + \mathbf{a}_n`, where :math:`\boldsymbol{\Gamma}` connects the ports (or holds the reflection coefficients of the loads) and :math:`\mathbf{a}_n` are the noise waves of the loads. Solving for the waves at the internal ports gives the S-matrix of the result, :math:`\mathbf{S}' = \mathbf{S}_{ee} + \mathbf{G} \boldsymbol{\Gamma} \mathbf{S}_{ce}`, and its noise waves

.. math::

   \mathbf{b}_{n}' = \mathbf{b}_{n,e} + \mathbf{G} \left( \boldsymbol{\Gamma} \mathbf{b}_{n,c} + \mathbf{a}_n \right),
   \qquad \mathbf{G} = \mathbf{S}_{ec} \left( \mathbf{1} - \boldsymbol{\Gamma} \mathbf{S}_{cc} \right)^{-1},

so that

.. math::

   \mathbf{C}' = \mathbf{A} \, \mathbf{C} \, \mathbf{A}^\dagger + \mathbf{G} \, \langle \mathbf{a}_n \mathbf{a}_n^\dagger \rangle \, \mathbf{G}^\dagger,
   \qquad \mathbf{A} = \left[ \mathbf{1}, \; \mathbf{G} \boldsymbol{\Gamma} \right],

with :math:`\mathbf{C}` ordered as (external, internal) ports. :meth:`~qmix.network.Network.connect` and :meth:`~qmix.network.Network.terminate` (with ``temp`` for a noisy load) do this. Two connected ports are first referred to a common real impedance.

**Reference impedances.** Changing the reference impedances of the ports (:meth:`~qmix.network.Network.renormalize`) mixes the incident and outgoing waves at each port, :math:`\mathbf{a}' = \boldsymbol{\alpha} \mathbf{a} + \boldsymbol{\beta} \mathbf{b}` and :math:`\mathbf{b}' = \boldsymbol{\gamma} \mathbf{a} + \boldsymbol{\delta} \mathbf{b}` (diagonal matrices). With :math:`\mathbf{b} = \mathbf{S} \mathbf{a} + \mathbf{b}_n`, the new noise waves are

.. math::

   \mathbf{b}_n' = \left( \boldsymbol{\delta} - \mathbf{S}' \boldsymbol{\beta} \right) \mathbf{b}_n,
   \qquad \mathbf{C}' = \mathbf{T} \mathbf{C} \mathbf{T}^\dagger, \quad \mathbf{T} = \boldsymbol{\delta} - \mathbf{S}' \boldsymbol{\beta}.

The physical noise (e.g., the power delivered to a given load) doesn't depend on the reference impedances: a passive network in equilibrium still satisfies Bosma's theorem with the new :math:`\mathbf{S}'`.

**Noise temperature.** With all ports matched, the noise temperature from port :math:`i` to port :math:`o` is the output noise referred to the input, :math:`C_{oo} / |S_{oi}|^2` (:meth:`~qmix.network.Network.noise_temperature`, SuperMix's ``tn``). For example, an IF chain built from an isolator, a cable and an amplifier::

    isolator = circulator(freq).terminate(3, 50., temp=4.)       # 1 -> 2; reflections end in a 4 K load
    cable = transmission_line(freq, 50., gamma, length).passive_noise(20.)
    chain = isolator.connect(2, hemt('fhx13x', freq, 4.), 1).connect(2, cable, 1)
    chain.noise_temperature(2, 1)                               # in K

Two-port noise parameters
-------------------------

The noise of an amplifier depends on the impedance of the source that drives it. With a noiseless source of reflection coefficient :math:`\Gamma_s` at port 1 (and any load at port 2), the noise at the output, referred to the input, is

.. math::

   T(\Gamma_s) = \frac{\mathbf{w}^\dagger \mathbf{C} \mathbf{w}}{1 - |\Gamma_s|^2},
   \qquad \mathbf{w} = \left( \Gamma_s, \frac{1 - \Gamma_s S_{11}}{S_{21}} \right)^*,

since the noise wave :math:`b_{n,1}` is reflected by the source and returns to the amplifier, where it adds to :math:`b_{n,2}` (the output noise is :math:`|S_{21} / (1 - \Gamma_s S_{11})|^2 \, \mathbf{w}^\dagger \mathbf{C} \mathbf{w}`, and the gain from the source is :math:`|S_{21}|^2 (1 - |\Gamma_s|^2) / |1 - \Gamma_s S_{11}|^2`). Writing :math:`\mathbf{w} = \Gamma_s^* \mathbf{p} + \mathbf{q}`, with :math:`\mathbf{p} = (1, -S_{11}^* / S_{21}^*)` and :math:`\mathbf{q} = (0, 1 / S_{21}^*)`,

.. math::

   T(\Gamma_s) \, (1 - |\Gamma_s|^2) = Q + 2 \, \mathrm{Re}(\Gamma_s^* X) + P |\Gamma_s|^2,
   \qquad P = \mathbf{p}^\dagger \mathbf{C} \mathbf{p}, \quad Q = \mathbf{q}^\dagger \mathbf{C} \mathbf{q}, \quad X = \mathbf{q}^\dagger \mathbf{C} \mathbf{p}.

This has the familiar form

.. math::

   T(\Gamma_s) = T_\mathrm{min} + \frac{4 T_0 R_n}{Z_0} \, \frac{|\Gamma_s - \Gamma_\mathrm{opt}|^2}{(1 - |\Gamma_s|^2) \, |1 + \Gamma_\mathrm{opt}|^2},
   \qquad T_0 = 290~\mathrm{K},

with the minimum noise temperature :math:`T_\mathrm{min}`, the optimum source reflection coefficient :math:`\Gamma_\mathrm{opt}` and the noise resistance :math:`R_n`. Comparing the coefficients of :math:`|\Gamma_s|^2`, :math:`\Gamma_s` and 1 gives, with :math:`u = 4 T_0 R_n / Z_0 |1 + \Gamma_\mathrm{opt}|^2`,

.. math::

   P = u - T_\mathrm{min}, \qquad X = -u \, \Gamma_\mathrm{opt}, \qquad Q = T_\mathrm{min} + u \, |\Gamma_\mathrm{opt}|^2,

so :math:`u^2 - (P + Q) u + |X|^2 = 0`, and the root with :math:`|\Gamma_\mathrm{opt}| < 1` is :math:`u = [(P + Q) + \sqrt{(P + Q)^2 - 4 |X|^2}] / 2`. Then :math:`T_\mathrm{min} = u - P`, :math:`\Gamma_\mathrm{opt} = -X / u` and :math:`R_n = u Z_0 |1 + \Gamma_\mathrm{opt}|^2 / 4 T_0` (:func:`qmix.network.noise_parameters`). :func:`qmix.network.noise_temperature_source` gives :math:`T` for any source impedance.

The same relations, read backwards, give :math:`P`, :math:`Q`, :math:`X` and thereby :math:`\mathbf{C}` from the noise parameters: :func:`qmix.network.amplifier` builds a network from a data sheet (S-parameters and noise parameters), and :func:`qmix.network.read_touchstone` does this for ``.s2p`` files that end with noise parameters (minimum noise figure, :math:`\Gamma_\mathrm{opt}`, :math:`R_n / Z_0`).

:func:`qmix.network.available_gain` gives the available gain from a source impedance (including the source mismatch that is reflected back through the network), and :func:`qmix.network.stability_k` the Rollett stability factor.

Transistors
-----------

:func:`qmix.active.fet` is a field-effect transistor (e.g., a HEMT) in a common-source configuration, with the small-signal equivalent circuit and the noise model of Pospieszalski (1989), as SuperMix's ``fet``:

- the **intrinsic transistor**: the gate-source capacitance :math:`C_{gs}` in series with the channel resistance :math:`r_{gs}`, the voltage across :math:`C_{gs}` controlling the drain current :math:`g_m e^{-j \omega \tau} V_{C_{gs}}` (transit time :math:`\tau`), the output resistance :math:`r_{ds}` and capacitance :math:`C_{ds}`, and the feedback capacitance :math:`C_{gd}`;
- the **parasitics**: the gate, drain and source lead resistances and inductances (:math:`r_g, L_g`, :math:`r_d, L_d`, :math:`r_s, L_s`; the source lead is common to the input and output loops) and the pad capacitances :math:`C_{pg}` and :math:`C_{pd}` to ground.

In Pospieszalski's model, all of the noise is thermal noise of the resistors: :math:`r_{gs}` at the gate temperature :math:`T_g` (about the physical temperature), :math:`r_{ds}` at the much higher drain temperature :math:`T_d` (several hundred K even for a transistor at 4 K: the hot electrons in the channel), and the parasitic resistances at the physical temperature. For the intrinsic transistor (without :math:`C_{gd}`), this gives the closed form

.. math::

   T_\mathrm{min} = 2 \frac{f}{f_T} \sqrt{g_{ds} r_{gs} T_g T_d + \left( \frac{f}{f_T} \right)^2 r_{gs}^2 g_{ds}^2 T_d^2} + 2 \left( \frac{f}{f_T} \right)^2 r_{gs} g_{ds} T_d,
   \qquad f_T = \frac{g_m}{2 \pi C_{gs}},

with :math:`g_{ds} = 1 / r_{ds}`, which QMix reproduces to round-off.

QMix solves the circuit by nodal analysis: the admittance matrix of all nodes, with the noise currents of the resistors (:math:`4 k_B T_\mathrm{CW} \mathrm{Re}(Y)` for each, uncorrelated), and the voltage-controlled current source of the transconductance. Eliminating the internal nodes (Kron reduction) gives the admittance matrix of the two ports and the correlation matrix of their short-circuit noise currents, :math:`\mathbf{Y}` and :math:`\mathbf{C}_I`:

.. math::

   \mathbf{Y} = \mathbf{Y}_{pp} - \mathbf{Y}_{pi} \mathbf{Y}_{ii}^{-1} \mathbf{Y}_{ip},
   \qquad \mathbf{C}_I = \mathbf{T} \mathbf{C}_\mathrm{nodes} \mathbf{T}^\dagger, \quad \mathbf{T} = \left[ \mathbf{1}, \; -\mathbf{Y}_{pi} \mathbf{Y}_{ii}^{-1} \right].

With power waves at a real reference :math:`Z_0`, :math:`\mathbf{I} = \mathbf{Y} \mathbf{V} + \mathbf{i}_n` becomes :math:`\mathbf{S} = (\mathbf{1} + Z_0 \mathbf{Y})^{-1} (\mathbf{1} - Z_0 \mathbf{Y})` and :math:`\mathbf{b}_n = -\sqrt{Z_0} (\mathbf{1} + Z_0 \mathbf{Y})^{-1} \mathbf{i}_n`. Elements with zero impedance (e.g., no lead inductance) join their nodes.

:func:`qmix.active.hemt` has SuperMix's ready-made transistors (Fujitsu FHX13X and FHR02X, Kukje KH1032, and two TRW chip transistors), with the same rule for the drain temperature (constant below ~5 K, rising linearly to its room-temperature value). For example, the FHX13X at 4 K has a minimum noise temperature of 1.3 K at 5 GHz, but 12 K with a 50 :math:`\Omega` source, since its optimum source impedance is ~(20 + 150j) :math:`\Omega`.

The mixer and its IF chain
--------------------------

The noise temperature of a receiver is often estimated as :math:`T_\mathrm{rx} = T_\mathrm{mix} + T_\mathrm{IF} / G_\mathrm{mix}`, with the noise temperature :math:`T_\mathrm{IF}` of the IF amplifier measured with a 50 :math:`\Omega` source. But the IF output impedance of an SIS mixer is not 50 :math:`\Omega`, and it depends on the bias (it can even be negative, near the photon steps), so the noise of the amplifier, and the gain into it, depend on the mixer. The amplifier also sends noise back into the mixer, part of which is reflected.

QMix connects the two exactly. Seen from its IF port, with all other sidebands terminated, the mixer is a linear source: a Thevenin voltage (from the signal at the input sideband, and from all noise sources) in series with the output impedance :math:`z_\mathrm{out}` (:func:`qmix.small_signal.if_output`). The current into any load :math:`z_L` is :math:`V_T / (z_\mathrm{out} + z_L)` for every source, so the ratio of the load currents at two loads gives :math:`z_\mathrm{out}` exactly. The Thevenin voltages follow from the power delivered to one load, :math:`|V_T|^2 \mathrm{Re}(z_L) / |z_\mathrm{out} + z_L|^2` (the available power, :math:`|V_T|^2 / 4 \mathrm{Re}(z_\mathrm{out})`, is not used, since it isn't defined for a negative output resistance).

:func:`qmix.small_signal.receiver_noise_temperature` then connects this source to port 1 of the IF chain, a noisy two-port :class:`~qmix.network.Network` whose port 2 drives a matched load. The source launches the power wave :math:`a_s = V_T \sqrt{Z_0} / (z_\mathrm{out} + Z_0)` (with the reference :math:`Z_0` of port 1), which reaches the output as :math:`S_{21} a_s / (1 - \Gamma_s S_{11})`, with :math:`\Gamma_s` the reflection coefficient of :math:`z_\mathrm{out}`. This gives the gain of the receiver and the output noise of the mixer. The noise of the chain is that of the chain terminated by the (noiseless) output impedance of the mixer, which includes the noise that the chain sends back towards the mixer and that is reflected. The receiver noise temperature is the sum of both output noises, divided by the gain, without the noise of the source at the input sideband (single sideband).

Exact checks: a noiseless, matched IF chain gives :func:`qmix.small_signal.network_noise_temperature` with that IF load, and a noisy attenuator in the IF chain gives the same result as the attenuator folded into the IF network of the mixer, at its temperature. :doc:`multi-junction-mixer` compares the receiver noise with an isolator and a HEMT with the simple estimate.

Mixers with several ports, and noisy embedding circuits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The functions above take the embedding circuit at each sideband as an impedance matrix at one temperature. :func:`qmix.small_signal.mixer_network` takes :class:`~qmix.network.Network` objects instead, with any number of external ports, so every element of the RF and IF circuits can have its own temperature (``passive_noise``), and transistors and measured amplifiers can be part of them. It treats the junctions as one more network with noise, :math:`\mathbf{S}_J = (\mathbf{1} + \mathbf{Y})^{-1} (\mathbf{1} - \mathbf{Y})` and :math:`\mathbf{C}_J` from :math:`\mathbf{H}` (the same conversion from an admittance matrix and noise currents as for the transistors above). It then connects the junctions to the circuits at all sidebands with the connection formulas of this page. The result is the mixer as a noisy network over all external ports and sidebands, like SuperMix's ``mixer``. See :ref:`mixer-ports`.

Measured noise
--------------

:mod:`qmix.exp` analyzes measured hot/cold IF power and DC IF power, with the same conventions:

- **Calibration of the IF power (Woody, 1985).** Above the gap, the unpumped junction is a shot-noise source with a known noise temperature: :math:`e I R_\mathrm{dyn} / 2 k_B`, which rises with the bias voltage at :math:`e / 2 k_B = 5.8` K/mV (for a dynamic resistance equal to :math:`R_n`). Fitting a line to the measured DC IF power above the gap gives the scale of the IF power in K, and its offset gives the noise of the IF chain, :math:`T_\mathrm{IF}` (``DCData.if_noise``). This calibration refers the IF power to a reference plane with an impedance of :math:`R_n` (the junction above the gap), i.e., it ignores the mismatch between the junction and the IF chain.
- **Y-factor.** With hot and cold loads at the physical temperatures :math:`T_h` and :math:`T_c`, the receiver noise temperature is :math:`T_\mathrm{rx} = (T_{h,\mathrm{CW}} - Y T_{c,\mathrm{CW}}) / (Y - 1)`, with :math:`Y = P_h / P_c` and the Callen-Welton temperatures of the loads at the RF frequency, and the gain (DSB, in the calibrated units) is :math:`(P_h - P_c) / (T_{h,\mathrm{CW}} - T_{c,\mathrm{CW}})`.
- **Comparison with a simulation** (:meth:`qmix.exp.exp_data.PumpedData.mixer_noise`). The receiver is modelled as an RF/optics stage (gain :math:`G_\mathrm{RF}`, noise :math:`T_\mathrm{RF}`) in front of the simulated mixer (DSB gain :math:`G_\mathrm{mix}` into the IF load :math:`Z_\mathrm{IF}`, noise :math:`T_\mathrm{mix}`), followed by the IF noise:

  .. math::

     G = G_\mathrm{RF} \, G_\mathrm{cal}, \qquad
     T_\mathrm{rx} = T_\mathrm{RF} + \frac{T_\mathrm{mix} + T_\mathrm{IF} / G_\mathrm{cal}}{G_\mathrm{RF}},
     \qquad G_\mathrm{cal} = \frac{G_\mathrm{mix}}{1 - |\Gamma|^2}, \quad \Gamma = \frac{Z_\mathrm{IF} - R_n}{Z_\mathrm{IF} + R_n}.

  :math:`G_\mathrm{cal}` is the simulated gain referred to the same reference plane as the measured gain (:math:`R_n`). Only :math:`G_\mathrm{RF}` and :math:`T_\mathrm{RF}` are fitted, so the bias dependence of the measured gain and noise is a test of the simulation. The IF noise term, :math:`T_\mathrm{IF} / (G_\mathrm{RF} G_\mathrm{cal})`, doesn't depend on the mismatch factor, but the mixer's share, :math:`T_\mathrm{mix} / G_\mathrm{RF}`, does.

Comparison with SuperMix
------------------------

The noise calculations agree with SuperMix, with SuperMix's physical constants (CODATA 1986), which set the Callen-Welton temperatures:

- the junction noise matrix :math:`\mathbf{H}`, and the noise of the mixer delivered to the IF load, to ~1e-15 (``profile/supermix/compare_noise.py``);
- passive elements at different temperatures, connected and terminated, and SuperMix's HEMT models: the S-parameters and the noise wave correlation matrices to ~1e-14 (``compare_noise_networks.py``);
- the IF port of the mixer with the RF sidebands terminated by noisy impedances (SuperMix's ``mixer::get_term_data()``): the output impedance to ~1e-14 and the output noise to ~1e-8 (limited by SuperMix's volt-to-frequency constant, which differs slightly from its own :math:`e / h`);
- whole mixers with several ports and elements at different temperatures (an LO coupler with attenuators at 300 K and lossy tuning lines; a balanced mixer with two junctions and 180 degree hybrids at RF and IF), with SuperMix's LO state: the S-matrix over all ports and sidebands to ~3e-14 and the noise correlation matrix to ~1e-9 (``compare_mixer_ports.py``). SuperMix's volt-to-frequency constant (8.2e-9 off :math:`e / h`) shifts the sideband frequencies, so the reference frequencies of the lines are scaled by the same ratio for SuperMix; otherwise the lines' phases differ by enough to give errors of ~5e-7.

The reference data are in ``tests/supermix-data/`` and are checked by ``tests/test_supermix_reference.py``, so the test suite runs these comparisons without SuperMix.
