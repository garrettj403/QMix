.. _conventions:

Conventions and Units
=====================

This page collects the conventions that are used throughout QMix: units and normalization, phasors, noise, networks and the layout of the arrays.

Normalization
-------------

Simulations of the junctions are normalized:

- voltages to the gap voltage :math:`V_\mathrm{gap}`,
- currents to the gap current :math:`I_\mathrm{gap} = V_\mathrm{gap} / R_n`,
- impedances to the normal-state resistance :math:`R_n` (admittances to :math:`1 / R_n`),
- frequencies to the gap frequency :math:`f_\mathrm{gap} = e V_\mathrm{gap} / h` (e.g., 677 GHz for :math:`V_\mathrm{gap} = 2.8` mV).

In these units, a frequency equals the voltage of one photon, :math:`h f / e` (normalized), so a frequency is also the width of a photon step. :class:`qmix.circuit.EmbeddingCircuit` takes :math:`V_\mathrm{gap}` and :math:`R_n` to convert to and from physical units (e.g., ``cct.fgap``, ``cct.available_power``). Noise temperatures are always in K (the gap voltage is passed separately).

Values are *not* normalized where QMix works with physical circuits and measurements: :mod:`qmix.network` (frequencies in Hz, impedances in ohms), :mod:`qmix.superconductor` and :mod:`qmix.active` (SI units), and the raw data in :mod:`qmix.exp` (mV and mA by default; the results are normalized). Functions that connect the two take the values they need, e.g., :func:`qmix.network.set_thevenin` writes normalized values into a circuit, and :func:`qmix.small_signal.receiver_noise_temperature` takes :math:`R_n` to compare the mixer with an IF chain in ohms.

Several junctions are normalized to one gap voltage and one normal-state resistance (those of the circuit); each junction has a relative area (``cct.area[j]`` = :math:`R_n / R_{n,j}`) and a relative gap voltage (``cct.gap_voltage[j]``).

Phasors and signs
-----------------

Time-dependent voltages and currents are written as phasors with the engineering convention :math:`e^{+j\omega t}`, :math:`v(t) = \mathrm{Re}\{V e^{j \omega t}\}`. So an inductive reactance is positive, :math:`Z = j \omega L`, and the conductivity of a superconductor is :math:`\sigma_1 - j \sigma_2`.

The phasors of the simulations are **peak** amplitudes: a voltage :math:`V` across a resistance :math:`R` dissipates :math:`|V|^2 / 2R`, and a Thevenin source with the voltage :math:`V_T` and the impedance :math:`Z_T` has the available power :math:`|V_T|^2 / 8 \, \mathrm{Re}(Z_T)`. Noise is described by **RMS** quantities: spectral densities of RMS noise currents and voltages, and noise powers per unit bandwidth (see below).

The **bias voltage** is the DC voltage across the junction (the junction is voltage-biased). With a DC bias network for several junctions (e.g., a series array with a bias resistor), the DC voltages of the junctions are solved for, and ``vb`` holds them.

Noise
-----

Noise is a one-sided power spectral density divided by Boltzmann's constant, i.e., a noise temperature in K: the noise power :math:`k_B T \Delta f` that a matched source at the temperature :math:`T` delivers to a matched load. Thermal sources use the Callen-Welton temperature :math:`T_\mathrm{CW} = (h f / 2 k_B) \coth(h f / 2 k_B T)`, which includes the zero-point fluctuations, at the physical frequency of the noise. The noise matrix of the junctions, :math:`\mathbf{H}`, is a spectral density of RMS currents in units of :math:`e I_\mathrm{gap}`. Noise temperatures of mixers are single sideband (SSB) unless stated otherwise. See :ref:`noise`.

Networks
--------

:class:`qmix.network.Network` uses power waves (Kurokawa, 1965), :math:`a = (V + Z_\mathrm{ref} I) / 2 \sqrt{\mathrm{Re}\, Z_\mathrm{ref}}` and :math:`b = (V - Z_\mathrm{ref}^* I) / 2 \sqrt{\mathrm{Re}\, Z_\mathrm{ref}}`, with one reference impedance per port and frequency (``net.z0``), and :math:`I` flowing into the port. For real reference impedances, these are the usual traveling waves. A port is *matched* when it is terminated by its reference impedance. Ports are numbered from 1, as in Touchstone files. The noise correlation matrix of a network (``net.c``) is in K, like SuperMix's ``C``.

Ports whose reference impedance is not a valid power-wave reference (an imaginary port impedance, e.g., a waveguide below cutoff) are connected directly, without renormalizing them.

Arrays
------

The arrays of a simulation have their axes in a fixed order: tone ``f``, harmonic ``p``, and bias voltage ``i`` last, e.g., ``vt[f, p]``, ``zt[f, p]`` and ``vj[f, p, i]``. The tone and harmonic axes are **indexed from 1**: index 0 is unused, so that ``vt[1, 1]`` is the first harmonic of the first tone (in ``vj``, ``vj[0, 0]`` is not used either; the DC bias is ``cct.vb``). Several junctions add a junction axis in front, indexed from 0: ``vt[j, f, p]``, ``zt[j, l, f, p]`` (an impedance matrix between junctions ``j`` and ``l``), ``vj[j, f, p, i]``, ``vb[j, i]``.

In the small-signal analysis, the sidebands :math:`m = -M, \ldots, M` are at the frequencies :math:`m f_\mathrm{LO} + f_\mathrm{IF}`, in natural order (sideband :math:`m` at index ``m + num_sb``): :math:`m = 0` is the IF, :math:`m = 1` the USB and :math:`m = -1` the LSB of the first LO harmonic. For :math:`m < 0` the frequency is negative, so the phasors and impedances there are the complex conjugates of the physical LSB values. :func:`qmix.small_signal.sideband_impedances` and :func:`qmix.small_signal.sideband_voltages` take the physical values and convert them, and :func:`qmix.small_signal.lsb` converts the results back. Matrices are ``y[m, n, i]`` (or ``y[j, m, n, i]`` for several junctions).

Frequencies
-----------

The tunneling current is calculated at frequencies that are combinations of the tones, :math:`a_1 f_1 + a_2 f_2 + \ldots`, and QMix matches them after rounding the normalized frequencies to 4 decimal places. Tones (or their combinations) that are closer than about :math:`10^{-4}` (normalized; ~70 MHz for Nb) are therefore treated as the same frequency. The small-signal analysis has no such limit: it gives the response at any IF frequency, including zero.
