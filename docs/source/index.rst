QMix: Quantum Mixing Software
=============================

QMix is a software package for simulating the quasiparticle tunneling currents in Superconductor/Insulator/Superconductor (SIS) junctions. In radio astronomy, these junctions are used for heterodyne mixing at millimeter and submillimeter wavelengths. QMix can be used to simulate and optimize the performance of SIS mixers, and analyze their experimental results.

In order to calculate the quasiparticle tunneling currents, QMix uses *multi-tone spectral domain analysis* (see :ref:`references`). Among other applications, this makes QMix ideal for simulating power saturation, higher-order harmonics, sub-harmonic pumping and frequency multiplication.

QMix also includes:

- the **small-signal (Tucker) analysis** of SIS mixers: conversion gain, shot noise and noise temperature at any IF frequency;
- circuits with **several junctions** (twin-junction mixers, series arrays with DC bias networks), with different areas, gap voltages and I-V curves;
- **embedding circuits** from S-parameters (e.g., HFSS) and circuit elements, including **superconducting transmission lines** (Mattis-Bardeen films, microstrip, coplanar waveguide, stripline);
- **noise in any circuit**, with every element at its own temperature, amplifiers and transistor (HEMT) models, and the receiver noise of a mixer with its IF chain;
- the **analysis of experimental data**: recovering the embedding circuit from measured I-V curves, and comparing the measured gain and noise with simulations.

See :ref:`capabilities-and-limitations` for a summary, and the Theory section for how QMix works. Many of the results are checked against SuperMix, an independent C++ library for SIS mixers.

**Repository:** https://github.com/garrettj403/QMix/

Contents
========

.. toctree::
   :maxdepth: 3
   :numbered:
   
   setup
   capabilities
   conventions
   qmix
   theory
   single-tone-simulation
   multi-tone-simulation
   analyze-experimental-data
   hfss-embedding-impedance
   lo-saturation
   multi-junction-mixer
   series-array
   many-tones
   dsm-linear-model
   dsm-frequency-doubler
   sideband-separating-mixer
   references

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
