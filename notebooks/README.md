Example Workflows
=================

This directory contains 6 example workflows:
   1. ``single-tone-simulation.ipynb``: a simple one tone simulation of an SIS junction
   2. ``multi-tone-simulation.ipynb``: a multi-tone simulation (heterodyne mixing) of an SIS junction
   3. ``analyze-experimental-data.ipynb``: analyzing experimental data from an SIS mixer
   4. ``hfss-embedding-impedance.ipynb``: the embedding impedance from HFSS S-parameters, compared with the impedances recovered from experimental data
   5. ``lo-saturation.ipynb``: power saturation of an SIS mixer (vs LO power and vs RF power), compared with experimental data
   6. ``multi-junction-mixer.ipynb``: a twin-junction mixer: several junctions in one S-parameter network (harmonic balance, and gain and noise from the small-signal analysis)
   7. ``series-array.ipynb``: a series array of junctions with different areas, biased by one voltage source (DC bias network, bias resistor, unequal pumping)
   8. ``many-tones.ipynb``: simulations with many tones (two LOs; a saturating mixer with an interferer), and the Fourier-shift method vs the direct method

The example experimental data used by these examples is in ``example-data/``.
