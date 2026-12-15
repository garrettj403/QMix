Example Workflows
=================

This directory contains these example workflows:
   1. ``single-tone-simulation.ipynb``: a simple one tone simulation of an SIS junction
   2. ``multi-tone-simulation.ipynb``: a multi-tone simulation (heterodyne mixing) of an SIS junction
   3. ``analyze-experimental-data.ipynb``: analyzing experimental data from an SIS mixer
   4. ``hfss-embedding-impedance.ipynb``: the embedding impedance from HFSS S-parameters, compared with the impedances recovered from experimental data
   5. ``lo-saturation.ipynb``: power saturation of an SIS mixer (vs LO power and vs RF power), compared with experimental data
   6. ``multi-junction-mixer.ipynb``: a twin-junction mixer: several junctions in one S-parameter network (harmonic balance, and gain and noise from the small-signal analysis)
   7. ``series-array.ipynb``: a series array of junctions with different areas, biased by one voltage source (DC bias network, bias resistor, unequal pumping)
   8. ``many-tones.ipynb``: simulations with many tones (two LOs; a saturating mixer with an interferer), and the Fourier-shift method vs the direct method
   9. ``dsm-linear-model.ipynb``: a distributed SIS junction as a linear transmission line (``qmix.dsm``): propagation constant and impedances vs. frequency, drive level and position
   10. ``dsm-frequency-doubler.ipynb``: an optimized distributed SIS frequency doubler at 99 GHz, from the non-linear model (``qmix.dsm.solve_dsj``): output power and efficiency vs. drive level, bias voltage and frequency
   11. ``sideband-separating-mixer.ipynb``: a sideband-separating (2SB) mixer with several ports (``qmix.small_signal.mixer_network``): separation of the sidebands, image rejection with imbalanced arms, noise of a warm LO through LO couplers, and the receiver with IF amplifiers (with and without isolators)

The example experimental data used by these examples is in ``example-data/``.
