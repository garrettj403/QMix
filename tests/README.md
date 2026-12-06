Testing QMix
============

This directory contains tests for all of the modules within the ``QMix`` package:
   - ``qmix.circuit``: building the embedding circuit (one or several junctions)
   - ``qmix.respfn``: generating the response function
   - ``qmix.qtcurrent``: calculating the quasiparticle tunneling currents
   - ``qmix.harmonic_balance``: harmonic balance (incl. several junctions and DC bias networks)
   - ``qmix.small_signal``: small-signal (Tucker) analysis of gain and noise
   - ``qmix.network``: S-parameter networks and circuit elements
   - ``qmix.superconductor``: superconducting and normal-metal films
   - ``qmix.dsm``: distributed SIS junctions and frequency multipliers
   - ``qmix.exp`` and ``qmix.mathfn``: analyzing experimental data, I-V curve models and the Kramers-Kronig transform

``qmix.qtcurrent`` is the most difficult module to test, because there is no closed-form result for more than one tone. Its tests compare against Tucker theory, against simulations with fewer tones, and against SuperMix.

**Note:** The ``qmix.exp`` package is for analyzing experimental data. It does not affect QMix simulations.

SuperMix Reference Data
-----------------------

``test_supermix_reference.py`` checks QMix against results from [SuperMix](http://www.submm.caltech.edu/supermix/) (Caltech's C++ library for SIS mixers) that are stored in ``supermix-data/``: tunneling currents, harmonic balance, small-signal admittance and noise matrices, passive circuit elements and superconducting lines. SuperMix does not need to be installed to run these tests. The data are generated with the scripts in ``profile/supermix/`` (see its README).

Automated Testing
-----------------

[![ci](https://github.com/garrettj403/QMix/actions/workflows/ci.yml/badge.svg)](https://github.com/garrettj403/QMix/actions/workflows/ci.yml)

Every time there is a new commit or pull request, ``QMix`` is automatically tested on Ubuntu, Windows and macOS using [GitHub Actions](https://github.com/garrettj403/QMix/actions/workflows/ci.yml) (see ``.github/workflows/ci.yml``).

Testing QMix on Your Machine
----------------------------

From the ``QMix/`` directory, run:
```bash
pytest --verbose --color=yes tests/
```

To test coverage, run:
```bash
pytest --verbose --color=yes --cov=qmix/ tests/
```

To generate a coverage report, run:
```bash
pytest --verbose --color=yes --cov=qmix/ --cov-report=html tests/
```
then open the report that is generated in ``htmlcov/index.html``.

Testing Individual Modules
--------------------------

As an example, from the ``QMix/tests/`` directory, you can run:
```bash
pytest test_harmonic_balance.py
```
to test the harmonic balance module.
