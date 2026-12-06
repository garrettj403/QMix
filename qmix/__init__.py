"""Quantum Mixing Software

QMix is used to simulate Superconductor/Insulator/Superconductor (SIS) mixers.
It uses multi-tone spectral domain analysis, which makes QMix ideal for
simulating higher-order harmonics, power saturation and wide IF bandwidth
devices. It also includes small-signal (Tucker) analysis of gain and noise,
circuits with several junctions, S-parameter embedding networks with
superconducting transmission lines, noise in general circuits (incl.
transistor amplifiers), distributed SIS frequency multipliers, and tools for
analyzing experimental data.

"""

import qmix._omp  # first: before Numba loads OpenMP
import qmix.exp
import qmix.mathfn
import qmix.misc

import qmix.circuit
import qmix.respfn
import qmix.qtcurrent
import qmix.harmonic_balance
import qmix.small_signal
import qmix.network
import qmix.superconductor
import qmix.active
import qmix.dsm

import qmix.exp.exp_data
import qmix.mathfn.kktrans

from qmix.misc.terminal import print_intro

# Suppress future warnings from SciPy
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

__author__ = "John Garrett"
# __version__ = "1.1.0"
