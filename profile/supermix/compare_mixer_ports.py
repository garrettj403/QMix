"""Compare mixers with several ports and noisy embedding circuits with SuperMix.

Runs SuperMix mixers (``smx_mixer_ports.cc``) whose RF and IF circuits have
several external ports and elements at different temperatures, and compares
the S-parameters and noise correlation matrices of the whole mixer (all
external ports at all sidebands) with QMix's
``qmix.small_signal.mixer_network`` (``qmix_mixer_ports`` in
``tests/test_supermix_reference.py``, imported here so that the script and
the test use the same mapping). QMix uses SuperMix's LO state (the junction
voltages after SuperMix's harmonic balance).

Cases: one junction with an LO coupler (signal and LO ports through
attenuators at different temperatures, lossy tuning lines at RF and IF), and
a balanced mixer (two junctions, 180 degree hybrids at RF and IF, the LO at
the sum port).

Usage (from this directory, after ``./build.sh --tight smx_mixer_ports.cc``)::

    python compare_mixer_ports.py
    python compare_mixer_ports.py --save   # also write tests/supermix-data/supermix_mixer_ports.npz

"""

import argparse
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

import qmix.network
import qmix.small_signal

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, '..', '..', 'tests')
sys.path.insert(0, TESTS)
from test_supermix_reference import qmix_mixer_ports  # noqa: E402

import compare  # noqa: E402
import make_reference_data as mrd  # noqa: E402

PROGRAM = os.environ.get('SMX_MIXER_PORTS', os.path.join(HERE, 'bin', 'smx_mixer_ports_tight'))
OUTPUT = os.path.join(TESTS, 'supermix-data', 'supermix_mixer_ports.npz')

SUPERMIX_CONSTANTS = SimpleNamespace(e=1.60217733e-19, k=1.380658e-23, h=6.6260755e-34, mu_0=4e-7 * np.pi,
                                     c=299792458.)

F_LO, F_IF = 0.3, 0.03
VB = np.round(np.linspace(0.1, 1.9, 19), 12)
# SuperMix converts voltages to frequencies with its own VoltToFreq (241.798836 GHz/mV), 8.2e-9 off its e/h, so
# the frequencies of the sidebands differ by that much; the lines' reference frequencies are scaled by the same
# ratio for SuperMix, so that both programs see the same electrical lengths (else |dS| ~ 5e-7)
VOLT_TO_FREQ_RATIO = (SUPERMIX_CONSTANTS.e / SUPERMIX_CONSTANTS.h) / 241.798836e12
F0 = F_LO * compare.VN_MV * 1e-3 * SUPERMIX_CONSTANTS.e / SUPERMIX_CONSTANTS.h  # LO frequency in Hz
FIF = F_IF / F_LO * F0

# job, num_p, temperature (K), z0 (ohms), parameters (see smx_mixer_ports.cc)
CASES = [
    ('coupler', 1, 4.2, 10., [8., 60., F0, 0.05, 4., 0.5, 300., 13., 4., 60e-9, 30., 20., FIF, 0.1, 4.]),
    ('coupler', 2, 2., 15., [6., 80., F0, 0.02, 2., 1., 77., 20., 300., 120e-9, 20., 40., FIF, 0.2, 10.]),
    ('balanced', 1, 4.2, 10., [100e-9, 0.3, 300., 1., 20.]),
    ('balanced', 2, 3., 8., [150e-9, 0.5, 80., 0.2, 4.]),
]


def supermix(files, job, num_p, temp, z0, params, vb, tol=1e-12):
    """Run smx_mixer_ports: the port labels, the LO state vj[j, p - 1, i] and
    the mixer's S and C over its ports (SuperMix's order)."""

    params = list(params)
    if job == 'coupler':  # reference frequencies of the lines, see VOLT_TO_FREQ_RATIO
        params[2] /= VOLT_TO_FREQ_RATIO
        params[12] /= VOLT_TO_FREQ_RATIO
    lines = ['{} {} {} {} {}'.format(job, compare.VN_MV, compare.RN_OHM, *files),
             '{:.17g} {} {} {:.17g} {:.17g} {:.17g} {:.17g}'.format(F_LO, num_p, len(vb), tol, F_IF, temp, z0),
             ' '.join('{:.17g}'.format(x) for x in params)]
    lines += ['{:.17g}'.format(v0) for v0 in vb]
    out = subprocess.run([PROGRAM], input='\n'.join(lines) + '\n', capture_output=True, text=True, check=True)
    labels = {}
    rows = []
    for line in out.stdout.splitlines():
        if line.startswith('# port'):
            p, h, idx = (int(x) for x in line.split()[2:])
            labels[idx] = (p, h)
        elif line.strip():
            rows.append([float(x) for x in line.split()])
    rows = np.array(rows)
    assert (rows[:, 1] == 0).all(), "SuperMix balance failed"
    num_j = 1 if job == 'coupler' else 2
    n = len(labels)
    k = 2 + 2 * num_j * num_p
    vj = (rows[:, 2:k:2] + 1j * rows[:, 3:k:2]).reshape(len(vb), num_j, num_p).transpose(1, 2, 0)
    vals = rows[:, k::2] + 1j * rows[:, k + 1::2]
    s = vals[:, :n * n].reshape(len(vb), n, n)
    c = vals[:, n * n:].reshape(len(vb), n, n)
    return [labels[i + 1] for i in range(n)], vj, s, c


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--save', action='store_true', help="save SuperMix's results for the tests")
    args = parser.parse_args()

    qmix.network.sc = SUPERMIX_CONSTANTS
    qmix.small_signal.sc = SUPERMIX_CONSTANTS

    table = np.load(mrd.OUTPUT)['resp_table']
    resp = mrd.TableResp(mrd.V_STEP, table)
    files = mrd.export_table(table)
    vgap = compare.VN_MV * 1e-3

    data = {'names': np.array(['case{}'.format(k) for k in range(len(CASES))])}
    print("{:5s} {:9s} {:>5s} {:>5s} {:>6s} {:>10s} {:>10s}".format('case', 'job', 'num_p', 'ports', 'temp',
                                                                    'max|dS|', 'max|dC|/C'))
    for k, (job, num_p, temp, z0, params) in enumerate(CASES):
        labels, vj, s_ref, c_ref = supermix(files, job, num_p, temp, z0, params, VB)
        mixer = qmix_mixer_ports(job, params, vj, VB, F_LO, F_IF, temp, z0, vgap, compare.RN_OHM, resp=resp)
        order = [mixer.port(*label) for label in labels]
        s = mixer.s[:, order][:, :, order]
        c = mixer.c[:, order][:, :, order]
        assert labels == mixer.ports, "Port order differs from SuperMix's: {} vs {}".format(mixer.ports, labels)
        print("{:5d} {:9s} {:5d} {:5d} {:6.1f} {:10.1e} {:10.1e}".format(
            k, job, num_p, len(labels), temp, np.abs(s - s_ref).max(), np.abs(c - c_ref).max() / np.abs(c_ref).max()))
        key = 'case{}'.format(k)
        data.update({key + '_job': job, key + '_params': np.array(params, dtype=float), key + '_vj_lo': vj,
                     key + '_vb': VB, key + '_flo': F_LO, key + '_fif': F_IF, key + '_temp': temp, key + '_z0': z0,
                     key + '_vgap': vgap, key + '_rn': compare.RN_OHM, key + '_labels': np.array(labels),
                     key + '_s': s_ref, key + '_c': c_ref})

    if args.save:
        np.savez_compressed(OUTPUT, **data)
        print("Saved", OUTPUT)


if __name__ == '__main__':
    main()
