"""Compare noise in QMix's networks (qmix.network, qmix.active) with SuperMix.

Runs SuperMix circuits with noisy elements (``smx_noise.cc``): passive
elements at different temperatures, connected and terminated, and SuperMix's
HEMT models, and compares their S-parameters and noise correlation matrices
with QMix's versions (``qmix_noise_network`` in
``tests/test_supermix_reference.py``, imported here so that the script and
the test use the same mapping).

It also compares the mixer's IF output port, with the RF sidebands terminated
by the noisy LO embedding impedances (SuperMix's ``mixer::get_term_data()``,
``smx_driver.cc`` in ``mixerport`` mode; QMix: ``qmix_mixer_port``, from
``qmix.small_signal.if_output``): the source that
``receiver_noise_temperature`` connects to an IF chain.

Usage (from this directory, after ``./build.sh smx_noise.cc`` and
``./build.sh --tight smx_driver.cc``)::

    python compare_noise_networks.py
    python compare_noise_networks.py --save   # also write tests/supermix-data/supermix_noise.npz

QMix is run with SuperMix's physical constants (CODATA 1986), which set the
Callen-Welton temperatures.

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
from test_supermix_reference import qmix_mixer_port, qmix_noise_network  # noqa: E402

import compare  # noqa: E402
import make_reference_data as mrd  # noqa: E402

PROGRAM = os.environ.get('SMX_NOISE', os.path.join(HERE, 'bin', 'smx_noise'))
DRIVER = os.environ.get('SMX_DRIVER', os.path.join(HERE, 'bin', 'smx_driver_tight'))
OUTPUT = os.path.join(TESTS, 'supermix-data', 'supermix_noise.npz')

SUPERMIX_CONSTANTS = SimpleNamespace(e=1.60217733e-19, k=1.380658e-23, h=6.6260755e-34, mu_0=4e-7 * np.pi,
                                     c=299792458.)

F_IF = np.linspace(1e9, 20e9, 20)
F_WIDE = np.geomspace(1e9, 1e12, 13)

# job, z0, parameters (SI units), frequencies
CASES = [
    ('chain', 50., [300., 3., 20., 40., 0.5, 5e9, 0.1, 4., 100.], F_WIDE),
    ('chain', 75., [0., 10., 1000., 60., 2., 5e9, 0.3, 77., 30.], F_WIDE),
    ('tee', 50., [4., 1., 300., 6., 20., 20., -35.], F_IF),
    ('tee', 30., [77., 2., 4., 0.5, 300., 100., 50.], F_WIDE),
] + [('hemt_' + name, 50., [temp, 1.], F_IF) for name in ('fhx13x', 'fhr02x', 'kukje', 'jpltrw160', 'jpltrw300')
     for temp in (4., 297.)] + [
    ('hemt_jpltrw160', 50., [12., 0.], F_IF),
    ('hemt_fhx13x', 75., [20., 1.], F_IF),
]


# Mixer IF port: num_p, LO Thevenin voltage, zt_lo (normalized), temperature (K), z0 (ohms)
F_LO, F_IF = 0.3, 0.03
MIXER_CASES = [(1, 0.5, [0.3 - 0.3j], 4.2, 5.), (2, 0.6, [0.3 - 0.3j, 0.1 - 0.1j], 2., 3.),
               (1, 0.4, [0.5 + 0.1j], 1.5, 10.)]
VB = np.round(np.linspace(0.05, 1.95, 39), 12)


def supermix_mixer_port(files, vb, vt_lo, zt_lo, temp, z0_ohm, tol=1e-12):
    """Run the driver in mixerport mode: the LO junction voltage vj[p, i]
    and S11, C11 of the terminated mixer's IF port."""

    num_p = len(vt_lo) - 1
    lines = ['mixerport {} {} {} {}'.format(compare.VN_MV, compare.RN_OHM, *files),
             '{:.17g} {} {}'.format(F_LO, num_p, len(vb)),
             '{:.17g} {:.17g} {:.17g} {:.17g}'.format(tol, F_IF, temp, z0_ohm)]
    for p in range(1, num_p + 1):
        lines.append(compare._fmt(vt_lo[p]) + ' ' + compare._fmt(zt_lo[p]))
    lines += ['{:.17g}'.format(v0) for v0 in vb]
    out = subprocess.run([DRIVER], input='\n'.join(lines) + '\n', capture_output=True, text=True, check=True)
    rows = np.array([[float(x) for x in line.split()] for line in out.stdout.splitlines()
                     if line.strip() and not line.startswith('#')])
    assert (rows[:, 2] == 0).all(), "SuperMix balance failed"
    n_state = 3 + 4 * (num_p + 1)
    state = rows[:, 3:n_state].reshape(len(vb), num_p + 1, 4)
    vj_lo = (state[:, :, 0] + 1j * state[:, :, 1]).T
    return vj_lo, rows[:, n_state] + 1j * rows[:, n_state + 1], rows[:, n_state + 2]


def supermix(job, z0, params, freq):
    """Run smx_noise: S[k, i, j], C[k, i, j]."""

    name = job
    extra = ''
    if job.startswith('hemt_'):
        name, extra = 'hemt', job[5:]
    lines = ['{} {:.17g} {}'.format(name, z0, len(freq))] + ['{:.17g}'.format(f) for f in freq]
    lines.append((extra + ' ' + ' '.join('{:.17g}'.format(p) for p in params)).strip())
    out = subprocess.run([PROGRAM], input='\n'.join(lines) + '\n', capture_output=True, text=True, check=True)
    rows = np.array([[float(x) for x in line.split()] for line in out.stdout.splitlines()])
    vals = rows[:, 1::2] + 1j * rows[:, 2::2]
    n = int(round(np.sqrt(vals.shape[1] / 2)))
    return vals[:, :n * n].reshape(len(freq), n, n), vals[:, n * n:].reshape(len(freq), n, n)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--save', action='store_true', help="save SuperMix's results for the tests")
    args = parser.parse_args()

    qmix.network.sc = SUPERMIX_CONSTANTS
    qmix.small_signal.sc = SUPERMIX_CONSTANTS

    data = {'names': np.array(['case{}'.format(k) for k in range(len(CASES))])}
    print("{:5s} {:16s} {:>6s} {:>10s} {:>10s}".format('case', 'job', 'z0', 'max|dS|', 'max|dC|/C'))
    for k, (job, z0, params, freq) in enumerate(CASES):
        s_ref, c_ref = supermix(job, z0, params, freq)
        net = qmix_noise_network(job, z0, params, freq)
        err_s = np.abs(net.s - s_ref).max()
        err_c = np.abs(net.c - c_ref).max() / np.abs(c_ref).max()
        print("{:5d} {:16s} {:6.0f} {:10.1e} {:10.1e}".format(k, job, z0, err_s, err_c))
        key = 'case{}'.format(k)
        data.update({key + '_job': job, key + '_z0': z0, key + '_params': np.array(params, dtype=float),
                     key + '_freq': freq, key + '_s': s_ref, key + '_c': c_ref})

    # Mixer IF port
    table = np.load(mrd.OUTPUT)['resp_table']
    resp = mrd.TableResp(mrd.V_STEP, table)
    files = mrd.export_table(table)
    vgap = compare.VN_MV * 1e-3
    data['mixer_names'] = np.array(['mixer{}'.format(k) for k in range(len(MIXER_CASES))])
    print("\n{:5s} {:>5s} {:>6s} {:>10s} {:>10s}".format('mixer', 'num_p', 'temp', 'max|dS11|', 'max|dC|/C'))
    for k, (num_p, vt, zt_lo, temp, z0_ohm) in enumerate(MIXER_CASES):
        vt_lo = np.r_[0, vt, np.zeros(num_p - 1)].astype(complex)
        vj_lo, s11, c11 = supermix_mixer_port(files, VB, vt_lo, np.r_[0, zt_lo], temp, z0_ohm)
        z0 = z0_ohm / compare.RN_OHM
        s11_q, c11_q = qmix_mixer_port(vj_lo, VB, F_LO, F_IF, zt_lo, temp, z0, vgap, resp=resp)
        print("{:5d} {:5d} {:6.1f} {:10.1e} {:10.1e}".format(k, num_p, temp, np.abs(s11_q - s11).max(),
                                                           np.abs(c11_q / c11 - 1).max()))
        key = 'mixer{}'.format(k)
        data.update({key + '_vj_lo': vj_lo, key + '_vb': VB, key + '_flo': F_LO, key + '_fif': F_IF,
                     key + '_zt_lo': np.array(zt_lo), key + '_temp': temp, key + '_z0': z0, key + '_vgap': vgap,
                     key + '_s11': s11, key + '_c11': c11})

    if args.save:
        np.savez_compressed(OUTPUT, **data)
        print("Saved", OUTPUT)


if __name__ == '__main__':
    main()
