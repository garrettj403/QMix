"""Smoke tests for the plotting functions (qmix.exp.exp_data, qmix.respfn).

These only check that every plotting function runs and writes its figures
(e.g., after a change to Matplotlib or to the attributes that they plot), not
what the figures look like.

"""

import os
import shutil

import matplotlib
matplotlib.use('Agg')  # noqa: E402 (no display needed)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import qmix  # noqa: E402
import qmix.exp.exp_data as qe  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp-data')
CSV_PARAM = dict(skip_header=1, delimiter=',', usecols=(0, 1))
PARAMS = dict(vshot=(5.15e-3, 5.65e-3), v_fmt='mV', i_fmt='mA', area=1.5, filter_data=True, filter_nwind=21,
              vrn=(3.5e-3, 4.5e-3), verbose=False, **CSV_PARAM)


def _load(name):
    return np.genfromtxt(os.path.join(DATA, name), **CSV_PARAM)


@pytest.fixture(scope='module')
def data():
    dciv = qe.DCData(_load('dciv-data.csv'), _load('dcif-data.csv'), **PARAMS)
    pump = qe.PumpedData(_load('f230_0_iv.csv'), dciv, _load('f230_0_hot.csv'), _load('f230_0_cold.csv'), freq=230,
                         **PARAMS)
    return dciv, pump


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def _pngs(folder):
    return [f for _, _, files in os.walk(folder) for f in files if f.endswith('.png')]


def test_plot_dc_data(data, tmp_path):
    dciv, _ = data
    for method in (dciv.plot_dciv, dciv.plot_offset, dciv.plot_if_noise):
        method(fig_name=str(tmp_path / (method.__name__ + '.png')))
    dciv.plot_all(str(tmp_path / 'all'))
    assert len(_pngs(tmp_path)) == 5


def test_plot_pumped_data(data, tmp_path):
    _, pump = data
    methods = (pump.plot_iv, pump.plot_if, pump.plot_ivif, pump.plot_noise_temp, pump.plot_yfac_noise_temp,
               pump.plot_gain_noise_temp, pump.plot_gain, pump.plot_error_surface, pump.plot_simulated)
    for method in methods:
        method(fig_name=str(tmp_path / (method.__name__ + '.png')))
    pump.plot_all(str(tmp_path / 'all'))
    assert len(_pngs(tmp_path)) >= len(methods)


def test_plot_mixer_noise(data, tmp_path):
    _, pump = data
    results = pump.mixer_noise(f_if=6., num_b=15)
    pump.plot_mixer_noise(results, fig_name=str(tmp_path / 'mixer-noise.png'))
    assert os.path.exists(tmp_path / 'mixer-noise.png')


def test_plot_overall_results(data, tmp_path):
    dciv, pump = data
    qe.plot_overall_results(dciv, [pump], str(tmp_path))
    assert len(_pngs(tmp_path)) > 0


def test_plot_if_spectrum(tmp_path):
    folder = tmp_path / 'data'
    folder.mkdir()
    shutil.copy(os.path.join(DATA, 'f230_spectrum.dat'), folder / 'f230_comb.dat')
    qe.plot_if_spectrum(str(folder), str(tmp_path / 'figs'))
    assert sorted(_pngs(tmp_path / 'figs')) == ['f230_comb.png', 'f230_comb2.png', 'if_spectra.png', 'if_spectra2.png',
                                                'if_spectra_smooth.png', 'if_spectra_smooth2.png']


def test_plot_response_function(tmp_path):
    resp = qmix.respfn.RespFnPolynomial(50, verbose=False)
    for method in (resp.plot_interpolation, resp.plot, resp.show_current):
        method(fig_name=str(tmp_path / (method.__name__ + '.png')))
    assert len(_pngs(tmp_path)) == 3
