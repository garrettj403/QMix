"""Test the module that analyzes experimental data (qmix.exp.exp_data).

Note: This module does not affect the QMix simulations. This module is used
to analyze experimental data. This module is much easier to test by running it
on experimental data and plotting the results.

"""

import numpy as np
import pytest

import qmix.exp.exp_data as qe
import qmix.exp.iv_data as iv


# Parameters for importing data
csv_param = dict(skip_header=1, delimiter=',', usecols = (0,1))
extra_param = dict(vshot = (5.15e-3, 5.65e-3), 
                   v_fmt = 'mV', 
                   i_fmt = 'mA', 
                   area = 1.5,
                   filter_data = True,
                   filter_nwind = 21, 
                   vrn = (3.5e-3, 4.5e-3))
params = {**csv_param, **extra_param}


def test_offset_correction(directory='tests/exp-data/'):
    """Make sure that the offset algorithm corrects for the I/V offsets."""

    param = params.copy()
    # param['debug'] = True

    dciv_data = np.genfromtxt(directory + 'dciv-data.csv', **csv_param)
    dciv = qe.DCData(dciv_data, analyze=False, **param)

    # Check offset values
    voffset = dciv.offset[0] * 1e3
    ioffset = dciv.offset[1] * 1e6
    assert voffset == pytest.approx(0.10, abs=0.02)
    assert ioffset == pytest.approx(9.72, abs=0.10)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_importing_exp_data(directory='tests/exp-data/'):
    """Try importing experimental data and then compare the results to 
    values that I have calculated by hand.

    """

    ### IMPORT DC DATA ----------------------------------------------------###

    dciv_data = np.genfromtxt(directory + 'dciv-data.csv', **csv_param)
    dcif_data = np.genfromtxt(directory + 'dcif-data.csv', **csv_param)

    # Import DC data ---------------------------------------------------------

    dciv1 = qe.DCData(dciv_data, dcif_data, analyze=False, **params)

    # Import without defining vshot range ------------------------------------

    tmp_param = params.copy()
    tmp_param['vshot'] = None
    dciv2 = qe.DCData(dciv_data, dcif_data, analyze=False, **tmp_param)

    # Check IF noise value when vshot range isn't defined
    assert abs(dciv1.if_noise - dciv2.if_noise) < 2

    # Import without DC IF file ----------------------------------------------

    dciv3 = qe.DCData(dciv_data, analyze=False, **params)

    # Try including series resistance ----------------------------------------

    dciv4 = qe.DCData(dciv_data, dcif_data, analyze=False, rseries=0.5, **params)

    # Try using lists (shouldn't work) ---------------------------------------

    # TODO: thse should match
    with pytest.raises(ValueError):
        dciv5 = qe.DCData([1, 2, 3], analyze=False, **params)

    with pytest.raises(AssertionError):
        dciv6 = qe.DCData(dciv_data, [1, 2, 3], analyze=False, **params)

    # Check some of the attributes -------------------------------------------

    # Note: I calculated these by hand
    assert np.abs(dciv1.vgap - 2.72e-3) < 0.1e-3
    assert np.abs(dciv1.rn - 13.4) < 0.2
    assert np.abs(dciv1.offset[0] - 0.1e-3) < 0.01e-3
    assert np.abs(dciv1.offset[1] - 9.68e-6) < 0.1e-6

    ### IMPORT PUMPED DATA ------------------------------------------------###

    pumped_iv = np.genfromtxt(directory + 'f230_0_iv.csv', **csv_param)
    pumped_hot = np.genfromtxt(directory +'f230_0_hot.csv', **csv_param)
    pumped_cold = np.genfromtxt(directory +'f230_0_cold.csv', **csv_param)

    # Import pumped data -----------------------------------------------------

    pump1 = qe.PumpedData(pumped_iv, dciv1, pumped_hot, pumped_cold, freq=230, analyze_iv=False, **params)

    # Import without DC IF file information ----------------------------------

    # Without DC IF file
    tmp = params.copy()
    tmp['vshot'] = (5.05e-3, 5.5e-3)
    pump2 = qe.PumpedData(pumped_iv, dciv3, pumped_hot, pumped_cold, freq=230, analyze_iv=False, **tmp)
    assert abs(pump1.if_noise - pump2.if_noise) < 3

    # Try bad values ---------------------------------------------------------

    # Try importing without specifying the frequency
    with pytest.raises(ValueError):
        pump = qe.PumpedData(pumped_iv, dciv1, pumped_hot, pumped_cold, **params)

    # Try bad value for best_pt
    with pytest.raises(ValueError):
        pump = qe.PumpedData(pumped_iv, dciv1, pumped_hot, pumped_cold, freq=230, best_pt="Best value", **params)

    # Try importing a list
    data = [1, 2, 3]
    with pytest.raises(ValueError):
        pump = qe.PumpedData(data, dciv1, **params)

    # Check some of the attributes -------------------------------------------

    # Note: I calculated these by hand
    assert 35. < pump1.tn_best < 40., "Wrong noise temperature."
    assert -1.2 < pump1.g_db < -1.0, "Wrong conversion gain."


def test_dciv_importing_bad_units():

    tmp = params.copy()
    tmp['i_fmt'] = 'A'

    dciv_data = np.genfromtxt('tests/exp-data/dciv-data.csv', **csv_param)
    _, _, dc = iv.dciv_curve(dciv_data, **tmp)
    assert dc.rn < 1


def _coarse_iv_data():
    """Coarse I-V data in V and A, one sweep from -8 to +8 mV (800 points),
    like data from another lab (GitHub issue). Rn = 14 ohms, Vgap = 2.8 mV."""

    from qmix.mathfn.ivcurve_models import polynomial
    v = np.linspace(-8e-3, 8e-3, 800)
    i = polynomial(v / 2.8e-3, 30) * 2.8e-3 / 14.
    return np.c_[v, i]


def test_dciv_wrong_voltage_units():
    """Data in V read as mV (the default): clear error about the units, not an
    empty polyfit."""

    with pytest.raises(ValueError, match="units"):
        iv.dciv_curve(_coarse_iv_data(), i_fmt='A')


@pytest.mark.parametrize("filter_data", [True, False])
@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_dciv_coarse_data(filter_data, order):
    """Coarse data, swept up or down, with or without filtering. Without the
    filter (which resamples the data), the gap voltage used to be fitted to a
    single point."""

    data = _coarse_iv_data()
    if order == "descending":
        data = data[::-1]
    _, _, dc = iv.dciv_curve(data, v_fmt='V', i_fmt='A', filter_data=filter_data, verbose=False)
    assert abs(dc.vgap - 2.8e-3) < 0.01e-3
    assert abs(dc.rn - 14.) < 0.05


def test_vgap_manual_and_old_threshold():
    """vgap sets the gap voltage manually; vgap_threshold (removed) warns
    instead of being silently ignored."""

    data = _coarse_iv_data()
    _, _, dc = iv.dciv_curve(data, v_fmt='V', i_fmt='A', vgap=2.9e-3)
    assert dc.vgap == 2.9e-3
    with pytest.warns(UserWarning, match="vgap_threshold"):
        _, _, dc = iv.dciv_curve(data, v_fmt='V', i_fmt='A', vgap_threshold=105e-6)
    assert abs(dc.vgap - 2.8e-3) < 0.01e-3


def test_try_loading_list():
    """Try loading a list (not an accepted input type)."""

    with pytest.raises(AssertionError):
        _, _, _ = iv.dciv_curve([1, 2, 3])


def test_vgap():
    """Test method for finding Vgap."""

    param = params.copy()
    # param['debug'] = True

    # Method 1: Vgap is where the current passes
    dciv_data = np.genfromtxt('tests/exp-data/dciv-data.csv', **csv_param)
    _, _, dc1 = iv.dciv_curve(dciv_data, **param)

    # Both methods should be within 0.05 mV
    assert abs(dc1.vgap - 2.715e-3) < 0.05e-3


def test_offset_methods():
    """Test methods for finding the voltage+current offsets."""

    param = params.copy()
    # param['debug'] = True

    dciv_data = np.genfromtxt('tests/exp-data/dciv-data.csv', **csv_param)

    # Automatic for voltage and current offset
    param['voffset_range'] = 1e-3
    _, _, dc0 = iv.dciv_curve(dciv_data, **param)
    param['voffset_range'] = (-0.8e-3, 1e-3)
    _, _, dc1 = iv.dciv_curve(dciv_data, **param)

    # Set voltage offset
    param['voffset'] = dc1.offset[0]
    _, _, dc2 = iv.dciv_curve(dciv_data, **param)

    # Set both
    param['ioffset'] = dc1.offset[1]
    _, _, dc3 = iv.dciv_curve(dciv_data, **param)

    # Check values
    assert abs(dc0.offset[0] - dc1.offset[0]) < 0.01e-3
    assert abs(dc0.offset[0] - dc2.offset[0]) < 0.01e-3
    assert abs(dc0.offset[0] - dc3.offset[0]) < 0.01e-3
    assert abs(dc1.offset[1] - dc2.offset[1]) < 1e-6
    assert abs(dc1.offset[1] - dc3.offset[1]) < 1e-6

    # Load pumped I-V curve with both voffset and ioffset defined
    pump_data = np.genfromtxt('tests/exp-data/f230_0_iv.csv', **csv_param)
    pump = iv.iv_curve(pump_data, dc3, **param)


def test_try_importing_reflected_iv_data():

    param = params.copy()
    # param['debug'] = True

    dciv_data = np.genfromtxt('tests/exp-data/dciv-data.csv', **csv_param)
    dciv_data.flags.writeable = False

    v1, i1, dc1 = iv.dciv_curve(dciv_data, **param)
    v2, i2, dc2 = iv.dciv_curve(dciv_data[::-1,:], **param)

    assert abs(dc1.vgap - dc2.vgap) < 0.05e-3


# Main -----------------------------------------------------------------------

if __name__ == "__main__":

    test_offset_correction()
    test_importing_exp_data()
    test_dciv_importing_bad_units()
    test_try_loading_list()
    test_vgap()
    test_offset_methods()
    test_try_importing_reflected_iv_data()


def test_mixer_noise(directory='tests/exp-data/'):
    """Compare the measured gain and noise temperature with a small-signal
    simulation of the mixer (PumpedData.mixer_noise). With the recovered
    embedding circuit and two fitted constants for the RF/optics stage, the
    simulated mixer should reproduce the bias dependence of the measured gain
    and noise temperature over the photon step."""

    dciv_data = np.genfromtxt(directory + 'dciv-data.csv', **csv_param)
    dcif_data = np.genfromtxt(directory + 'dcif-data.csv', **csv_param)
    pumped_iv = np.genfromtxt(directory + 'f230_0_iv.csv', **csv_param)
    pumped_hot = np.genfromtxt(directory + 'f230_0_hot.csv', **csv_param)
    pumped_cold = np.genfromtxt(directory + 'f230_0_cold.csv', **csv_param)

    dciv = qe.DCData(dciv_data, dcif_data, **params)
    pump = qe.PumpedData(pumped_iv, dciv, pumped_hot, pumped_cold, freq=230, **params)
    results = pump.mixer_noise(f_if=6.)

    # Physically reasonable RF stage
    assert 0.2 < results.g_rf < 1.
    assert 0. < results.t_rf < pump.tn_best
    # The DSB mixer noise is a small part of the receiver noise
    mask = results.fit_mask
    assert (results.t_mix[mask] < 0.3 * results.tn_meas[mask]).all()
    # The model follows the measurements over the fit range
    np.testing.assert_allclose(results.gain_model[mask], results.gain_meas[mask], rtol=0.15)
    np.testing.assert_allclose(results.tn_model[mask], results.tn_meas[mask], rtol=0.15)

    # IF mismatch factor: the simulated gain is referred to rn (as the
    # measured gain is); without it, g_rf is larger by 1 / (1 - |G|^2), and
    # the IF noise term doesn't change
    refl = (50. - pump.rn) / (50. + pump.rn)
    np.testing.assert_allclose(results.if_factor, 1 - refl ** 2, rtol=1e-14)
    np.testing.assert_allclose(results.g_cal, results.g_mix / results.if_factor, rtol=1e-14)
    np.testing.assert_allclose(results.gain_model, results.g_rf * results.g_cal, rtol=1e-14)
    raw = pump.mixer_noise(f_if=6., if_mismatch=False)
    assert raw.if_factor == 1.
    np.testing.assert_allclose(raw.g_cal, raw.g_mix, rtol=0)
    np.testing.assert_allclose(raw.g_mix, results.g_mix, rtol=1e-14)
    np.testing.assert_allclose(raw.g_rf * results.if_factor, results.g_rf, rtol=1e-12)
    np.testing.assert_allclose(raw.gain_model, results.gain_model, rtol=1e-12)
    np.testing.assert_allclose(raw.t_if / (raw.g_rf * raw.g_mix), results.t_if / (results.g_rf * results.g_cal),
                               rtol=1e-12)
    assert results.t_rf < raw.t_rf  # the mixer noise term is larger with the factor
    # No mismatch for z_if = rn
    matched = pump.mixer_noise(f_if=6., z_if=pump.rn)
    np.testing.assert_allclose(matched.if_factor, 1., rtol=1e-15)

    # With the smeared response function: a different simulation, which also
    # follows the measurements
    smeared = pump.mixer_noise(f_if=6., smeared=True)
    assert not np.allclose(smeared.g_mix, results.g_mix)
    mask = smeared.fit_mask
    np.testing.assert_allclose(smeared.gain_model[mask], smeared.gain_meas[mask], rtol=0.15)
    np.testing.assert_allclose(smeared.tn_model[mask], smeared.tn_meas[mask], rtol=0.15)

    # Sideband impedances from a model of the RF circuit: a constant one equal
    # to the recovered impedance changes nothing
    z_const = pump.mixer_noise(f_if=6., z_emb=lambda f: pump.zt * pump.rn + 0 * f)
    np.testing.assert_allclose(z_const.g_mix, results.g_mix, rtol=1e-12)
    np.testing.assert_allclose(z_const.t_mix, results.t_mix, rtol=1e-12)
    assert results.z_usb == results.z_lsb == pump.zt

    # Frequency-dependent impedance; with anchor_lo, only the variation matters
    def z_emb(f):
        return 5. + 0.5e-9 * (f - 230e9) - 3j

    z_var = pump.mixer_noise(f_if=6., z_emb=z_emb)
    np.testing.assert_allclose([z_var.z_usb, z_var.z_lsb], np.array([8 - 3j, 2 - 3j]) / pump.rn, rtol=1e-12)
    assert not np.allclose(z_var.g_mix, results.g_mix)
    z_anch = pump.mixer_noise(f_if=6., z_emb=z_emb, anchor_lo=True)
    np.testing.assert_allclose([z_anch.z_usb, z_anch.z_lsb], pump.zt + np.array([3., -3.]) / pump.rn, rtol=1e-12)
    with pytest.raises(AssertionError):  # negative resistance at the LSB
        pump.mixer_noise(f_if=6., z_emb=lambda f: 1e-9 * (f - 230e9) + 0j)

    # Missing data
    pump_no_if = qe.PumpedData(pumped_iv, dciv, freq=230, **params)
    with pytest.raises(AssertionError):
        pump_no_if.mixer_noise(f_if=6.)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_fit_range_and_best_pt(directory='tests/exp-data/'):
    """The deprecated cut_low/cut_high keywords set the fit range of the
    impedance recovery (they used to be ignored), fit_range=None uses the
    default, and best_pt='min tn' picks the lowest noise temperature."""

    dciv_data = np.genfromtxt(directory + 'dciv-data.csv', **csv_param)
    dcif_data = np.genfromtxt(directory + 'dcif-data.csv', **csv_param)
    pumped_iv = np.genfromtxt(directory + 'f230_0_iv.csv', **csv_param)
    pumped_hot = np.genfromtxt(directory + 'f230_0_hot.csv', **csv_param)
    pumped_cold = np.genfromtxt(directory + 'f230_0_cold.csv', **csv_param)
    dciv = qe.DCData(dciv_data, dcif_data, **params)

    def pumped(**kw):
        return qe.PumpedData(pumped_iv, dciv, pumped_hot, pumped_cold, freq=230, **{**params, **kw})

    default = pumped()
    narrow = pumped(fit_range=(0.4, 0.7))
    assert narrow.zt != default.zt
    np.testing.assert_array_equal(pumped(fit_range=None).zt, default.zt)

    with pytest.warns(DeprecationWarning):
        cut = pumped(cut_low=0.4, cut_high=0.3)
    np.testing.assert_array_equal(cut.zt, narrow.zt)
    with pytest.warns(DeprecationWarning):
        cut = pumped(cut_low=0.4)  # the other end from the default fit_range
    np.testing.assert_array_equal(cut.zt, pumped(fit_range=(0.4, qe.PARAMS['fit_range'][1])).zt)
    # fit_range takes precedence
    np.testing.assert_array_equal(pumped(fit_range=(0.4, 0.7), cut_low=0.1).zt, narrow.zt)

    # Best bias point
    assert default.gain_best == pytest.approx(np.max(default.gain))
    min_tn = pumped(best_pt='Min Tn', analyze_iv=False)
    assert min_tn.tn_best == pytest.approx(np.nanmin(min_tn.tn))
    assert min_tn.tn_best <= default.tn_best
