.. _experimental-data:

Analysis of Experimental Data
=============================

:mod:`qmix.exp` analyzes measurements of SIS junctions and mixers: the unpumped (DC) I-V curve and IF power, and pumped I-V curves and hot/cold IF power. It extracts the junction parameters, builds the response function from the measured I-V curve, recovers the embedding circuit of the LO from the pumped I-V curve, and calculates the gain and noise temperature. These connect the measurements to simulations. :doc:`analyze-experimental-data` shows the workflow; this page describes the methods.

The main classes are :class:`qmix.exp.exp_data.DCData` (unpumped data) and :class:`qmix.exp.exp_data.PumpedData` (pumped data at one LO frequency). They take raw data (in mV and mA by default) and return normalized values.

Cleaning the I-V data
---------------------

Measured I-V curves are processed in a few steps (:mod:`qmix.exp.iv_data`):

1. **One sweep, sorted.** Invalid points are removed; if the data has several sweeps, one is taken; and the data are sorted by voltage, without duplicates.
2. **Filtering** (on by default, ``filter_data``). The I-V curve is rotated (by ~45 degrees), smoothed with a Savitzky-Golay filter and rotated back (Grimes et al., 2004), which smooths the steep gap without broadening it, and resampled to a uniform grid (``npts``).
3. **Offsets.** The voltage and current amplifiers usually have offsets. Since the true I-V curve is odd, :math:`I(-V) = -I(V)`, QMix finds the voltage and current offsets for which the curve, reflected through the origin, overlaps with itself (for bipolar sweeps; otherwise, the offsets can be given).
4. **Series resistance** (optional). A known series resistance in the bias line is removed from the measured voltage.

Junction parameters
-------------------

From the cleaned DC I-V curve (:mod:`qmix.exp.iv_data`):

- **Normal-state resistance** :math:`R_n`: a line fitted to the I-V curve well above the gap (``vrn``). Its intercept with the voltage axis, :math:`V_\mathrm{int}`, measures the excess current, and it is also where the IF noise is read from the shot-noise line (below).
- **Gap voltage** :math:`V_\mathrm{gap}`: a tangent is fitted at the steepest point of the I-V curve (the gap); it crosses the normal-resistance line at the "corner" of the curve, and the gap voltage is where the tangent reaches half of the corner current.
- **Subgap resistance** :math:`R_\mathrm{sg}`: the inverse slope of the I-V curve at ``vrsg`` (2 mV by default); and the quality factor :math:`R_\mathrm{sg} / R_n`, the leakage current, and the critical current density (from the junction area).

The voltages and currents are then normalized to :math:`V_\mathrm{gap}` and :math:`I_\mathrm{gap} = V_\mathrm{gap} / R_n`, and the normalized curve gives the response function (:class:`qmix.respfn.RespFnFromIVData`; see :ref:`response-function`), plus a smeared version (``resp_smear``).

Recovering the embedding circuit
--------------------------------

A pumped I-V curve contains information about the LO voltage across the junction, and so about the embedding circuit. QMix recovers the Thevenin equivalent of the embedding circuit at the LO frequency (the voltage :math:`V_T` and the impedance :math:`Z_T`) with the RF voltage-match method (Skalare, 1989; Withington et al., 1995). It assumes a single tone (no harmonics, i.e., the junction capacitance shorts them out).

1. **Drive level.** At each bias voltage on the first photon step below the gap (``fit_range``), Tucker's theory gives the pumped DC current for a drive level :math:`\alpha = V_\omega / \omega`,

   .. math::

      I_\mathrm{pumped}(V_0) = \sum_n J_n^2(\alpha) \, I_{dc}(V_0 + n \omega),

   and :math:`\alpha` is found from the measured current by bisection. This gives the LO voltage across the junction, :math:`V_\omega = \alpha \omega`.

2. **Junction admittance.** For that :math:`\alpha`, the AC tunneling current at the LO frequency is

   .. math::

      I_\omega = \sum_n J_n(\alpha) \left\{ [J_{n-1}(\alpha) + J_{n+1}(\alpha)] \, I_{dc}(V_0 + n \omega) + j \, [J_{n-1}(\alpha) - J_{n+1}(\alpha)] \, I_{kk}(V_0 + n \omega) \right\},

   which gives the large-signal impedance of the junction, :math:`Z_\omega = V_\omega / I_\omega`, at each bias voltage.

3. **Voltage match.** The embedding circuit must give each of these junction voltages: :math:`V_\omega = V_T Z_\omega / (Z_T + Z_\omega)` at every bias voltage :math:`i`. For a trial :math:`Z_T`, the best :math:`V_T` and the remaining error are (Withington et al., 1995, Eqns. 26-27)

   .. math::

      V_T = \frac{\sum_i |V_{\omega,i} \, Z_{\omega,i} / (Z_T + Z_{\omega,i})|}{\sum_i |Z_{\omega,i} / (Z_T + Z_{\omega,i})|^2},
      \qquad
      \varepsilon(Z_T) = \frac{1}{N} \left[ \sum_i |V_{\omega,i}|^2 - \frac{\left( \sum_i |V_{\omega,i} Z_{\omega,i} / (Z_T + Z_{\omega,i})| \right)^2}{\sum_i |Z_{\omega,i} / (Z_T + Z_{\omega,i})|^2} \right].

   QMix evaluates :math:`\varepsilon` on a grid of embedding resistances and reactances (``remb_range``, ``xemb_range``) and takes the minimum. The error surface (``err_surf``) shows how well-defined the result is.

The recovered circuit (``PumpedData.vt``, ``PumpedData.zt``) reproduces the pumped I-V curve, and it can be used directly in simulations (e.g., Examples #3-5). :doc:`hfss-embedding-impedance` compares it with the embedding impedance calculated from the S-parameters of the RF circuit.

IF power, gain and noise
------------------------

The IF power is calibrated with the shot noise of the unpumped junction (Woody et al., 1985), and the receiver noise temperature and gain follow from hot/cold measurements (Y-factor), with the Callen-Welton temperatures of the loads. :meth:`qmix.exp.exp_data.PumpedData.mixer_noise` compares the measured gain and noise with a small-signal simulation of the mixer, using the recovered embedding circuit. These are described in the last section of :ref:`noise`.
