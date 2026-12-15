// smx_mixer_ports.cc
//
// SuperMix mixers with several external ports and noisy embedding circuits
// (elements at different temperatures), for comparison with QMix's
// qmix.small_signal.mixer_network (compare_mixer_ports.py). SuperMix
// balances the LO; the junction LO voltages are printed so that QMix can use
// the same operating state.
//
// Input (whitespace separated):
//
//   job vn_mV rn_ohm idc_file ikk_file
//   flo num_p npts tol fif temp_K z0_ohm     (flo, fif normalized; tol in
//                                             normalized voltage)
//   job parameters (see below)
//   npts x vb                                (normalized DC bias voltage)
//
// Jobs (frequencies in Hz, powers in W, temperatures in K, impedances in ohms):
//
//   coupler zc theta f_ref loss t_line  db_sig t_sig  db_lo t_lo  p_lo
//           zc_if theta_if f_ref_if loss_if t_line_if
//       one junction. RF: junction -- trline (zc, theta at f_ref, loss) at
//       t_line -- branch; branch -- attenuator(db_sig) at t_sig -- port 2
//       (signal); branch -- attenuator(db_lo) at t_lo -- port 3 (LO, with an
//       LO generator of power p_lo during the balance). IF: junction --
//       trline (zc_if, ...) at t_line_if -- port 2.
//
//   balanced p_lo db_sig t_sig db_if t_if
//       two junctions. RF: hybrid180 with the junctions on its ports 2 and 3;
//       port 3 of the RF circuit = hybrid port 1 (sum, LO generator), port 4
//       = hybrid port 4 (difference) -- attenuator(db_sig) at t_sig. IF: the
//       same with attenuator(db_if) at t_if on the difference port (port 4);
//       port 3 = the sum port.
//
// Output: first the mixer's port map, one line per port "# port p h index"
// (p: port of the RF/IF circuit, h: harmonic, 0 = IF, < 0 = LSB), then per
// bias point:
//
//   vb status  num_j x num_p x (vj_re vj_im)  S[a][b] (re im)  C[a][b] (re im)
//
// with the junction LO voltages as normalized peak phasors, and S and C (in
// K) of the mixer over its ports in SuperMix's order (a, b = 1 ... size),
// normalized to z0_ohm. Junction capacitances are zero (they belong in the
// circuits).

#include "supermix.h"
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

static double get() { double x; cin >> x; return x; }

int main()
{
  string job, idc_file, ikk_file;
  double vn_mV, rn_ohm, flo_norm, tol, fif_norm, temp_K, z0_ohm;
  int num_p, npts;
  cin >> job >> vn_mV >> rn_ohm >> idc_file >> ikk_file;
  cin >> flo_norm >> num_p >> npts >> tol >> fif_norm >> temp_K >> z0_ohm;
  if (!cin || (job != "coupler" && job != "balanced")) { cerr << "smx_mixer_ports: bad input" << endl; return 1; }

  const double Vn = vn_mV * mVolt;
  const double Rn = rn_ohm * Ohm;
  const double Fgap = Vn * VoltToFreq;
  const double fLO = flo_norm * Fgap;
  device::T = temp_K * Kelvin;
  device::Z0 = z0_ohm * Ohm;

  ivcurve iv(idc_file.c_str(), ikk_file.c_str());
  sis_device sis1, sis2;
  sis_device *jj[2] = {&sis1, &sis2};
  for (int j = 0; j < 2; ++j) { jj[j]->set_iv(iv); jj[j]->Vn = Vn; jj[j]->Rn = Rn; jj[j]->Cap = 0.0; }

  generator lo;
  lo.source_f = fLO;
  lo.Temp = 0.0;
  voltage_source bias1, bias2;
  bias1.R = 0.0; bias1.source_f = 0.0;
  bias2.R = 0.0; bias2.source_f = 0.0;

  circuit rf, ifc, bias;
  trline tl, tl_if;
  branch br;
  attenuator a_sig, a_lo, a_if;
  hybrid180 h_rf, h_if;
  int num_j = 0;
  mixer m;

  if (job == "coupler") {
    num_j = 1;
    tl.zchar = get() * Ohm; tl.theta = get(); tl.freq = get() * Hertz; tl.loss = get(); tl.Temp = get() * Kelvin;
    a_sig.dB = get(); a_sig.Temp = get() * Kelvin;
    a_lo.dB = get(); a_lo.Temp = get() * Kelvin;
    lo.source_power = get() * Watt;
    tl_if.zchar = get() * Ohm; tl_if.theta = get(); tl_if.freq = get() * Hertz; tl_if.loss = get();
    tl_if.Temp = get() * Kelvin;
    rf.connect(tl, 2, br, 1);
    rf.connect(br, 2, a_sig, 1);
    rf.connect(br, 3, a_lo, 1);
    rf.add_port(tl, 1);
    rf.add_port(a_sig, 2);
    rf.add_port(a_lo, 2);
    ifc.add_port(tl_if, 1);
    ifc.add_port(tl_if, 2);
    m.add_junction(sis1);
    m.set_bias(bias1);
  }
  else {
    num_j = 2;
    lo.source_power = get() * Watt;
    a_sig.dB = get(); a_sig.Temp = get() * Kelvin;
    a_if.dB = get(); a_if.Temp = get() * Kelvin;
    rf.connect(h_rf, 4, a_sig, 1);
    rf.add_port(h_rf, 2);
    rf.add_port(h_rf, 3);
    rf.add_port(h_rf, 1);
    rf.add_port(a_sig, 2);
    ifc.connect(h_if, 4, a_if, 1);
    ifc.add_port(h_if, 2);
    ifc.add_port(h_if, 3);
    ifc.add_port(h_if, 1);
    ifc.add_port(a_if, 2);
    bias.add_port(bias1, 1);
    bias.add_port(bias2, 1);
    m.add_junction(sis1);
    m.add_junction(sis2);
    m.set_bias(bias);
  }
  if (!cin) { cerr << "smx_mixer_ports: bad parameters" << endl; return 1; }

  m.set_LO(fLO).harmonics(num_p);
  m.set_if(ifc).set_rf(rf).set_balance_terminator(lo, 3);
  m.balance_parameters(200, tol * Vn, 1.0e-12, tol * Vn, 1.0e-4);
  device::f = fif_norm * Fgap;

  cout << setprecision(17);
  int size = m.size();
  for (int p = num_j + 1; p <= 4; ++p)
    for (int h = -num_p; h <= num_p; ++h) {
      int idx = m.port(p, h);
      if (idx > 0) cout << "# port " << p << " " << h << " " << idx << "\n";
    }

  for (int i = 0; i < npts; ++i) {
    double vb = get();
    bias1.source_voltage = vb * Vn;
    bias2.source_voltage = vb * Vn;
    if (i == 0) m.initialize_operating_state();
    int status = m.balance();
    cout << vb << " " << status;
    for (int j = 0; j < num_j; ++j) {
      const Vector & V = jj[j]->V();
      for (int p = 1; p <= num_p; ++p) {
        Complex v = V.read(p) * RmsToPeak / Vn;
        cout << " " << v.real << " " << v.imaginary;
      }
    }
    const sdata & sd = m.get_data();
    for (int a = 1; a <= size; ++a)
      for (int b = 1; b <= size; ++b) {
        Complex s = sd.S.read(a, b);
        cout << " " << s.real << " " << s.imaginary;
      }
    for (int a = 1; a <= size; ++a)
      for (int b = 1; b <= size; ++b) {
        Complex c = sd.C.read(a, b) / Kelvin;
        cout << " " << c.real << " " << c.imaginary;
      }
    cout << "\n";
  }
  return 0;
}
