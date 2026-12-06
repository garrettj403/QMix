// smx_noise.cc
//
// Evaluate the S-parameters and noise correlation matrices of SuperMix
// circuits with noisy elements (passive elements at different temperatures,
// transistors), so they can be compared with qmix.network / qmix.active
// (compare_noise_networks.py). Reads one job from stdin and writes one line
// per frequency to stdout. All values are in SI units (Hz, ohm, K, s).
//
// Input (whitespace separated):
//
//   job z0_ohm nfreq   job name (see below), normalizing impedance
//                      (device::Z0) and number of frequencies
//   nfreq x freq_Hz
//   parameters         depending on the job:
//
//     chain t1 db t2 zc theta f_ref loss t3 r
//         attenuator(db) at t1 -- trline(zc, theta at f_ref, loss) at t2 --
//         shunt resistor r at t3; ports: attenuator 1, resistor 2
//     tee t1 db1 t2 db2 t3 z_re z_im
//         branch (3 ports): attenuator(db1) at t1 on branch port 1,
//         attenuator(db2) at t2 on branch port 2, zterm(z) at t3 on branch
//         port 3; ports: first attenuator 1, second attenuator 2
//     hemt name temp bond
//         fhx13x | fhr02x | kukje | jpltrw160 | jpltrw300 at device::T =
//         temp (bond == 0: remove_bond_wires() for the TRW devices)
//
// Output: nfreq lines of "freq S11_re S11_im S12_re ... C11_re C11_im ..."
// (row by row; S normalized to z0, C in K).

#include "supermix.h"
#include "hemt.h"
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

static void print_sc(nport & n, double f_hz)
{
  device::f = f_hz * Hertz;
  const sdata & d = n.get_data();
  const int size = n.size();
  cout << f_hz;
  for (int i = 1; i <= size; ++i)
    for (int j = 1; j <= size; ++j) {
      Complex s = d.S.read(i, j);
      cout << " " << s.real << " " << s.imaginary;
    }
  for (int i = 1; i <= size; ++i)
    for (int j = 1; j <= size; ++j) {
      Complex c = d.C.read(i, j);
      cout << " " << c.real / Kelvin << " " << c.imaginary / Kelvin;
    }
  cout << "\n";
}

static double get() { double x; cin >> x; return x; }

int main()
{
  string job;
  double z0;
  int nfreq;
  cin >> job >> z0 >> nfreq;
  vector<double> freq(nfreq);
  for (int i = 0; i < nfreq; ++i) cin >> freq[i];
  if (!cin) { cerr << "smx_noise: bad input" << endl; return 1; }
  device::Z0 = z0 * Ohm;
  device::T = 4.2 * Kelvin;
  cout << setprecision(17);

  nport *n = 0;
  circuit ckt;
  attenuator a1, a2;
  trline tl;
  resistor r;
  branch br;
  zterm zt;
  fhx13x h1; fhr02x h2; kukje h3; jpltrw160 h4; jpltrw300 h5;

  if (job == "chain") {
    a1.Temp = get() * Kelvin; a1.dB = get();
    tl.Temp = get() * Kelvin;
    double zc = get();
    tl.zchar = zc * Ohm; tl.theta = get(); tl.freq = get() * Hertz; tl.loss = get();
    r.Temp = get() * Kelvin; r.R = get() * Ohm; r.parallel();
    ckt.connect(a1, 2, tl, 1);
    ckt.connect(tl, 2, r, 1);
    ckt.add_port(a1, 1);
    ckt.add_port(r, 2);
    n = &ckt;
  }
  else if (job == "tee") {
    a1.Temp = get() * Kelvin; a1.dB = get();
    a2.Temp = get() * Kelvin; a2.dB = get();
    zt.Temp = get() * Kelvin;
    double re = get(), im = get();
    zt.Z = Complex(re, im) * Ohm;
    ckt.connect(a1, 2, br, 1);
    ckt.connect(br, 2, a2, 1);
    ckt.connect(br, 3, zt, 1);
    ckt.add_port(a1, 1);
    ckt.add_port(a2, 2);
    n = &ckt;
  }
  else if (job == "hemt") {
    string name;
    cin >> name;
    device::T = get() * Kelvin;
    int bond = int(get());
    if (name == "fhx13x") n = &h1;
    else if (name == "fhr02x") n = &h2;
    else if (name == "kukje") n = &h3;
    else if (name == "jpltrw160") { if (!bond) h4.remove_bond_wires(); n = &h4; }
    else if (name == "jpltrw300") { if (!bond) h5.remove_bond_wires(); n = &h5; }
    else { cerr << "smx_noise: unknown transistor " << name << endl; return 1; }
  }
  else { cerr << "smx_noise: unknown job " << job << endl; return 1; }

  if (!cin) { cerr << "smx_noise: bad parameters" << endl; return 1; }
  for (int i = 0; i < nfreq; ++i) print_sc(*n, freq[i]);
  return 0;
}
