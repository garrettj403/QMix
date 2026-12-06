.. _superconducting-lines:

Superconducting Transmission Lines
==================================

The tuning circuits of SIS mixers are usually made from superconducting microstrip: e.g., a Nb strip on a thin SiO\ :sub:`2` dielectric above a Nb ground plane. Below the gap frequency of the films, the films have very little loss, but they have a large *kinetic inductance*: the supercurrent penetrates the films to a depth :math:`\lambda` (~80 nm for Nb films), and the kinetic energy of the Cooper pairs adds to the inductance of the line. When the dielectric is only a few penetration depths thick, the waves are slowed down by ~20%, which shifts the frequency at which a tuning circuit resonates by the same amount. Above the gap frequency (~700 GHz for Nb), photons break Cooper pairs and the films become lossy.

QMix models these lines in three steps: the complex conductivity of the films (Mattis-Bardeen theory), the surface impedance of a film of finite thickness, and the transmission line (microstrip, coplanar waveguide or stripline) with these surface impedances. The functions are in :mod:`qmix.superconductor` (films) and :mod:`qmix.network` (lines). The conductivity, the energy gap and the film impedance are calculated by the `Mattis-Bardeen <https://github.com/garrettj403/Mattis-Bardeen>`_ package (``mattisbardeen``), which :mod:`qmix.superconductor` wraps. The model is the same as in SuperMix (Ward et al., 1999), and the results agree with it (see the end of this page).

Unlike the rest of QMix, the values here are not normalized: frequencies are in Hz, temperatures in K, lengths in m and impedances in ohms. Complex values use the engineering convention :math:`e^{+j\omega t}`, as for the impedances in the rest of QMix: inductive reactances are positive.

The energy gap
--------------

The energy gap :math:`\Delta(T)` of the superconductor decreases with temperature and vanishes at the critical temperature :math:`T_c`. QMix takes the gap at zero temperature from the gap voltage of the film, :math:`V_\mathrm{gap} = 2 \Delta(0) / e`, and its temperature dependence from the weak-coupling BCS gap equation,

.. math::

   \ln \frac{\Delta(0)}{\Delta(T)} = 2 \int_0^\infty \frac{f(E)}{E} \, \mathrm{d}\xi,
   \qquad E = \sqrt{\xi^2 + \Delta(T)^2},
   \qquad \Delta(0) = \frac{\pi}{e^{\gamma_E}} \, k_B T_c \approx 1.764 \, k_B T_c,

where :math:`f(E) = 1 / (e^{E / k_B T} + 1)` is the Fermi function and :math:`\gamma_E` is Euler's constant. With :math:`\xi = \Delta \sinh u`, the integral becomes :math:`2 \int_0^\infty f(\Delta \cosh u) \, \mathrm{d}u`, which :func:`qmix.superconductor.energy_gap` solves for :math:`\Delta(T) / \Delta(0)`. Only this ratio comes from BCS theory, so :math:`V_\mathrm{gap}` and :math:`T_c` don't need to satisfy the BCS ratio (for Nb films, :math:`2 \Delta(0) / k_B T_c \approx 3.5-3.9`). Near :math:`T_c`, :math:`\Delta(T) / \Delta(0) \approx 1.74 \sqrt{1 - T / T_c}`.

The Mattis-Bardeen conductivity
-------------------------------

In the local (dirty) limit, i.e., when the mean free path of the electrons is much shorter than the penetration depth (true for most sputtered Nb and NbTiN films), the complex conductivity :math:`\sigma = \sigma_1 - j \sigma_2` of a superconductor follows from the Mattis-Bardeen theory (Mattis and Bardeen, 1958; here in the form of Kautz, 1978). With energies normalized to :math:`\Delta(T)`, the reduced frequency :math:`\Omega = h f / \Delta(T)` and the reduced temperature :math:`\tau = k_B T / \Delta(T)`,

.. math::

   \frac{\sigma_1}{\sigma_n} = \frac{2}{\Omega} \int_1^\infty \frac{[f(x) - f(x + \Omega)] \, g(x)}{\sqrt{x^2 - 1} \sqrt{(x + \Omega)^2 - 1}} \, \mathrm{d}x
   + \frac{1}{\Omega} \int_{1 - \Omega}^{-1} \frac{[1 - 2 f(x + \Omega)] \, |g(x)|}{\sqrt{x^2 - 1} \sqrt{(x + \Omega)^2 - 1}} \, \mathrm{d}x,

.. math::

   \frac{\sigma_2}{\sigma_n} = \frac{1}{\Omega} \int_{\max(1 - \Omega, -1)}^{1} \frac{[1 - 2 f(x + \Omega)] \, g(x)}{\sqrt{1 - x^2} \sqrt{(x + \Omega)^2 - 1}} \, \mathrm{d}x,

with :math:`g(x) = x^2 + \Omega x + 1`, the Fermi function :math:`f(x) = 1 / (e^{x / \tau} + 1)`, and the normal-state conductivity :math:`\sigma_n = 1 / \rho_n`. The first term of :math:`\sigma_1` is the absorption by thermally excited quasiparticles, and the second term (only for :math:`h f > 2 \Delta`) is pair breaking. :func:`qmix.superconductor.mattis_bardeen` evaluates the integrals with a fixed tanh-sinh (double-exponential) rule, which handles the inverse square-root singularities at the ends of the intervals, also at the gap edge. Checks:

* At :math:`T = 0`, the integrals have a closed form in terms of complete elliptic integrals (Mattis and Bardeen, 1958), which QMix matches to ~1e-13.
* At low frequencies, :math:`\sigma_2 / \sigma_n \to (\pi \Delta / h f) \tanh(\Delta / 2 k_B T)`, which gives the London penetration depth in the local limit, :math:`\lambda = \sqrt{\hbar \rho_n / (\pi \mu_0 \Delta \tanh(\Delta / 2 k_B T))}` (:meth:`qmix.superconductor.SuperconductingFilm.penetration_depth`).
* At high frequencies, :math:`\sigma \to \sigma_n`, and above :math:`T_c`, :math:`\sigma = \sigma_n`.

The rule is vectorized over frequency (~30 us per frequency), and :class:`qmix.superconductor.SuperconductingFilm` caches the values.

Surface impedance of a film
---------------------------

The surface impedance :math:`Z_s` of a film is the ratio of the tangential electric field to the total surface current, at the surface that faces the dielectric of the line. For a local conductor, a plane wave in the metal has the wavenumber and wave impedance

.. math::

   k_1 = k_0 \, n, \qquad Z_1 = \frac{Z_\mathrm{vac}}{n}, \qquad n = \sqrt{1 - j \frac{Z_\mathrm{vac} \, \sigma}{k_0}},

with :math:`k_0 = \omega / c` and the branch of the square root with :math:`\mathrm{Im}(n) \le 0`, so that the wave decays into the metal. The film is then a section of transmission line of length :math:`t` (its thickness), terminated on the far side by an impedance :math:`Z_b` (by default the impedance of free space :math:`Z_\mathrm{vac}`, i.e., radiation from the back of the film):

.. math::

   Z_s = Z_1 \frac{1 + \Gamma}{1 - \Gamma},
   \qquad \Gamma = \frac{Z_b - Z_1}{Z_b + Z_1} \, e^{-2 j k_1 t}.

This is :func:`qmix.superconductor.film_impedance`. For stacks of films (:class:`qmix.superconductor.Multilayer`, e.g., a thin Nb film on NbTiN), the formula is applied layer by layer, from the back: the surface impedance of the layers behind a film is its termination. Limits: for a thick normal metal, :math:`Z_s = (1 + j) \sqrt{\pi f \mu_0 \rho}` (skin effect); for a thick superconductor at low frequencies, :math:`Z_s \approx j \omega \mu_0 \lambda`; and for a film much thinner than the skin or penetration depth, :math:`Z_s \approx 1 / (\sigma t + 1 / Z_b)`. QMix uses SciPy's physical constants. The thickness also enters the geometry of the strip (below).

This is a film with fields on one side (the dielectric of a microstrip line). A conductor with fields on both sides and no backing, e.g., the center conductor of a stripline or a coplanar waveguide, is excited from both faces. Seen from either face, equal currents on the two faces (``zs(freq, temp, excitation='symmetric')``) and opposite currents (``'antisymmetric'``) give

.. math::

   Z_s^\mathrm{sym} = Z_1 \coth(j k_1 t / 2), \qquad Z_s^\mathrm{anti} = Z_1 \tanh(j k_1 t / 2).

For a thick film, both equal the one-sided :math:`Z_s`. For a film much thinner than the penetration depth, :math:`Z_s^\mathrm{sym} \approx 2 / (\sigma t)`: each face carries half of the current, so each sees twice the sheet impedance (for a superconductor, twice the sheet kinetic inductance :math:`\mu_0 \lambda^2 / t`). Stacks of films have only the one-sided form.

Transmission lines
------------------

A transmission line is described by its series impedance :math:`Z'` and shunt admittance :math:`Y'` per unit length, which give its characteristic impedance and propagation constant,

.. math::

   Z_c = \sqrt{Z' / Y'}, \qquad \gamma = \alpha + j \beta = \sqrt{Z' \, Y'},

with waves that vary as :math:`e^{-\gamma z}`. For all three lines in QMix, the lossless line (perfect conductors) gives :math:`Z' = j k Z_0` and :math:`Y' = j k / Z_0`, with :math:`k = \omega \sqrt{\epsilon_\mathrm{eff}} / c`, the effective permittivity :math:`\epsilon_\mathrm{eff}` and the characteristic impedance :math:`Z_0` of the geometry. The conductors add their surface impedances, weighted by *geometric factors* :math:`g` (in 1/m) that describe how the current is distributed over the width of each conductor:

.. math::

   Z' = j k Z_0 + \sum_\mathrm{conductors} g \, Z_s.

The real part of :math:`Z_s` gives the conductor loss, and its imaginary part (the kinetic inductance of a superconductor, :math:`\approx j \omega \mu_0 \lambda` for a thick film) adds to the inductance of the line. For small losses, both the propagation constant and the characteristic impedance increase by the same factor,

.. math::

   \frac{\beta}{\beta_0} \approx \frac{Z_c}{Z_0} \approx \sqrt{1 + \frac{\sum g \, \mathrm{Im}(Z_s)}{k Z_0}},

i.e., the waves are slower and the line has a higher impedance. The factors :math:`g` are roughly one over the effective width of each conductor, so narrow lines on thin dielectrics are affected most. Dielectric loss enters :math:`Y'` through the loss tangent.

The three lines differ in their geometry, and so in :math:`\epsilon_\mathrm{eff}`, :math:`Z_0` and the geometric factors:

.. list-table::
   :header-rows: 1
   :widths: 18 30 30 22

   * - Line
     - Lossless line
     - Geometric factors
     - Films
   * - Microstrip (:func:`~qmix.network.microstrip`)
     - Hammerstad-Jensen, with Kirschning-Jansen dispersion
     - Yassin-Withington (conformal mapping)
     - One-sided (fields on the dielectric side)
   * - Coplanar waveguide (:func:`~qmix.network.cpw`)
     - Bahl-Bhartia (conformal mapping), as SuperMix
     - Collin (thin CPW, edge cutoff set by the thickness)
     - Two-sided (both faces carry current)
   * - Stripline (:func:`~qmix.network.stripline`)
     - Wheeler (1978)
     - Wheeler's incremental inductance rule
     - Strip two-sided, ground planes one-sided

The microstrip model is SuperMix's, and the lossless CPW too; the conductor losses of the CPW and the stripline go beyond SuperMix. The sections below give the details of each line.

Microstrip lines
----------------

:func:`qmix.network.microstrip` gives the characteristic impedance :math:`Z_c` and the propagation constant :math:`\gamma = \alpha + j \beta` (waves vary as :math:`e^{-\gamma z}`) of a microstrip line: a strip of width :math:`w` and thickness :math:`t`, on a dielectric of thickness :math:`h` and relative permittivity :math:`\epsilon_r` (and loss tangent :math:`\tan\delta`) above a ground plane, with an optional superstrate above the strip (default: vacuum). It combines:

1. **The effective permittivity** :math:`\epsilon_\mathrm{eff}` of the lossless line: the quasi-static value of Hammerstad and Jensen (1980), including the strip thickness as a correction to its width, with the dispersion of Kirschning and Jansen (1982) (:math:`\epsilon_\mathrm{eff}` rises towards :math:`\epsilon_r` at high frequencies).
2. **Geometric factors** from the conformal mapping of Yassin and Withington (1995): :math:`g_1`, the external inductance per unit length divided by :math:`\mu_0`, which gives the characteristic impedance of the lossless line :math:`Z_0 = Z_\mathrm{vac} \, g_1 / \sqrt{\epsilon_\mathrm{eff}}`; and :math:`g_s` and :math:`g_g` (in 1/m), which weight the surface impedances of the strip and the ground plane by the current distributions on them (roughly, one over the effective width of each conductor).
3. **The surface impedances** of the strip and the ground plane, which add to the series impedance per unit length:

.. math::

   Z' = j k Z_0 + g_s Z_{s,\mathrm{strip}} + g_g Z_{s,\mathrm{ground}},
   \qquad
   Y' = \frac{k}{Z_0} \left( 2 \delta + j (1 - \delta^2) \right),
   \qquad k = \frac{\omega \sqrt{\epsilon_\mathrm{eff}}}{c},

.. math::

   Z_c = \sqrt{Z' / Y'}, \qquad \gamma = \sqrt{Z' \, Y'},

where :math:`\delta` is the effective dielectric loss (the loss tangents of the dielectric and the superstrate, weighted by the filling factor; it is half of the loss tangent of :math:`\gamma`). The real part of the surface impedance gives conductor loss, and its imaginary part (the kinetic inductance of a superconductor) adds to the inductance of the line: for a wide line (:math:`g_1 \to h / w`, :math:`g_s, g_g \to 1 / w`) with thick films at low frequencies, this gives Swihart's (1961) result :math:`\beta / \beta_0 = \sqrt{1 + (2 \lambda / h) \coth(t / \lambda)}`.

The strip and the ground plane can be any object with a surface impedance method ``zs(freq, temp)`` and a ``thickness``: :class:`qmix.superconductor.SuperconductingFilm`, :class:`qmix.superconductor.NormalFilm` or :class:`qmix.superconductor.Multilayer`; ``None`` means a perfect conductor. :func:`qmix.network.microstrip_line` returns the line as a 2-port :class:`qmix.network.Network`, which can be connected with other networks (e.g., :func:`qmix.network.tee`, :func:`qmix.network.transmission_line`) and used for the embedding circuit of the junctions (:func:`qmix.network.set_thevenin`, :func:`qmix.network.impedance_matrix`). Example #6 designs a twin-junction tuning circuit from Nb microstrip this way.

Coplanar waveguide
------------------

:func:`qmix.network.cpw` is SuperMix's lossless coplanar waveguide: a quasi-static conformal mapping (Bahl and Bhartia) for a center conductor of width :math:`w` and gaps :math:`s` on a substrate of thickness :math:`h` (with or without a conducting backing), with Hilberg's approximation for :math:`K(k)/K'(k)`. With films for the center conductor and the ground planes (``center``, ``ground``), their surface impedances add to the series impedance as for microstrip, :math:`Z' = j k Z_0 + g_c Z_{s,\mathrm{center}}^\mathrm{sym} + g_g Z_{s,\mathrm{ground}}^\mathrm{sym}`, with the geometric factors of a thin CPW (Collin, 2001):

.. math::

   g_c = \frac{\pi + \ln(4 \pi w / t) - k \ln\frac{1 + k}{1 - k}}{4 w (1 - k^2) K(k)^2},
   \qquad
   g_g = \frac{k \left[ \pi + \ln(4 \pi (w + 2 s) / t) - \frac{1}{k} \ln\frac{1 + k}{1 - k} \right]}{4 w (1 - k^2) K(k)^2},

with :math:`k = w / (w + 2 s)`. These follow from the current distribution of a CPW of zero thickness, :math:`J(x) \propto 1 / \sqrt{(a^2 - x^2)(b^2 - x^2)}` (:math:`a = w / 2`, :math:`b = a + s`), integrating :math:`|J|^2` up to a distance :math:`t / (4 \pi e^\pi)` from the edges, so they assume :math:`t \ll w, s` and wide ground planes. Both faces of the films carry current, hence the symmetric surface impedance (above). A loss tangent of the substrate adds :math:`Y' = j (k / Z_0)(1 - j \tan\delta_\mathrm{eff})`, with :math:`\tan\delta_\mathrm{eff} = q \epsilon_r \tan\delta / \epsilon_\mathrm{eff}` and the filling factor :math:`q = (\epsilon_\mathrm{eff} - 1)/(\epsilon_r - 1)`. Losses are not available with a conducting backing. SuperMix's CPW is lossless, so there is no SuperMix reference for these losses; the tests check the geometric factors against the integral of the current distribution, and the limits (perfect conductors, small losses).

Stripline
---------

:func:`qmix.network.stripline` is a symmetric stripline: a strip of width :math:`w` and thickness :math:`t` centered between two ground planes a distance :math:`b` apart, in a homogeneous dielectric (TEM: :math:`k = \omega \sqrt{\epsilon_r} / c`, no dispersion). The characteristic impedance of the lossless line is Wheeler's (1978),

.. math::

   Z_0 = \frac{30}{\sqrt{\epsilon_r}} \ln\left\{ 1 + \frac{4}{\pi m} \left[ \frac{8}{\pi m} + \sqrt{\left(\frac{8}{\pi m}\right)^2 + 6.27} \right] \right\},
   \qquad m = \frac{w'}{b - t},

where the effective width :math:`w'` includes the thickness of the strip; it is within 0.5% of the exact result for :math:`t = 0` (Cohn, :math:`Z_0 = 30 \pi K(k) / (\sqrt{\epsilon_r} K(k'))`, :math:`k = \mathrm{sech}(\pi w / 2 b)`). The conductors add :math:`Z' = j k Z_0 + g_s Z_{s,\mathrm{strip}}^\mathrm{sym} + g_g Z_{s,\mathrm{ground}}` (both faces of the strip carry the same current; the ground planes have fields on one side), with geometric factors from Wheeler's incremental inductance rule, :math:`g = \mu_0^{-1} \, \partial L' / \partial n`: the change of the inductance per unit length when the surfaces of the strip (:math:`w \to w - 2 \, dn`, :math:`t \to t - 2 \, dn`) or of the ground planes (:math:`b \to b + 2 \, dn`) recede. The derivatives of Wheeler's formula are calculated exactly (complex step). The rule holds when the fields penetrate much less than the dimensions of the line; for copper at 10 GHz, it reproduces Pozar's closed-form conductor loss to 0.05%. A loss tangent adds :math:`Y' = j (k / Z_0)(1 - j \tan\delta)`. SuperMix has no stripline.

Using the lines in a circuit
----------------------------

Each line has a function for its characteristic impedance and propagation constant (:func:`~qmix.network.microstrip`, :func:`~qmix.network.cpw`, :func:`~qmix.network.stripline`; useful for designing, e.g., finding the width for a given impedance) and a function for a section of line as a 2-port :class:`~qmix.network.Network` (``microstrip_line``, ``cpw_line``, ``stripline_line``). The sections are connected with the other elements of :mod:`qmix.network` into the embedding circuit of the junctions::

    nb = SuperconductingFilm(vgap=2.8e-3, tc=9.2, rho_n=5e-8, thickness=300e-9)
    line = microstrip_line(freq, length, width, 250e-9, 3.8, strip=nb, ground=nb, temp=4.2)
    stub = radial_stub(freq, 60e-6, np.radians(70), 10e-6, width, 250e-9, 3.8, strip=nb, ground=nb, temp=4.2)
    circuit = line.connect(2, stub.terminate(2, np.inf), 1)  # ...

The resulting network gives the embedding impedance seen by a junction (:func:`~qmix.network.embedding_impedance`), the Thevenin equivalent circuit for the harmonic balance (:func:`~qmix.network.thevenin`, :func:`~qmix.network.set_thevenin`, also for several junctions), and the impedance matrices of the small-signal analysis (:func:`~qmix.network.impedance_matrix`). Example #6 (:doc:`multi-junction-mixer`) designs a twin-junction tuning circuit from Nb microstrip this way, and shows that ignoring the kinetic inductance would move the resonance from 230 GHz to ~180 GHz.

The films' temperature (``temp``) sets their surface impedance. The lines' thermal *noise* is a separate, optional property: ``line.passive_noise(T)`` gives a section the thermal noise of its loss at the physical temperature :math:`T` (Bosma's theorem; see :ref:`noise`), and the noise is carried through the connections. Superconducting lines below the gap frequency are almost lossless, so they add very little noise; normal-metal lines, lossy dielectrics and lines above the gap frequency add more.

Regimes and limits
------------------

- **Below the gap frequency** (:math:`h f < 2 \Delta`, ~700 GHz for Nb): the loss is set by thermally excited quasiparticles (:math:`\propto e^{-\Delta / k_B T}`), which is tiny at 4 K and below, and the kinetic inductance dominates. For a film much thicker than :math:`\lambda`, :math:`Z_s \approx j \omega \mu_0 \lambda`; for a film much thinner, :math:`Z_s \approx j \omega \mu_0 \lambda^2 / t` (one-sided, the sheet kinetic inductance; twice this per face for two-sided excitation).
- **Above the gap frequency**: photons break Cooper pairs, :math:`\sigma_1` rises, and the films approach their normal-state surface impedance (the skin effect of the normal metal). Lines become lossy.
- **The local (dirty) limit**: the Mattis-Bardeen conductivity is local, which holds when the mean free path is much shorter than :math:`\lambda` (sputtered Nb and NbTiN films). Clean films (anomalous skin effect) are not modelled.
- **Quasi-static line models**: the characteristic impedances and the geometric factors come from static field distributions (conformal mapping), which hold while the cross section of the line is much smaller than a wavelength, as it is for SIS tuning circuits. Radiation and higher-order modes are not included, and the geometric factors of the CPW assume :math:`t \ll w, s`.

Other circuit elements
----------------------

The other passive elements of SuperMix are in :mod:`qmix.network` too, and give the same S-parameters as SuperMix to round-off: rectangular waveguide (TE10, with first-order wall and dielectric losses, :func:`qmix.network.rectangular_waveguide`), coplanar waveguide (lossless, as above), microstrip radial stubs (:func:`qmix.network.radial_stub`, made of annular microstrip sections), lines given by their electrical length (:func:`qmix.network.ideal_line`), lumped elements in series or shunt (resistor, capacitor, inductor, series and parallel RLC; the inductance of a via hole), series and parallel connections, loads, attenuators, time delays, matching transformers, circulators, hybrids, slot and twin-slot antennas, a power divider, and de-embedding (:func:`qmix.network.deembed`).

Comparison with SuperMix
------------------------

``profile/supermix/compare_lines.py`` runs SuperMix's ``super_film``, ``normal_film`` and ``microstrip`` classes (``smx_lines.cc``) on several lines (Nb and NbTiN, narrow and wide strips, thin films, lossy dielectrics and superstrates, 10 GHz to 3 THz), and ``tests/test_supermix_reference.py`` checks QMix against the stored results. With SuperMix's physical constants:

* For normal-metal films, the surface impedances and the line parameters agree to ~1e-15, so the microstrip model is the same.
* For superconductors below :math:`T / T_c = 0.04` (where both give :math:`\Delta(T) = \Delta(0)`), the conductivities agree to ~2e-8, and to 2e-6 right at the gap edge. This is the accuracy of SuperMix's integration: QMix agrees with the closed form at :math:`T = 0` to ~1e-13. The line parameters agree to ~4e-7.
* At higher temperatures, SuperMix interpolates Mühlschlegel's (1959) table of :math:`\Delta(T)` (4 digits), which differs from the BCS gap equation by up to ~1e-4, and the conductivities differ by up to ~1.5e-4 (at 4.2 K for Nb; most of it is the thermally excited quasiparticles, which depend on :math:`e^{-\Delta / k_B T}`).
