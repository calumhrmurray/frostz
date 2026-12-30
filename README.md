![frostz — probabilistic galaxy redshift estimation](assets/frostz_banner.png)

# frostz

`frostz` is a code for probabilistic galaxy redshift estimation. It relies on a template bank of 1,000 stellar-population templates, and the probability distribution for the redshift of a particular galaxy is calculated by summing the likelihoods of each of the templates:

$$
P(z \mid f) \propto \sum_{k} w_k\, p(f \mid z, k)
$$

where $z$ is the galaxy redshift, $f$ is the measured galaxy flux, $w_k$ are the template weights, and $k$ indexes the different templates.

Since stellar population synthesis is difficult, part of `frostz` is learnt using spectroscopic redshifts. `frostz` learns:

- **Zero-point corrections** and **error floors** per channel
- **Rest-frame corrections** for each of the templates
- **A weight per template**
- **Spectral shapes that we don't care about for redshift estimation**

Each of these is learnt once using a spectroscopic training set, and we can then apply the model outside of the training set.

![Synthetic quickstart demo](examples/quickstart_demo.png)

---

## How it works

### 1. Templates and rest-frame corrections

We start with a library of stellar-population templates $T_k^0(\lambda)$ generated with CIGALE. Each template is corrected in its rest frame by a shared correction $a_0(\lambda)$ and its own smooth correction $a_k(\lambda)$:

$$
T_k(\lambda) = T_k^0(\lambda) \exp\left(a_0(\lambda) + a_k(\lambda)\right) \tag{1}
$$

Moved to redshift $z$ and passed through channel $j$'s response $R_j(\lambda)$ with a learnt zero point $\mathrm{zp}_j$, template $k$ predicts flux:

$$
m_{kj}(z) = \mathrm{zp}_j \int R_j(\lambda)\, T_k\left(\frac{\lambda}{1+z}\right) d\lambda \tag{2}
$$

A correction multiplies the template at a rest wavelength, so as $z$ changes it slides across the channels. A zero point multiplies one channel, whatever galaxy or template is in it.

### 2. The covariance and the learnt modes

The covariance $C$ has two parts:

$$
C(z) = \mathrm{diag}\left(\sigma_j^2 + s_j^2 \tilde{f}_j^2\right) + S^2 \sum_{\ell=1}^{N_{\mathrm{mode}}} \sigma_\ell^2\, M_\ell(z)\, M_\ell(z)^T \tag{3}
$$

- **First term (diagonal):** each channel's measured noise $\sigma_j^2$ plus a learnt fractional error floor $s_j$ times the galaxy's smoothed flux $\tilde{f}_j$. Without this floor, bright galaxies are over-fitted wherever real galaxies differ slightly from the templates.
- **Second term (non-diagonal):** each mode $M_\ell$ is a whole rest-frame spectrum, and $M_\ell M_\ell^T$ is an outer product that correlates every pair of channels. Its off-diagonal says *"if this channel is high, so is that one, in this shape"*. Putting it in $C$ is the same as letting each galaxy add $\sum_\ell b_\ell M_\ell$ to its template with $b_\ell \sim \mathcal{N}(0, S^2 \sigma_\ell^2)$ and integrating the $b_\ell$ out via the Woodbury identity.

Because the mode term scales with the galaxy's flux $S^2$, $C$ is non-diagonal for bright galaxies (saying *"this galaxy may differ from the template in these shapes, and only these"*) and automatically diagonal for faint, noise-limited galaxies. Only the span of the modes matters, not each individual shape: rotating the modes into any other basis with the same sum leaves every galaxy's likelihood identical.

### 3. Brightness integrated out, templates summed in probability

For each template $k$ at trial redshift $z$, the galaxy's continuous brightness $A$ is integrated out under a flat prior in $\ln A$:

$$
L_k(z) = \int d\ln A\; \mathcal{N}\left(f;\; A\,m_k(z),\; C(z)\right) \tag{4}
$$

When supplementary broad-band photometry (such as optical *griz*) is included, it enters as its own channel group with its own free amplitude, integrated out separately. Only the optical colours inform the fit, never the flux ratio between surveys — which is where galaxy size or aperture differences would enter.

The likelihood at redshift $z$ is then the weighted sum over all templates:

$$
p(f \mid z) = \sum_{k=1}^{K} w_k\, L_k(z) \tag{5}
$$

With a flat prior in $z$, the posterior is $P(z \mid f) \propto p(f \mid z)$, and its median $z_{50}$ is the default point redshift.

### 4. What is learnt

Everything above — template weights $w_k$, rest-frame corrections $a_0$ and $a_k$, channel zero points $\mathrm{zp}_j$, error floors $s_j$, and the modes $M_\ell$ and $\sigma_\ell$ — is learnt together on spectroscopic training galaxies by maximising the probability assigned to the true redshift:

$$
\max \sum_{g} \tilde{w}_g \left[ \lambda_{\mathrm{cond}} \ln P(z_{\mathrm{spec},g} \mid f_g) + \frac{\lambda_{\mathrm{gen}}}{n_{\mathrm{chan}}} \ln p(f_g \mid z_{\mathrm{spec},g}) \right] - \mathrm{prior} \tag{6}
$$

The generative term keeps the $T_k$ real spectra rather than letting them become arbitrary features that only separate redshifts, and smoothness priors keep $a_0$, $a_k$, and $M_\ell$ near the base templates where data say nothing.

### 5. A prior that depends on magnitude

With a few broad bands the colours alone often allow two redshifts, and how bright the galaxy is helps to choose. `frostz` can replace the flat prior and the weights $w_k$ with a prior on redshift and template given the magnitude $m$ in one reference band:

$$
P(z, k \mid m) = P(g \mid m)\, P(z \mid g, m)\, w_{k \mid g}, \qquad P(z \mid g, m) \propto z^{\alpha_g} \exp\left[-\left(\frac{z}{z_g(m)}\right)^{\beta_g}\right] \tag{7}
$$

Here $g$ is the group of template $k$; templates are sorted into groups by rest-frame colour. The fraction of galaxies in each group and the typical redshift $z_g$ both change with magnitude. This prior is learnt after everything else, with the likelihood held fixed. Several priors, each learnt from its own sample, can be mixed.

The prior is optional, and it works together with the modes.

### 6. Averages over the posterior

The fit knows the probability of every template at every redshift. If you know some quantity for each template at each redshift, such as a rest-frame colour, `frostz` returns its mean over the posterior of each galaxy:

$$
\langle q \rangle = \frac{\int dz \sum_k P(z, k \mid f)\, q_k(z)}{\int dz \sum_k P(z, k \mid f)} \tag{8}
$$

---

## Installation

Fitting needs only `numpy` and `scipy`. The rest is optional:

```bash
pip install -e .
pip install -e ".[numba]"     # faster fits on a CPU
pip install -e ".[jax]"       # fits on a GPU
pip install -e ".[train]"     # JAX for Eq. (6) training
pip install -e ".[library]"   # astropy, to read the public templates
pip install -e ".[plot]"      # diagnostic plots
pip install -e ".[all]"       # everything, including pytest
```

---

## Quickstart

Run the self-contained synthetic demo (takes under a second on a laptop CPU):

```bash
frostz demo --plot demo.png
# or the full 3-panel comparison:
python examples/quickstart.py
```

### Fit a table of fluxes

With a saved model, a table of fluxes is all you need. `flux` and `error` have one row per galaxy and one column per band, in the order of `model.names`. Fluxes are per unit frequency ($f_\nu$, for instance microjansky), and `frostz` takes the variance, not the error:

```python
import frostz

model = frostz.ModelGrid.load("my_model.npz")
post = frostz.fit(flux, error**2, model, mag=mag, summary="grid")

post.z50, post.z16, post.z84   # median redshift and 68% interval
post.odds                      # probability within 0.06 (1 + z) of the peak
post.chi2_min                  # chi-squared of the best template
post.averages["slope"]         # Eq. (8), for each quantity saved with the model
```

- `mag` is the magnitude in the band the prior was trained on. Leave it out if the model has no magnitude prior.
- Mark a missing band with a NaN flux, or pass `ok`, a table of True and False. Values such as -99 or 99 are read as measurements, so replace them first.
- If your errors are negative for bad measurements, mask those with `ok`, since squaring hides the sign. If your fluxes are single-precision and tiny, as in cgs units, convert them to double precision before squaring the errors.
- If `chi2_min` is in the hundreds for most galaxies, check the units of the fluxes and the order of the bands. It does not reveal errors passed in place of variances.
- `summary="grid"` suits broad bands. Leave it out for spectrophotometry, whose peaks are narrower than the redshift grid; `odds` is then taken around the median instead of the peak.
- `engine="numba"` or `engine="jax"` gives the same redshifts faster.
- `post.fail` marks galaxies that could not be fitted, and those whose posterior peaks at the highest redshift of the grid. `edge="both"` checks the lowest redshift too.

`python examples/broad_bands.py` makes `my_model.npz` from synthetic galaxies in six bands, and is the place to start if you want to train a model of your own.

From the command line, `frostz fit --bank my_model.npz --data table.npz --out redshifts.npz --summary grid` does the same for a file that holds `flux`, `variance` and `mag`.

### Python API

```python
import frostz
from frostz.mock import make_synthetic_catalogue

cat = make_synthetic_catalogue(n_galaxies=50, seed=7)
z_grid = frostz.log_zgrid(z_min=0.005, z_max=0.9, dlnz=0.005)

posterior = frostz.fit(
    cat.flux,
    cat.variance,
    cat.bank,
    cat.filters,
    ok=cat.ok,
    z_grid=z_grid,
    return_template_posteriors=True,
)

metrics = frostz.score_redshifts(
    posterior.z50,
    cat.z_true,
    z16=posterior.z16,
    z84=posterior.z84,
    fail=posterior.fail,
)
print(metrics)

cat.bank.save("my_bank.npz")
reloaded = frostz.TemplateBank.load("my_bank.npz")
```

### Learning modes and training a bank

Extract rest-frame mismatch modes $M_\ell(\lambda)$ directly from spectroscopic residuals (pure `numpy`/`scipy`):

```python
modes, widths = frostz.extract_residual_modes(
    flux_train, var_train, z_spec_train, bank, filters, n_modes=8
)
bank.modes = modes
bank.mode_widths = widths
```

Jointly train corrections, zero points, error floors, weights, and modes via Eq. (6) (`pip install -e ".[train]"`):

```python
cfg = frostz.TrainConfig(epochs=10, learn_modes=True, learn_mode_widths=True)
trained_bank, history = frostz.train_bank(
    bank, filters, flux_train, var_train, z_spec_train, config=cfg
)
```

Pass the magnitudes as well, `mag=mag_train`, and the prior of Eq. (7) is learnt too. `frostz.training_weights` makes a spectroscopic sample count like the galaxies you want to fit.

Training gives a `TemplateBank`, which holds spectra. Tabulate it once for your filters and redshifts, and save the result:

```python
z_grid = frostz.log_zgrid(z_min=0.005, z_max=2.0, dlnz=0.01)
trained_bank.grid(filters, z_grid).save("my_model.npz")
```

### Your own templates and filters

A bank starts from any library of rest-frame spectra in $f_\nu$, with wavelengths in microns, and a filter is a transmission curve, also in microns:

```python
filters = frostz.FilterBank([
    frostz.Filter(wave_g_um, transmission_g, name="g"),
    frostz.Filter(wave_r_um, transmission_r, name="r"),
])
bank = frostz.TemplateBank.from_templates(wave_um, templates, n_channels=2)
```

The templates should reach every filter at every redshift you fit. `frostz` warns if one is out of reach at the lowest redshift.

### Broad bands from public templates

You can start from public templates and filter curves. Both are downloaded once and kept in the folder you name:

```python
from frostz.library import fsps_templates, svo_filters

filters = svo_filters(["SLOAN/SDSS.g", "SLOAN/SDSS.r", "SLOAN/SDSS.i"], "cache")
wave_um, templates = fsps_templates("cache")  # 0.09 to 1.2 um
bank = frostz.TemplateBank.from_templates(
    wave_um, templates, n_channels=3, error_floor_flux="own"
)
```

`error_floor_flux="own"` makes the error floor a fraction of each band's own flux. The default uses a median over neighbouring channels, which is meant for spectrophotometry. Train the bank before you use it: the public templates have a floor and zero points that nobody has fitted.

---

## Credits

`frostz` was written by Calum Murray. Cail Daley first wrote the magnitude prior, the averages over the posterior, the `numba` and `jax` engines, the training weights and the public template library, for the photometric redshifts of [ShapePipe](https://github.com/CosmoStat/shapepipe), whose license is in [LICENSE-ShapePipe](LICENSE-ShapePipe).

The public templates are the FSPS models distributed with [EAZY](https://github.com/gbrammer/eazy-photoz), and the filter curves come from the [SVO Filter Profile Service](https://svo2.cab.inta-csic.es/theory/fps/). Please cite them if you use them.

---

## License

MIT License — see [LICENSE](LICENSE).
