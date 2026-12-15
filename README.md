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

---

## Installation

Pure `numpy` + `scipy` core (PyTorch is only needed for training):

```bash
pip install -e .
pip install -e ".[plot]"    # diagnostic plots
pip install -e ".[train]"   # PyTorch for Eq. (6) training
pip install -e ".[all]"     # everything, including pytest
```

---

## Quickstart

Run the self-contained synthetic demo (takes under a second on a laptop CPU):

```bash
frostz demo --plot demo.png
# or the full 3-panel comparison:
python examples/quickstart.py
```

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

Jointly train corrections, zero points, error floors, weights, and modes via Eq. (6) (`pip install frostz[train]`):

```python
cfg = frostz.TrainConfig(epochs=10, learn_modes=True, learn_mode_widths=True)
trained_bank, history = frostz.train_bank(
    bank, filters, flux_train, var_train, z_spec_train, config=cfg
)
```

---

## License

MIT License — see [LICENSE](LICENSE).
