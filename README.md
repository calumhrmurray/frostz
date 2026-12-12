![frostz — probability-summed template-fitting photometric redshifts with learnt rest-frame modes](assets/frostz_banner.png)

# frostz

**Probability-summed template-fitting photometric redshifts with learnt rest-frame modes.**

`frostz` is a physical template-fitting photometric redshift method developed for all-sky low-resolution spectrophotometry (SPHEREx, 102 channels from 0.75 to 5 µm) combined with broad-band optical photometry (Legacy Surveys *griz*).

Standard template fitters like EAZY mix a handful of fixed templates *in flux space* to build one best-fitting spectrum at each trial redshift. `frostz` instead fits a large library of stellar-population synthesis templates one at a time, marginalises each galaxy's brightness and a low-rank set of learnt rest-frame spectral mismatch modes analytically, and **sums the templates in probability space** using learnt prior weights.

- **Lightweight core:** pure `numpy` + `scipy` for fitting, Woodbury marginalisation, posterior summaries, and residual-mode extraction.
- **Optional PyTorch training:** `pip install frostz[train]` adds end-to-end gradient-descent training of template corrections, channel zero points, error floors, weights, and rest-frame modes.
- **No black box:** every learnt component is an inspectable rest-frame spectrum, channel factor, or template weight; the output $P(z \mid f)$ is a genuine likelihood posterior with explicit failure flags.

![Synthetic quickstart demo](examples/quickstart_demo.png)

---

## How `frostz` differs from EAZY

EAZY combines 12 fixed FSPS templates by solving for one non-negative *flux mixture* at each trial redshift:

$$\mathrm{model}(z) = \sum_{i=1}^{12} \alpha_i\, m_i(z), \quad \alpha_i \ge 0 \qquad \longrightarrow \qquad P(z) \propto e^{-\chi^2_{\min}(z)/2} \times \mathrm{prior}.$$

`frostz` sums **in probability** rather than in flux: a galaxy is *"probably template 677, possibly 253"*, not *"0.6 × template 4 + 0.3 × template 5"*.

| | EAZY | `frostz` |
|---|---|---|
| **Templates** | 12 fixed FSPS templates | Large SPS bank (e.g. 1,000 CIGALE medoids) with smooth rest-frame corrections (Eq. 1) |
| **How templates combine** | One best non-negative flux mix per $z$ | Every template fitted alone; likelihoods summed with learnt weights $w_k$ (Eq. 5) |
| **Galaxy brightness $A$** | Best-fit amplitude | Analytically integrated out under a flat prior in $\ln A$ (Eq. 4) |
| **External optical bands** | Same amplitude as main photometry | Independent free amplitude group, so only optical colours enter (no aperture/size bias) |
| **Template error** | Fixed diagonal template error function | Learnt per-channel floor $s_j$ + low-rank learnt rest-frame modes $M_\ell(z)$ (Eq. 3) |
| **What is calibrated** | Per-band zero points | Corrections, zero points, error floors, template weights, and modes jointly (Eq. 6) |

---

## The model in six equations

1. **Rest-frame template corrections** — each base stellar-population template $T_k^0(\lambda)$ is bent by a shared rest-frame correction $a_0(\lambda)$ and a member-specific correction $a_k(\lambda)$, represented on a smooth spline basis in $\ln\lambda$:

   $$T_k(\lambda) = T_k^0(\lambda)\,\exp\!\big[a_0(\lambda) + a_k(\lambda)\big] \tag{1}$$

2. **Channel response and zero points** — each template is redshifted and integrated through channel $j$'s transmission curve $R_j(\lambda)$ with a per-channel multiplicative zero point $\mathrm{zp}_j$:

   $$m_{kj}(z) = \mathrm{zp}_j \int R_j(\lambda)\, T_k\!\left(\frac{\lambda}{1+z}\right) d\lambda \tag{2}$$

3. **Non-diagonal covariance with learnt rest-frame modes** — each channel carries its measurement variance $\sigma_j^2$ plus a learnt fractional error floor $s_j \tilde{f}_j$ (where $\tilde{f}_j$ is the galaxy's smoothed flux), plus $N_{\mathrm{mode}}$ learnt rest-frame spectral shapes $M_\ell(z)$ scaled by the galaxy's flux scale $S$ and prior widths $\sigma_\ell$:

   $$C(z) = \mathrm{diag}\!\big(\sigma_j^2 + s_j^2 \tilde{f}_j^2\big) + S^2 \sum_{\ell=1}^{N_{\mathrm{mode}}} \sigma_\ell^2\, M_\ell(z)\, M_\ell(z)^T \tag{3}$$

   Putting $M_\ell(z)$ into $C$ is algebraically identical to letting each galaxy add $\sum_\ell b_\ell M_\ell$ to its template with $b_\ell \sim \mathcal{N}(0, S^2 \sigma_\ell^2)$ and integrating $b_\ell$ out analytically via the Woodbury identity. Because the mode term scales with $S^2$, $C$ is strongly non-diagonal for bright galaxies (absorbing correlated template–data mismatch such as continuum tilts, the 1.6 µm bump, 2.3 µm CO, and 3.3 µm PAH) and automatically reduces to diagonal noise for faint, sky-limited galaxies.

4. **Amplitude-marginalised template likelihood** — each template $k$ is evaluated on its own with its continuous brightness $A$ integrated out under a flat prior in $\ln A$:

   $$L_k(z) = \int d\ln A\; \mathcal{N}\!\big(f;\; A\,m_k(z),\; C(z)\big) \tag{4}$$

   When supplementary broad-band photometry (such as Legacy *griz*) is included as a second channel group, it receives its own independent marginalised amplitude $A_{\mathrm{opt}}$, so only optical *colours* inform the redshift and PSF-vs-total aperture differences never introduce size-dependent bias.

5. **Probability-space summation** — the marginal likelihood at redshift $z$ sums over all templates weighted by their learnt prior probabilities $w_k$:

   $$p(f \mid z) = \sum_{k=1}^{K} w_k\, L_k(z) \tag{5}$$

   With a flat prior in $z$, the posterior is $P(z \mid f) \propto p(f \mid z)$, summarised by its median $z_{50}$ and central 68% interval $[z_{16}, z_{84}]$ after cubic-spline refinement in $\ln(1+z)$.

6. **Joint spectroscopic learning** — on spectroscopic training galaxies, all learnt parameters are optimised together by maximising the conditional log-probability of the true redshift (plus a generative term keeping $T_k$ realistic spectra and smoothness priors on $a_0, a_k, M_\ell$):

   $$\max \sum_{g} \tilde{w}_g \left[ \lambda_{\mathrm{cond}} \ln P(z_{\mathrm{spec},g} \mid f_g) + \frac{\lambda_{\mathrm{gen}}}{n_{\mathrm{chan}}} \ln p(f_g \mid z_{\mathrm{spec},g}) \right] - \mathrm{prior} \tag{6}$$

---

## Why not a black-box neural network?

On the same SPHEREx + *griz* training set (573,740 DESI BGS galaxies in 10 sky cells), a dedicated 1-D convolutional neural network is only ~3–5% tighter overall, and `frostz` with 8 learnt modes matches it at the bright end ($r < 18$) while staying a physical forward model:

1. **Out-of-distribution safety:** a neural network is bounded by its training redshift and colour distribution; `frostz` shifts physical SEDs through measured filter curves and extrapolates cleanly beyond the training range.
2. **A genuine likelihood:** `frostz` produces a physical posterior $P(z \mid f)$ with explicit grid-edge failure flags, rather than a classifier histogram calibrated only on the training set.
3. **Inspectable and extensible:** every learnt correction, zero point, weight, and mode can be plotted and physically interpreted; adding new bands (e.g. WISE W1/W2 or Euclid *YJH*) simply adds their filter curves.

On held-out SPHEREx + Legacy Surveys galaxies ($0.05 < z < 0.6$, $r < 20.5$), each step of the `frostz` ladder plays a distinct physical role:

- **1,000 learnt templates + weights (Eqs. 1, 2, 5):** removes the low-$z$ template bias of EAZY ($|\mathrm{bias}| < 0.001$) and cuts faint-end outliers by more than half.
- **8 learnt rest-frame modes (Eq. 3):** cuts bright-end scatter ($r < 18$) by ~20%, where photometry is template-limited rather than noise-limited.
- **Optical *griz* colours with free amplitude (Eq. 4):** cuts faint-end scatter ($r \approx 20$) by ~25% and halves faint outliers without introducing galaxy-size bias, reaching $\sigma_{\mathrm{NMAD}} = 0.0069$ and $0.46\%$ outliers on held-out DESI galaxies (and $\sigma_{\mathrm{NMAD}} = 0.010$ on complete spectroscopic fields to $r = 20.6$).

---

## Installation

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[plot]"    # matplotlib for diagnostic plots
pip install -e ".[train]"   # PyTorch for end-to-end gradient training (Eq. 6)
pip install -e ".[all]"     # everything, including pytest
```

---

## Quickstart

### 1-command synthetic demo

Run a self-contained synthetic benchmark (48 SPHEREx-like channels + optical *griz*, 100% synthetic galaxies, takes ~2 seconds on a laptop CPU):

```bash
frostz demo --plot demo.png
```

Or run the full 3-panel comparison script in `examples/`:

```bash
python examples/quickstart.py
```

### Python API

```python
import numpy as np
import frostz
from frostz.mock import make_synthetic_catalogue

# 1. Build (or load) a FilterBank and TemplateBank
cat = make_synthetic_catalogue(n_galaxies=50, seed=7)
z_grid = frostz.log_zgrid(z_min=0.005, z_max=0.9, dlnz=0.005)

# 2. Fit photometric redshifts (pure NumPy/SciPy, Woodbury modes included)
posterior = frostz.fit(
    cat.flux,
    cat.variance,
    cat.bank,
    cat.filters,
    ok=cat.ok,
    z_grid=z_grid,
    return_template_posteriors=True,
)

# 3. Inspect summaries and accuracy
metrics = frostz.score_redshifts(
    posterior.z50,
    cat.z_true,
    z16=posterior.z16,
    z84=posterior.z84,
    fail=posterior.fail,
)
print(metrics)

# 4. Save / reload a calibrated bank
cat.bank.save("my_bank.npz")
reloaded = frostz.TemplateBank.load("my_bank.npz")
```

### Learning rest-frame modes and training a bank

To extract rest-frame mismatch modes $M_\ell(\lambda)$ directly from spectroscopic residuals (pure NumPy/SciPy, no PyTorch required):

```python
modes, widths = frostz.extract_residual_modes(
    flux_train, var_train, z_spec_train, bank, filters, n_modes=8
)
bank.modes = modes
bank.mode_widths = widths
```

To jointly optimise template corrections, zero points, error floors, weights, and modes via Eq. (6) (requires `pip install frostz[train]`):

```python
cfg = frostz.TrainConfig(epochs=10, learn_modes=True, learn_mode_widths=True)
trained_bank, history = frostz.train_bank(
    bank, filters, flux_train, var_train, z_spec_train, config=cfg
)
```

---

## License

MIT License — see [LICENSE](LICENSE).
