![frostz — probability-summed template-fitting photometric redshifts with learnt rest-frame modes](assets/frostz_banner.png)

# frostz

**Probability-summed template-fitting photometric redshifts with learnt rest-frame modes.**

`frostz` is a general, physical template-fitting photometric redshift method designed for both **broad-band imaging surveys** (such as DES, Euclid, and Rubin/LSST) and **low-resolution spectrophotometry** (such as SPHEREx), as well as joint multi-survey datasets combining different instruments and aperture definitions.

At each trial redshift, `frostz` fits every template in a large stellar-population synthesis bank on its own, analytically integrates out each galaxy's brightness and a low-rank set of learnt rest-frame spectral mismatch modes, and **sums the templates in probability space** using learnt prior weights. A galaxy's redshift posterior is marginalised over which template it is, rather than tied to a single best-fitting spectrum.

- **General across surveys:** works on any set of filter transmission curves — broad-band optical/NIR imaging, narrow-band or linear-variable-filter spectrophotometry, or multi-survey combinations with independent amplitude groups.
- **Lightweight core:** pure `numpy` + `scipy` for fitting, exact Woodbury marginalisation, posterior summaries, and residual-mode extraction.
- **Optional PyTorch training:** `pip install frostz[train]` adds end-to-end gradient-descent training of template corrections, channel zero points, error floors, template weights, and rest-frame modes.
- **Inspectable physics:** every learnt component is a rest-frame spectrum, channel factor, or template weight; the output $P(z \mid f)$ is a genuine likelihood posterior with explicit failure flags.

![Synthetic quickstart demo](examples/quickstart_demo.png)

---

## How `frostz` works: the model in six equations

1. **Rest-frame template corrections** — each base stellar-population template $T_k^0(\lambda)$ (e.g. a bank of 1,000 medoids drawn from a wide SPS library) is bent by a shared rest-frame correction $a_0(\lambda)$ and a member-specific correction $a_k(\lambda)$, represented on a smooth spline basis in $\ln\lambda$:

   $$T_k(\lambda) = T_k^0(\lambda)\,\exp\!\big[a_0(\lambda) + a_k(\lambda)\big] \tag{1}$$

2. **Channel response and zero points** — each template is redshifted and integrated through channel $j$'s photon-counting transmission curve $R_j(\lambda)$ with a per-channel multiplicative zero point $\mathrm{zp}_j$:

   $$m_{kj}(z) = \mathrm{zp}_j \int R_j(\lambda)\, T_k\!\left(\frac{\lambda}{1+z}\right) d\lambda \tag{2}$$

3. **Non-diagonal covariance with learnt rest-frame modes** — each channel carries its measurement variance $\sigma_j^2$ plus a learnt fractional error floor $s_j \tilde{f}_j$ (where $\tilde{f}_j$ is the galaxy's smoothed flux), plus $N_{\mathrm{mode}}$ learnt rest-frame spectral shapes $M_\ell(z)$ scaled by the galaxy's flux scale $S$ and prior widths $\sigma_\ell$:

   $$C(z) = \mathrm{diag}\!\big(\sigma_j^2 + s_j^2 \tilde{f}_j^2\big) + S^2 \sum_{\ell=1}^{N_{\mathrm{mode}}} \sigma_\ell^2\, M_\ell(z)\, M_\ell(z)^T \tag{3}$$

   Putting $M_\ell(z)$ into $C$ is algebraically identical to letting each galaxy add $\sum_\ell b_\ell M_\ell$ to its template with $b_\ell \sim \mathcal{N}(0, S^2 \sigma_\ell^2)$ and integrating $b_\ell$ out analytically via the Woodbury identity. Because the mode term scales with $S^2$, $C$ is strongly non-diagonal for bright galaxies (absorbing correlated template–data mismatch such as continuum tilts, the 1.6 µm bump, 2.3 µm CO, and 3.3 µm PAH) and automatically reduces to diagonal noise for faint, sky-limited galaxies.

4. **Amplitude-marginalised template likelihood** — each template $k$ is evaluated on its own with its continuous brightness $A$ integrated out under a flat prior in $\ln A$:

   $$L_k(z) = \int d\ln A\; \mathcal{N}\!\big(f;\; A\,m_k(z),\; C(z)\big) \tag{4}$$

   When combining surveys with different aperture or PSF definitions (for example, point-source spectrophotometry paired with total-flux optical imaging), each photometric system can be placed in its own channel group with an independent marginalised amplitude $A_g$. Only the *colours* within the supplementary survey then enter the likelihood, preventing aperture-ratio or galaxy-size systematics from biasing the redshift.

5. **Probability-space summation** — the marginal likelihood at redshift $z$ sums over all templates weighted by their learnt prior probabilities $w_k$:

   $$p(f \mid z) = \sum_{k=1}^{K} w_k\, L_k(z) \tag{5}$$

   With a flat prior in $z$ (or any user-supplied redshift prior), the posterior is $P(z \mid f) \propto p(f \mid z)$, summarised by its median $z_{50}$ and central 68% interval $[z_{16}, z_{84}]$ after cubic-spline refinement in $\ln(1+z)$.

6. **Joint spectroscopic learning** — on spectroscopic training galaxies, all learnt parameters are optimised together by maximising the conditional log-probability of the true redshift (plus a generative term keeping $T_k$ realistic spectra and smoothness priors on $a_0, a_k, M_\ell$):

   $$\max \sum_{g} \tilde{w}_g \left[ \lambda_{\mathrm{cond}} \ln P(z_{\mathrm{spec},g} \mid f_g) + \frac{\lambda_{\mathrm{gen}}}{n_{\mathrm{chan}}} \ln p(f_g \mid z_{\mathrm{spec},g}) \right] - \mathrm{prior} \tag{6}$$

---

## Why a learnt physical forward model?

`frostz` pairs the data-driven calibration of machine learning with the physical structure of SED modelling:

1. **Out-of-distribution safety:** purely empirical regressors are bounded by their training redshift and colour distribution; `frostz` shifts physical SEDs through measured filter curves and extrapolates cleanly beyond the training range.
2. **A genuine likelihood:** `frostz` produces a physical posterior $P(z \mid f)$ with calibrated 68% intervals and explicit grid-edge failure flags, rather than a classifier histogram calibrated only on the training set.
3. **Inspectable and extensible:** every learnt correction, zero point, weight, and rest-frame mode can be plotted and physically interpreted; adding new bands (e.g. optical *ugriz*, WISE W1/W2, or Euclid *YJH*) simply adds their filter curves.

---

## Applications and benchmarks

### Initial application: SPHEREx + Legacy Surveys (LSx)

`frostz` was first developed for all-sky galaxy redshifts combining 102 SPHEREx spectrophotometric channels (0.75–5 µm) with Legacy Surveys *griz* photometry (trained on 573,740 DESI BGS galaxies in 10 sky cells and evaluated on held-out sky). Each ingredient plays a distinct physical role across magnitude:

- **Learnt template bank + weights (Eqs. 1, 2, 5):** removes systematic template bias across redshift ($|\mathrm{bias}| < 0.001$) and suppresses noise-driven outliers.
- **8 learnt rest-frame modes (Eq. 3):** cuts bright-end scatter ($r < 18$) by ~20%, where photometry is template-limited rather than noise-limited.
- **Optical *griz* colours with free amplitude (Eq. 4):** cuts faint-end scatter ($r \approx 20$) by ~25% and halves faint outliers without introducing galaxy-size bias, reaching $\sigma_{\mathrm{NMAD}} = 0.0069$ and $0.46\%$ outliers on held-out DESI galaxies (and $\sigma_{\mathrm{NMAD}} = 0.010$ on complete spectroscopic fields to $r = 20.6$).

### Broad-band imaging surveys (DES Y6)

A public broad-band *griz* benchmark on **DES Y6** is currently being run and will be added here alongside the SPHEREx + Legacy Surveys results.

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

Run a self-contained synthetic benchmark (48 spectrophotometric channels + optical *griz*, 100% synthetic galaxies, takes under a second on a laptop CPU):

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
