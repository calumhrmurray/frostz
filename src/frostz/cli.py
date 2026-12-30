"""Command-line interface for ``frostz``."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .bank import TemplateBank
from .fit import ENGINES, fit
from .grid import ModelGrid
from .mock import make_synthetic_catalogue
from .posterior import score_redshifts
from .response import FilterBank, log_zgrid


def _cmd_demo(args: argparse.Namespace) -> None:
    cat = make_synthetic_catalogue(
        n_galaxies=args.n_galaxies,
        include_optical=not args.no_optical,
        with_modes=not args.no_modes,
        seed=args.seed,
    )
    z_grid = log_zgrid(z_min=0.005, z_max=0.9, dlnz=0.005)
    response = cat.filters.response_tensor(cat.bank.wave_um, z_grid)

    post_sum = fit(cat.flux, cat.variance, cat.bank, cat.filters, ok=cat.ok, z_grid=z_grid, response=response, combine="sum")
    post_best = fit(cat.flux, cat.variance, cat.bank, cat.filters, ok=cat.ok, z_grid=z_grid, response=response, combine="best")

    m_sum = score_redshifts(post_sum.z50, cat.z_true, z16=post_sum.z16, z84=post_sum.z84, fail=post_sum.fail)
    m_best = score_redshifts(post_best.z50, cat.z_true, z16=post_best.z16, z84=post_best.z84, fail=post_best.fail)

    print(f"frostz synthetic demo ({args.n_galaxies} galaxies, {cat.filters.n_channels} channels, {cat.bank.n_templates} templates, {cat.bank.n_modes} modes)")
    print(f"  probability-summed (Eq. 5): sigma_NMAD = {m_sum['sigma_nmad']:.5f}, bias = {m_sum['bias']:+.5f}, outliers = {100*m_sum['outlier_frac']:.2f}%, cov68 = {100*m_sum['cov68']:.1f}%")
    print(f"  single best template:       sigma_NMAD = {m_best['sigma_nmad']:.5f}, bias = {m_best['bias']:+.5f}, outliers = {100*m_best['outlier_frac']:.2f}%, cov68 = {100*m_best['cov68']:.1f}%")

    if args.plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise SystemExit("Plotting requires matplotlib (`pip install frostz[plot]`).") from exc

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
        # Left: example P(z)
        idx = int(np.argmin(np.abs(cat.z_true - 0.25)))
        ax1.plot(z_grid, post_sum.pdf[idx], color="#1f5fbf", lw=2.0, label="frostz (probability sum)")
        ax1.plot(z_grid, post_best.pdf[idx], color="#596273", lw=1.3, ls="--", label="single best template")
        ax1.axvline(cat.z_true[idx], color="#b03030", lw=1.5, ls=":", label=f"true z = {cat.z_true[idx]:.3f}")
        ax1.set_xlim(max(0.0, cat.z_true[idx] - 0.08), cat.z_true[idx] + 0.08)
        ax1.set_xlabel("Redshift $z$")
        ax1.set_ylabel("$P(z \\mid f)$")
        ax1.set_title("Example galaxy posterior")
        ax1.legend(frameon=False, fontsize=9)

        # Right: recovered vs true z
        ok_p = ~post_sum.fail & np.isfinite(post_sum.z50)
        ax2.plot([0, 0.65], [0, 0.65], color="#8a919e", lw=1.0, ls="--")
        ax2.errorbar(
            cat.z_true[ok_p],
            post_sum.z50[ok_p],
            yerr=[post_sum.z50[ok_p] - post_sum.z16[ok_p], post_sum.z84[ok_p] - post_sum.z50[ok_p]],
            fmt="o",
            ms=3.5,
            lw=0.8,
            color="#1f5fbf",
            alpha=0.8,
        )
        ax2.set_xlabel("True redshift $z_{\\mathrm{true}}$")
        ax2.set_ylabel("Recovered $z_{50}$")
        ax2.set_title(f"$\\sigma_{{\\mathrm{{NMAD}}}} = {m_sum['sigma_nmad']:.4f}$, 68% cov = {100*m_sum['cov68']:.0f}%")

        out_path = Path(args.plot)
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        print(f"  saved plot to {out_path}")


def _cmd_fit(args: argparse.Namespace) -> None:
    with np.load(args.bank) as f:
        is_grid = "flux" in f
    with np.load(args.data) as f:
        data = {name: f[name] for name in f.files}
    missing = {"flux", "variance"} - set(data)
    if missing:
        raise SystemExit(f"{args.data} has no {' or '.join(sorted(missing))}. It holds {', '.join(data)}.")
    if is_grid:
        # The grid holds its own redshifts, so --z-min, --z-max and --dlnz do not apply.
        model, tabulate = ModelGrid.load(args.bank), {}
    else:
        if "centers_um" not in data:
            raise SystemExit(
                f"{args.bank} is a TemplateBank, so {args.data} must hold centers_um, the channel centres. "
                "Or save a model with its filters: bank.grid(filters).save(path)."
            )
        model = TemplateBank.load(args.bank)
        tabulate = dict(
            filters=FilterBank.gaussian_channels(data["centers_um"], resolving_power=data.get("resolving_power", 41.0)),
            z_grid=log_zgrid(z_min=args.z_min, z_max=args.z_max, dlnz=args.dlnz),
        )
    # A catalogue may hold magnitudes that a model without a prior has no use for.
    mag = data.get("mag") if model.prior is not None else None
    post = fit(
        data["flux"], data["variance"], model, **tabulate,
        ok=data.get("ok"), mag=mag, engine=args.engine, summary=args.summary,
    )
    np.savez_compressed(
        args.out,
        z_grid=post.z_grid,
        z50=post.z50,
        z16=post.z16,
        z84=post.z84,
        z_ml=post.z_ml,
        sigma_z=post.sigma_z,
        odds=post.odds,
        fail=post.fail,
        ln_like=post.ln_like,
        chi2_min=post.chi2_min,
        **{f"mean_{name}": value for name, value in post.averages.items()},
    )
    print(f"Fitted {len(post)} galaxies -> {args.out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frostz",
        description="Probability-summed template-fitting photometric redshifts with learnt rest-frame modes.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run a self-contained synthetic photometric redshift demo.")
    p_demo.add_argument("-n", "--n-galaxies", type=int, default=80, help="Number of synthetic galaxies.")
    p_demo.add_argument("--seed", type=int, default=7, help="Random seed.")
    p_demo.add_argument("--no-optical", action="store_true", help="Omit synthetic optical griz channels.")
    p_demo.add_argument("--no-modes", action="store_true", help="Omit synthetic rest-frame mismatch modes.")
    p_demo.add_argument("--plot", default="", help="Optional output PNG path for the diagnostic plot.")
    p_demo.set_defaults(func=_cmd_demo)

    p_fit = sub.add_parser("fit", help="Fit an .npz flux catalogue with a saved model.")
    p_fit.add_argument("--bank", required=True, help="Saved ModelGrid, or saved TemplateBank.")
    p_fit.add_argument("--data", required=True, help="Input .npz with flux, variance and, where needed, ok and mag. With a TemplateBank also centers_um: the channels are then Gaussian, of resolving power 41 or the file's resolving_power.")
    p_fit.add_argument("--out", required=True, help="Path to output .npz file.")
    p_fit.add_argument("--engine", choices=ENGINES, default="numpy")
    p_fit.add_argument("--summary", choices=("spline", "grid"), default="spline")
    p_fit.add_argument("--z-min", type=float, default=0.001, help="Redshift grid, with a TemplateBank only.")
    p_fit.add_argument("--z-max", type=float, default=2.0, help="As --z-min.")
    p_fit.add_argument("--dlnz", type=float, default=0.005, help="As --z-min.")
    p_fit.set_defaults(func=_cmd_fit)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
