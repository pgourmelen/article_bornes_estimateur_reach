"""Decoupled figure renderer reading exclusively from results/*.npz."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from render.style import PALETTE, apply_paper_style


def render_fig1_non_asymptotic_cdf(results_dir: Path, figures_dir: Path) -> Path | None:
    """Figure 1: Empirical CDF vs Section 3 (Thm 3.1) & Section 4 (Thm 4.1) bounds."""
    path = results_dir / "exp1_non_asymptotic_cdf.npz"
    if not path.exists():
        return None
    data = np.load(path)
    apply_paper_style()

    panels = [
        ("sphere", r"Hypersphere $\mathcal{S}^D(\tau) \subset \mathbb{R}^N$"),
        ("ellip_major", r"Ellipsoid (major pole, $\tau(p^*) = \tau^{\mathcal{M}}$)"),
        ("ellip_minor", r"Ellipsoid (minor pole, $\tau(p^*) > \tau^{\mathcal{M}}$)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        lam = data[f"{key}_d"] / float(data[f"{key}_R"])
        emp = data[f"{key}_emp"]
        s3_lo = data[f"{key}_s3_low"]
        s3_hi = data[f"{key}_s3_high"]
        s4_lo = data[f"{key}_s4_low"]
        s4_hi = data[f"{key}_s4_high"]

        ax.fill_between(
            lam, s3_lo, s3_hi, color=PALETTE["light_orange"], alpha=0.45,
            label="Thm. 3.1 (Beta bounds)",
        )
        ax.plot(lam, s3_lo, color=PALETTE["orange"], lw=1.0, ls="--")
        ax.plot(lam, s3_hi, color=PALETTE["orange"], lw=1.0, ls="--")

        ax.fill_between(
            lam, s4_lo, s4_hi, color=PALETTE["light_blue"], alpha=0.55,
            label="Thm. 4.1 (Directional filter)",
        )
        ax.plot(lam, s4_lo, color=PALETTE["blue"], lw=1.1, ls="-.")
        ax.plot(lam, s4_hi, color=PALETTE["blue"], lw=1.1, ls="-.")

        ax.plot(lam, emp, color="black", lw=1.8, label="Empirical CDF")
        ax.set_title(title)
        ax.set_xlabel(r"Normalized error $d / R$")
        ax.set_ylim(-0.02, 1.02)

    axes[0].set_ylabel(r"Conditional CDF $F_R(d)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()

    out = figures_dir / "fig5_1_non_asymptotic_cdf.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def render_fig2_second_order_contraction(results_dir: Path, figures_dir: Path) -> Path | None:
    """Figure 2: Contraction from O(Delta) (Cor 3.2) to O(Delta^2) (Cor 4.2)."""
    path = results_dir / "exp2_second_order_contraction.npz"
    if not path.exists():
        return None
    data = np.load(path)
    apply_paper_style()

    deltas = data["deltas"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel A: t_bar = 0.5 (Sphere, Clifford torus, Ellipsoid major/minor)
    ax = axes[0]
    t_half = 0.5
    ax.fill_between(
        deltas, data["s3_lmin_half"], data["s3_lmax_half"],
        color=PALETTE["light_orange"], alpha=0.4,
        label=r"Cor. 3.2 $[\lambda_{\min}, \lambda_{\max}]$",
    )
    ax.fill_between(
        deltas, data["s4_l0m_half"], data["s4_l0p_half"],
        color=PALETTE["light_blue"], alpha=0.6,
        label=r"Cor. 4.2 $[\lambda_0^-, \lambda_0^+]$",
    )
    ax.axhline(
        np.sqrt(t_half), color=PALETTE["slate"], ls=":", lw=1.2,
        label=r"Flat rate $\sqrt{\bar{t}}$",
    )

    series_a = [
        ("sphere_hi", "Sphere", PALETTE["blue"], "o"),
        ("torus_hi", "Clifford torus", PALETTE["green"], "s"),
        ("ellip_major", "Ellipsoid (major)", PALETTE["red"], "^"),
        ("ellip_minor", "Ellipsoid (minor)", PALETTE["purple"], "v"),
    ]
    for key, lbl, col, mk in series_a:
        q50 = data[f"{key}_q50"]
        q05 = data[f"{key}_q05"]
        q95 = data[f"{key}_q95"]
        ax.errorbar(
            deltas, q50, yerr=[q50 - q05, q95 - q50],
            fmt=mk + "-", color=col, ms=4.5, lw=1.3, capsize=2.5, label=lbl,
        )
    ax.set_title(r"Matched dimension ratio $\bar{t} = 1/2$")
    ax.set_xlabel(r"Noise-to-reach ratio $\Delta = R / \tau^{\mathcal{M}}$")
    ax.set_ylabel(r"Normalized error $\|\hat{p} - p^*\| / R$")
    ax.legend(loc="lower left", fontsize=7.8, ncol=2)

    # Panel B: Matrix manifolds (Stiefel & Grassmannian), rescaled by sqrt(t_bar)
    ax = axes[1]
    for key, lbl, col, mk, t_key in [
        ("stiefel_hi", r"Stiefel $\mathrm{St}(m,p)$", PALETTE["blue"], "o", "stiefel_hi_tbar"),
        ("grass_hi", r"Grassmann $\mathrm{Gr}(m,p)$", PALETTE["orange"], "D", "grass_hi_tbar"),
    ]:
        tb = float(data[t_key])
        s3_lo = data[f"{key}_s3_lmin"] / np.sqrt(tb)
        s3_hi = data[f"{key}_s3_lmax"] / np.sqrt(tb)
        s4_lo = data[f"{key}_s4_l0m"] / np.sqrt(tb)
        s4_hi = data[f"{key}_s4_l0p"] / np.sqrt(tb)
        if key == "stiefel_hi":
            ax.fill_between(
                deltas, s3_lo, s3_hi, color=PALETTE["light_orange"], alpha=0.35,
                label=r"Cor. 3.2 (Stiefel) / $\sqrt{\bar{t}}$",
            )
            ax.fill_between(
                deltas, s4_lo, s4_hi, color=PALETTE["light_blue"], alpha=0.55,
                label=r"Cor. 4.2 (Stiefel) / $\sqrt{\bar{t}}$",
            )
        q50 = data[f"{key}_q50"] / np.sqrt(tb)
        q05 = data[f"{key}_q05"] / np.sqrt(tb)
        q95 = data[f"{key}_q95"] / np.sqrt(tb)
        ax.errorbar(
            deltas, q50, yerr=[q50 - q05, q95 - q50],
            fmt=mk + "-", color=col, ms=4.5, lw=1.4, capsize=2.5, label=lbl,
        )
    ax.axhline(1.0, color=PALETTE["slate"], ls=":", lw=1.2, label=r"Linear tangent rate $1$")
    ax.set_title(r"Matrix manifolds (rescaled by $\sqrt{\bar{t}}$)")
    ax.set_xlabel(r"Noise-to-reach ratio $\Delta = R / \tau^{\mathcal{M}}$")
    ax.set_ylabel(r"Rescaled error $\|\hat{p} - p^*\| / (R\sqrt{\bar{t}})$")
    ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    out = figures_dir / "fig5_2_second_order_contraction.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def render_fig3_equal_energy_snr(results_dir: Path, figures_dir: Path) -> Path | None:
    """Figure 3: Equal-energy (||p*|| = 1, matched SNR) comparison across manifolds."""
    path = results_dir / "exp3_equal_energy_snr.npz"
    if not path.exists():
        return None
    data = np.load(path)
    apply_paper_style()

    snr_db = data["snr_db"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    ax.axhline(
        1.0, color=PALETTE["slate"], ls=":", lw=1.3,
        label=r"Flat subspace rate $\|\hat{p}-p^*\|/(R\sqrt{\bar{t}}) = 1$",
    )

    series = [
        ("sphere", r"Sphere ($\gamma_{\mathcal{M}} = 1$, $\Delta = \mathrm{SNR}^{-1/2}$)", PALETTE["blue"], "o"),
        ("torus", r"Clifford torus ($\gamma_{\mathcal{M}} = \sqrt{D}$, $\Delta \gg 1$)", PALETTE["red"], "s"),
        ("stiefel", r"Stiefel ($\gamma_{\mathcal{M}} = \sqrt{p}$, $\Delta \gg 1$)", PALETTE["green"], "^"),
    ]
    for key, lbl, col, mk in series:
        tb = float(data[f"{key}_tbar"])
        q50 = data[f"{key}_q50"] / np.sqrt(tb)
        q05 = data[f"{key}_q05"] / np.sqrt(tb)
        q95 = data[f"{key}_q95"] / np.sqrt(tb)
        ax.errorbar(
            snr_db, q50, yerr=[q50 - q05, q95 - q50],
            fmt=mk + "-", color=col, ms=5.0, lw=1.5, capsize=2.5, label=lbl,
        )

    ax.set_xlabel(r"Physical signal-to-noise ratio $\mathrm{SNR} = \|p^*\|^2 / R^2$ (dB)")
    ax.set_ylabel(r"Rescaled error $\|\hat{p} - p^*\| / (R\sqrt{\bar{t}})$")
    ax.set_title(r"Equal-energy comparison ($\|p^*\| = 1$) across curvature-coupling regimes")
    ax.legend(loc="upper right", fontsize=8.2)
    fig.tight_layout()

    out = figures_dir / "fig5_3_equal_energy_snr.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def render_fig4_beyond_reach(results_dir: Path, figures_dir: Path) -> Path | None:
    """Figure 4: Intermediate regime (Prop 4.9) & spectral frontier R >> tau^M."""
    p4a = results_dir / "exp4a_intermediate_regime.npz"
    p4b = results_dir / "exp4b_spectral_frontier.npz"
    if not (p4a.exists() and p4b.exists()):
        return None
    d4a = np.load(p4a)
    d4b = np.load(p4b)
    apply_paper_style()

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

    # Panel A: Intermediate regime Delta in (0, sqrt(2)) on Sphere & Clifford torus
    ax = axes[0]
    deltas_a = d4a["deltas"]
    ax.fill_between(
        deltas_a, d4a["l0_minus"], d4a["l0_plus"],
        color=PALETTE["light_blue"], alpha=0.55,
        label=r"Cor. 4.8 $[\lambda_0^-, \lambda_0^+]$",
    )
    ax.axvline(1.0, color=PALETTE["red"], ls="--", lw=1.1, label=r"Reach boundary $\Delta = 1$")
    ax.axvline(
        np.sqrt(2.0), color=PALETTE["slate"], ls=":", lw=1.1,
        label=r"$\Delta = 1/\sqrt{\bar{t}} = \sqrt{2}$",
    )

    for key, lbl, col, mk in [
        ("sphere", "Sphere", PALETTE["blue"], "o"),
        ("torus", "Clifford torus", PALETTE["green"], "s"),
    ]:
        q50 = d4a[f"{key}_q50"]
        q05 = d4a[f"{key}_q05"]
        q95 = d4a[f"{key}_q95"]
        ax.errorbar(
            deltas_a, q50, yerr=[q50 - q05, q95 - q50],
            fmt=mk + "-", color=col, ms=4.5, lw=1.4, capsize=2.2, label=lbl,
        )
    ax.set_title(r"Intermediate regime ($\bar{t} = 1/2$)")
    ax.set_xlabel(r"$\Delta = R / \tau^{\mathcal{M}}$")
    ax.set_ylabel(r"Normalized error $\|\hat{p} - p^*\| / R$")
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel B: Stiefel R >> tau^M
    ax = axes[1]
    ds = d4b["stiefel_deltas"]
    st_colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"]]
    n_st = int(d4b["n_stiefel_configs"])
    for idx in range(n_st):
        m_val = int(d4b[f"stiefel_{idx}_m"])
        p_val = int(d4b[f"stiefel_{idx}_p"])
        tb = float(d4b[f"stiefel_{idx}_tbar"])
        q50 = d4b[f"stiefel_{idx}_q50"] / np.sqrt(tb)
        ax.plot(
            ds, q50, "o-", color=st_colors[idx % len(st_colors)], ms=4.0,
            label=rf"$\mathrm{{St}}({m_val},{p_val})$",
        )
    ax.axvline(1.0, color=PALETTE["red"], ls="--", lw=1.1, label=r"$\Delta = 1$")
    ax.axhline(1.0, color=PALETTE["slate"], ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_title(r"Stiefel: survival at $R \gg \tau^{\mathcal{M}} = 1$")
    ax.set_xlabel(r"$\Delta = R / \tau^{\mathcal{M}}$ (log scale)")
    ax.set_ylabel(r"Rescaled error $\|\hat{p} - p^*\| / (R\sqrt{\bar{t}})$")
    ax.legend(loc="lower left", fontsize=8)

    # Panel C: Grassmannian R >> tau^M
    ax = axes[2]
    dg = d4b["grass_deltas"]
    n_gr = int(d4b["n_grass_configs"])
    for idx in range(n_gr):
        m_val = int(d4b[f"grass_{idx}_m"])
        p_val = int(d4b[f"grass_{idx}_p"])
        tb = float(d4b[f"grass_{idx}_tbar"])
        q50 = d4b[f"grass_{idx}_q50"] / np.sqrt(tb)
        ax.plot(
            dg, q50, "D-", color=st_colors[idx % len(st_colors)], ms=4.0,
            label=rf"$\mathrm{{Gr}}({m_val},{p_val})$",
        )
    ax.axvline(1.0, color=PALETTE["red"], ls="--", lw=1.1, label=r"$\Delta = 1$")
    ax.axhline(1.0, color=PALETTE["slate"], ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_title(r"Grassmannian: survival at $R \gg \tau^{\mathcal{M}} = 1/\sqrt{2}$")
    ax.set_xlabel(r"$\Delta = R / \tau^{\mathcal{M}}$ (log scale)")
    ax.set_ylabel(r"Rescaled error $\|\hat{p} - p^*\| / (R\sqrt{\bar{t}})$")
    ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    out = figures_dir / "fig5_4_beyond_reach_spectral.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def render_all_figures(results_dir: Path, figures_dir: Path) -> list[Path]:
    """Render all available figures from saved numerical results."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for fn in (
        render_fig1_non_asymptotic_cdf,
        render_fig2_second_order_contraction,
        render_fig3_equal_energy_snr,
        render_fig4_beyond_reach,
    ):
        p = fn(results_dir, figures_dir)
        if p is not None:
            generated.append(p)
    return generated
