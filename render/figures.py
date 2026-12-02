"""Decoupled figure renderer reading exclusively from results/*.npz."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from render.style import PALETTE, apply_paper_style


def render_fig1_non_asymptotic_cdf(results_dir: Path, figures_dir: Path) -> Path | None:
    """Figure 5.1: Empirical CDF vs Section 3 (Thm 3.1) & Section 4 (Thm 4.1) bounds."""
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

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6), sharey=True)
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
            label="Thm. 4.1 (Directional filter, exact Beta tail)",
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


def _plot_cor32_cor42_bands(
    ax: plt.Axes,
    deltas_dense: np.ndarray,
    s3_lmin: np.ndarray,
    s3_lmax: np.ndarray,
    s4_l0m: np.ndarray,
    s4_l0p: np.ndarray,
    scale: float = 1.0,
) -> None:
    """Plot clean dense Cor 3.2 (orange) & Cor 4.2 (blue) envelopes without phantom entries."""
    s3_lo = s3_lmin / scale
    s3_hi = s3_lmax / scale
    s4_lo = s4_l0m / scale
    s4_hi = s4_l0p / scale

    valid_s3 = np.isfinite(s3_hi)
    if np.sum(valid_s3) >= 2:
        ax.fill_between(
            deltas_dense[valid_s3], s3_lo[valid_s3], s3_hi[valid_s3],
            color=PALETTE["light_orange"], alpha=0.38,
            label=r"Cor. 3.2 $[\lambda_{\min}, \lambda_{\max}]$",
        )
        ax.plot(deltas_dense[valid_s3], s3_hi[valid_s3], color=PALETTE["orange"], lw=0.9, ls="--")
    # Always draw lambda_min across the whole Delta range so Cor 3.2 lower bound stays visible
    ax.plot(
        deltas_dense, s3_lo, color=PALETTE["orange"], lw=1.1, ls="--",
        label=r"Cor. 3.2 $\lambda_{\min}$" if np.sum(valid_s3) < 2 else None,
    )

    ax.fill_between(
        deltas_dense, s4_lo, s4_hi,
        color=PALETTE["light_blue"], alpha=0.60,
        label=r"Cor. 4.2 $[\lambda_0^-, \lambda_0^+]$",
    )
    ax.plot(deltas_dense, s4_lo, color=PALETTE["blue"], lw=0.9, ls="-", alpha=0.75)
    ax.plot(deltas_dense, s4_hi, color=PALETTE["blue"], lw=0.9, ls="-", alpha=0.75)


def render_fig2_second_order_contraction(results_dir: Path, figures_dir: Path) -> Path | None:
    """Figure 5.2: Contraction from O(Delta) (Cor 3.2) to O(Delta^2) (Cor 4.2) in 3 panels."""
    path = results_dir / "exp2_second_order_contraction.npz"
    if not path.exists():
        return None
    data = np.load(path)
    apply_paper_style()

    deltas = data["deltas"]
    deltas_dense = data["deltas_dense"]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.9))

    # --- Panel (a): Matched dimension ratio t_bar = 1/2 ---
    ax = axes[0]
    t_half = 0.5
    _plot_cor32_cor42_bands(
        ax,
        deltas_dense,
        data["s3_lmin_half_dense"],
        data["s3_lmax_half_dense"],
        data["s4_l0m_half_dense"],
        data["s4_l0p_half_dense"],
        scale=1.0,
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
            fmt=mk + "-", color=col, ms=4.2, lw=1.3, capsize=2.2, label=lbl,
        )
    ax.set_title(r"(a) Matched ratio $\bar{t} = 1/2$")
    ax.set_xlabel(r"Noise-to-reach ratio $\Delta = R / \tau^{\mathcal{M}}$")
    ax.set_ylabel(r"Normalized error $\|\hat{p} - p^*\| / R$")
    ax.set_ylim(0.45, 1.03)
    ax.legend(loc="lower left", fontsize=7.2, ncol=2, framealpha=0.88)

    # --- Panel (b): Stiefel manifold alone (its own exact t_bar) ---
    ax = axes[1]
    tb_st = float(data["stiefel_hi_tbar"])
    m_st, p_st = int(data["stiefel_hi_m"]), int(data["stiefel_hi_p"])
    _plot_cor32_cor42_bands(
        ax,
        deltas_dense,
        data["stiefel_hi_s3_lmin_dense"],
        data["stiefel_hi_s3_lmax_dense"],
        data["stiefel_hi_s4_l0m_dense"],
        data["stiefel_hi_s4_l0p_dense"],
        scale=np.sqrt(tb_st),
    )
    ax.axhline(1.0, color=PALETTE["slate"], ls=":", lw=1.2, label=r"Linear rate $1$")
    q50 = data["stiefel_hi_q50"] / np.sqrt(tb_st)
    q05 = data["stiefel_hi_q05"] / np.sqrt(tb_st)
    q95 = data["stiefel_hi_q95"] / np.sqrt(tb_st)
    ax.errorbar(
        deltas, q50, yerr=[q50 - q05, q95 - q50],
        fmt="o-", color=PALETTE["blue"], ms=4.5, lw=1.5, capsize=2.5,
        label=rf"$\mathrm{{St}}({m_st},{p_st})$ $[q_{{0.05}}, q_{{0.50}}, q_{{0.95}}]$",
    )
    ax.set_title(rf"(b) Stiefel $\mathrm{{St}}({m_st},{p_st})$ ($\bar{{t}}={tb_st:.3f}$)")
    ax.set_xlabel(r"Noise-to-reach ratio $\Delta = R / \tau^{\mathcal{M}}$")
    ax.set_ylabel(r"Rescaled error $\|\hat{p} - p^*\| / (R\sqrt{\bar{t}})$")
    ax.set_ylim(0.62, 1.15)
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.88)

    # --- Panel (c): Grassmannian manifold alone (its own exact t_bar) ---
    ax = axes[2]
    tb_gr = float(data["grass_hi_tbar"])
    m_gr, p_gr = int(data["grass_hi_m"]), int(data["grass_hi_p"])
    _plot_cor32_cor42_bands(
        ax,
        deltas_dense,
        data["grass_hi_s3_lmin_dense"],
        data["grass_hi_s3_lmax_dense"],
        data["grass_hi_s4_l0m_dense"],
        data["grass_hi_s4_l0p_dense"],
        scale=np.sqrt(tb_gr),
    )
    ax.axhline(1.0, color=PALETTE["slate"], ls=":", lw=1.2, label=r"Linear rate $1$")
    q50 = data["grass_hi_q50"] / np.sqrt(tb_gr)
    q05 = data["grass_hi_q05"] / np.sqrt(tb_gr)
    q95 = data["grass_hi_q95"] / np.sqrt(tb_gr)
    ax.errorbar(
        deltas, q50, yerr=[q50 - q05, q95 - q50],
        fmt="D-", color=PALETTE["orange"], ms=4.5, lw=1.5, capsize=2.5,
        label=rf"$\mathrm{{Gr}}({m_gr},{p_gr})$ $[q_{{0.05}}, q_{{0.50}}, q_{{0.95}}]$",
    )
    ax.set_title(rf"(c) Grassmann $\mathrm{{Gr}}({m_gr},{p_gr})$ ($\bar{{t}}={tb_gr:.3f}$)")
    ax.set_xlabel(r"Noise-to-reach ratio $\Delta = R / \tau^{\mathcal{M}}$")
    ax.set_ylabel(r"Rescaled error $\|\hat{p} - p^*\| / (R\sqrt{\bar{t}})$")
    ax.set_ylim(0.55, 1.52)
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.88)

    fig.tight_layout()
    out = figures_dir / "fig5_2_second_order_contraction.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def render_fig3_dimensional_convergence(results_dir: Path, figures_dir: Path) -> Path | None:
    """Figure 5.3: Convergence rate of empirical [q05, q95] funnels as N grows at fixed Delta."""
    path = results_dir / "exp2b_dimensional_convergence.npz"
    if not path.exists():
        return None
    data = np.load(path)
    apply_paper_style()

    deltas = data["deltas"]
    Ns = data["Ns"].astype(np.float64)
    flat_q05 = data["flat_q05"]
    flat_q95 = data["flat_q95"]
    t_sqrt = np.sqrt(0.5)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))

    panel_titles = [
        rf"(a) Small curvature ($\Delta = {float(deltas[0]):.2f}$, $\bar{{t}} = 1/2$)",
        rf"(b) Moderate curvature ($\Delta = {float(deltas[1]):.2f}$, $\bar{{t}} = 1/2$)",
    ]

    for d_idx, (ax, title) in enumerate(zip(axes, panel_titles)):
        lmin = float(data[f"d{d_idx}_s3_lmin"])
        lmax = float(data[f"d{d_idx}_s3_lmax"])
        l0m = float(data[f"d{d_idx}_s4_l0m"])
        l0p = float(data[f"d{d_idx}_s4_l0p"])

        # Horizontal asymptotic bands
        if np.isfinite(lmax):
            ax.axhspan(
                lmin, lmax, color=PALETTE["light_orange"], alpha=0.28,
                label=r"Cor. 3.2 $[\lambda_{\min}, \lambda_{\max}]$",
            )
            ax.axhline(lmax, color=PALETTE["orange"], lw=0.9, ls="--")
        ax.axhline(
            lmin, color=PALETTE["orange"], lw=1.0, ls="--",
            label=r"Cor. 3.2 $\lambda_{\min}$" if not np.isfinite(lmax) else None,
        )

        ax.axhspan(
            l0m, l0p, color=PALETTE["light_blue"], alpha=0.55,
            label=r"Cor. 4.2 $[\lambda_0^-, \lambda_0^+]$",
        )
        ax.axhline(l0m, color=PALETTE["blue"], lw=1.0, ls="-", alpha=0.8)
        ax.axhline(l0p, color=PALETTE["blue"], lw=1.0, ls="-", alpha=0.8)
        ax.axhline(t_sqrt, color=PALETTE["slate"], lw=1.1, ls=":", label=r"Flat rate $\sqrt{1/2}$")

        # Theoretical O(N^{-1/2}) flat-subspace Beta 5%-95% funnel around sqrt(1/2)
        ax.plot(
            Ns, flat_q05, color=PALETTE["slate"], lw=1.0, ls="-.", alpha=0.75,
            label=r"Flat Beta 5–95% ($O(N^{-1/2})$)",
        )
        ax.plot(Ns, flat_q95, color=PALETTE["slate"], lw=1.0, ls="-.", alpha=0.75)

        # Empirical Sphere & Clifford torus funnels (slightly jittered horizontally on log scale for clarity)
        for fam, lbl, col, mk, mult in [
            ("sphere", "Sphere $[q_{0.05}, q_{0.50}, q_{0.95}]$", PALETTE["blue"], "o", 0.96),
            ("torus", "Clifford torus $[q_{0.05}, q_{0.50}, q_{0.95}]$", PALETTE["green"], "s", 1.04),
        ]:
            q05 = data[f"{fam}_d{d_idx}_q05"]
            q50 = data[f"{fam}_d{d_idx}_q50"]
            q95 = data[f"{fam}_d{d_idx}_q95"]
            ax.errorbar(
                Ns * mult, q50, yerr=[q50 - q05, q95 - q50],
                fmt=mk + "-", color=col, ms=4.5, lw=1.4, capsize=2.8, label=lbl,
            )

        ax.set_xscale("log")
        ax.set_xticks(Ns)
        ax.set_xticklabels([str(int(n)) for n in Ns])
        ax.minorticks_off()
        ax.set_title(title)
        ax.set_xlabel(r"Ambient dimension $N$ (log scale, $D = N/2$)")
        ax.set_ylabel(r"Normalized error $\|\hat{p} - p^*\| / R$")
        ax.legend(loc="lower right", fontsize=7.6, framealpha=0.90)

    fig.tight_layout()
    out = figures_dir / "fig5_3_dimensional_convergence.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def render_fig4_equal_energy_snr(results_dir: Path, figures_dir: Path) -> Path | None:
    """Figure 5.4: Equal-energy (||p*|| = 1, matched SNR) comparison across manifolds."""
    path = results_dir / "exp3_equal_energy_snr.npz"
    if not path.exists():
        return None
    data = np.load(path)
    apply_paper_style()

    snr_db = data["snr_db"]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))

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

    out = figures_dir / "fig5_4_equal_energy_snr.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def render_fig5_beyond_reach(results_dir: Path, figures_dir: Path) -> Path | None:
    """Figure 5.5: Intermediate regime (Prop 4.9) & spectral frontier R >> tau^M."""
    p4a = results_dir / "exp4a_intermediate_regime.npz"
    p4b = results_dir / "exp4b_spectral_frontier.npz"
    if not (p4a.exists() and p4b.exists()):
        return None
    d4a = np.load(p4a)
    d4b = np.load(p4b)
    apply_paper_style()

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.8))

    # Panel (a): Intermediate regime Delta in (0, sqrt(2)) on Sphere & Clifford torus
    ax = axes[0]
    deltas_a = d4a["deltas"]
    deltas_d = d4a["deltas_dense"] if "deltas_dense" in d4a else deltas_a
    l0m_d = d4a["l0_minus_dense"] if "l0_minus_dense" in d4a else d4a["l0_minus"]
    l0p_d = d4a["l0_plus_dense"] if "l0_plus_dense" in d4a else d4a["l0_plus"]

    ax.fill_between(
        deltas_d, l0m_d, l0p_d,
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
    ax.set_title(r"(a) Intermediate regime ($\bar{t} = 1/2$)")
    ax.set_xlabel(r"$\Delta = R / \tau^{\mathcal{M}}$")
    ax.set_ylabel(r"Normalized error $\|\hat{p} - p^*\| / R$")
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel (b): Stiefel R >> tau^M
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
    ax.set_title(r"(b) Stiefel: survival at $R \gg \tau^{\mathcal{M}} = 1$")
    ax.set_xlabel(r"$\Delta = R / \tau^{\mathcal{M}}$ (log scale)")
    ax.set_ylabel(r"Rescaled error $\|\hat{p} - p^*\| / (R\sqrt{\bar{t}})$")
    ax.legend(loc="lower left", fontsize=8)

    # Panel (c): Grassmannian R >> tau^M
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
    ax.set_title(r"(c) Grassmannian: survival at $R \gg \tau^{\mathcal{M}} = 1/\sqrt{2}$")
    ax.set_xlabel(r"$\Delta = R / \tau^{\mathcal{M}}$ (log scale)")
    ax.set_ylabel(r"Rescaled error $\|\hat{p} - p^*\| / (R\sqrt{\bar{t}})$")
    ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    out = figures_dir / "fig5_5_beyond_reach_spectral.pdf"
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
        render_fig3_dimensional_convergence,
        render_fig4_equal_energy_snr,
        render_fig5_beyond_reach,
    ):
        p = fn(results_dir, figures_dir)
        if p is not None:
            generated.append(p)
    return generated
