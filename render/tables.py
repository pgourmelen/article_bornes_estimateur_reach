"""Generate LaTeX booktabs summary tables from saved results/*.npz."""

from __future__ import annotations

from pathlib import Path
import numpy as np


def render_table_quantiles(results_dir: Path, tables_dir: Path) -> Path | None:
    """Generate LaTeX table comparing empirical [q05, q50, q95] vs Cor 3.2 and Cor 4.2."""
    path = results_dir / "exp2_second_order_contraction.npz"
    if not path.exists():
        return None
    data = np.load(path)
    deltas = data["deltas"]
    idx = int(np.argmin(np.abs(deltas - 0.5)))
    delta_val = float(deltas[idx])

    m_st, p_st = int(data["stiefel_hi_m"]), int(data["stiefel_hi_p"])
    m_gr, p_gr = int(data["grass_hi_m"]), int(data["grass_hi_p"])
    N_sp, D_sp = int(data["sphere_hi_N"]), int(data["sphere_hi_D"])
    D_t = int(data["torus_hi_D"])

    rows = [
        (
            rf"Sphere $\mathcal{{S}}^{{{D_sp}}} \subset \mathbb{{R}}^{{{N_sp}}}$",
            "sphere_hi",
            0.5,
            data["s3_lmin_half"][idx],
            data["s3_lmax_half"][idx],
            data["s4_l0m_half"][idx],
            data["s4_l0p_half"][idx],
        ),
        (
            rf"Clifford torus $(\mathcal{{S}}^1)^{{{D_t}}}$",
            "torus_hi",
            0.5,
            data["s3_lmin_half"][idx],
            data["s3_lmax_half"][idx],
            data["s4_l0m_half"][idx],
            data["s4_l0p_half"][idx],
        ),
        (
            r"Ellipsoid (major pole)",
            "ellip_major",
            0.5,
            data["s3_lmin_half"][idx],
            data["s3_lmax_half"][idx],
            data["s4_l0m_half"][idx],
            data["s4_l0p_half"][idx],
        ),
        (
            r"Ellipsoid (minor pole)",
            "ellip_minor",
            0.5,
            data["s3_lmin_half"][idx],
            data["s3_lmax_half"][idx],
            data["s4_l0m_half"][idx],
            data["s4_l0p_half"][idx],
        ),
        (
            rf"Stiefel $\mathrm{{St}}({m_st},{p_st})$",
            "stiefel_hi",
            float(data["stiefel_hi_tbar"]),
            data["stiefel_hi_s3_lmin"][idx],
            data["stiefel_hi_s3_lmax"][idx],
            data["stiefel_hi_s4_l0m"][idx],
            data["stiefel_hi_s4_l0p"][idx],
        ),
        (
            rf"Grassmann $\mathrm{{Gr}}({m_gr},{p_gr})$",
            "grass_hi",
            float(data["grass_hi_tbar"]),
            data["grass_hi_s3_lmin"][idx],
            data["grass_hi_s3_lmax"][idx],
            data["grass_hi_s4_l0m"][idx],
            data["grass_hi_s4_l0p"][idx],
        ),
    ]

    caption = (
        r"\caption{Empirical quantiles $[q_{0.05}, q_{0.50}, q_{0.95}]$ of "
        r"$\|\hat{p} - \pvrai\| / R$ at $\Delta = "
        f"{delta_val:.2f}"
        r"$ compared against Corollary~\ref{prop:assumption1_asymptotic} "
        r"($[\lambda_{\min}, \lambda_{\max}]$) and "
        r"Corollary~\ref{cor:second_order_localization} ($[\lambda_0^-, \lambda_0^+]$).}"
    )

    lines = [
        r"\begin{table}[ht!]",
        r"\centering",
        caption,
        r"\label{tab:sec5_numerical_validation}",
        r"\small",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Manifold & $\sqrt{\bar{t}}$ & Cor.~\ref{prop:assumption1_asymptotic} $[\lambda_{\min}, \lambda_{\max}]$ & Cor.~\ref{cor:second_order_localization} $[\lambda_0^-, \lambda_0^+]$ & Empirical $[q_{0.05},\, q_{0.50},\, q_{0.95}]$ \\",
        r"\midrule",
    ]

    for label, key, tb, s3l, s3h, s4l, s4h in rows:
        q05 = float(data[f"{key}_q05"][idx])
        q50 = float(data[f"{key}_q50"][idx])
        q95 = float(data[f"{key}_q95"][idx])
        s3_str = f"$[{s3l:.4f}, {s3h:.4f}]$" if np.isfinite(s3h) else f"$[{s3l:.4f}, \\text{{---}}]$"
        lines.append(
            f"{label} & ${np.sqrt(tb):.4f}$ & {s3_str} & $[{s4l:.4f}, {s4h:.4f}]$ & $[{q05:.4f}, {q50:.4f}, {q95:.4f}]$ \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    tables_dir.mkdir(parents=True, exist_ok=True)
    out = tables_dir / "tab5_numerical_validation.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
