"""Editorial Matplotlib figures for the Bayesian college admissions study.

Uses a restrained paper-and-ink palette (warm off-white canvas, deep slate ink,
cobalt/ochre/rust/sage accents) with direct data labels and zero rainbow scales.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from college_odds.data.schemas import SchoolRegistryEntry
from college_odds.inference.evaluator import (
    ApplicantProfile,
    evaluate_school,
)

PALETTE: dict[str, str] = {
    "paper": "#FAF9F6",
    "card": "#FFFFFF",
    "ink": "#18202C",
    "muted": "#5B6678",
    "grid": "#E2E0D8",
    "border": "#CBC8BE",
    "slate": "#475569",
    "slate_light": "#CBD5E1",
    "cobalt": "#1D4ED8",
    "cobalt_soft": "#DBEAFE",
    "ochre": "#B45309",
    "ochre_soft": "#FEF3C7",
    "rust": "#B91C1C",
    "rust_soft": "#FEE2E2",
    "sage": "#15803D",
    "sage_soft": "#DCFCE7",
    "plum": "#6D28D9",
}

_CYCLE_ORDER = ["2023-24", "2024-25", "2025-26"]
_POLICY_COLORS = {
    "required": "#1D4ED8",
    "optional": "#B45309",
    "flexible": "#7C3AED",
    "blind": "#15803D",
}
_POLICY_SHORT = {
    "required": "REQ",
    "optional": "OPT",
    "flexible": "FLEX",
    "blind": "BLIND",
}
_BASIS_COLORS = {
    "unweighted_4.0": "#15803D",
    "truncated_4.0": "#B45309",
    "weighted_recalculated": "#1D4ED8",
    "unknown": "#E2E0D8",
}
_BASIS_LABELS = {
    "unweighted_4.0": "Unwt 4.0",
    "truncated_4.0": "Trunc 4.0",
    "weighted_recalculated": "Wtd Recalc",
    "unknown": "Unknown/Masked",
}


def apply_editorial_style() -> None:
    """Apply consistent warm-paper editorial typography and axes styling."""
    mpl.rcParams.update(
        {
            "figure.facecolor": PALETTE["paper"],
            "axes.facecolor": PALETTE["card"],
            "savefig.facecolor": PALETTE["paper"],
            "savefig.dpi": 150,
            "figure.dpi": 150,
            "text.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "axes.edgecolor": PALETTE["border"],
            "axes.linewidth": 0.8,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.labelsize": 9.5,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.65,
            "grid.alpha": 0.9,
            "font.family": "DejaVu Sans",
            "legend.frameon": True,
            "legend.facecolor": PALETTE["card"],
            "legend.edgecolor": PALETTE["grid"],
            "legend.fontsize": 8.2,
        }
    )


def _registry_name_map(
    school_cycles_df: pd.DataFrame,
    registry: Sequence[SchoolRegistryEntry | Mapping[str, Any]] | None = None,
) -> tuple[list[str], dict[str, str]]:
    slugs: list[str] = []
    names: dict[str, str] = {}
    if registry is not None:
        for entry in registry:
            if isinstance(entry, Mapping):
                s = str(entry["slug"])
                n = str(entry.get("name", s))
            else:
                s = str(entry.slug)
                n = str(entry.name)
            if s not in names:
                slugs.append(s)
                names[s] = n
    present = set(school_cycles_df["slug"].astype(str).unique())
    if slugs:
        ordered = [s for s in slugs if s in present]
    else:
        ordered = sorted(present)
    for _, row in school_cycles_df[["slug", "name"]].drop_duplicates("slug").iterrows():
        names.setdefault(str(row["slug"]), str(row["name"]))
    # Shorten long institutional names cleanly for tight axis labels
    short_overrides = {
        "Massachusetts Institute of Technology": "MIT",
        "University of California, Berkeley": "UC Berkeley",
        "University of California, Los Angeles": "UCLA",
        "University of California, San Diego": "UC San Diego",
        "University of Michigan-Ann Arbor": "UMich",
        "University of Virginia": "UVA",
        "Georgia Institute of Technology": "Georgia Tech",
        "New York University": "NYU",
        "Dartmouth College": "Dartmouth",
        "Brown University": "Brown",
        "Georgetown University": "Georgetown",
        "Stanford University": "Stanford",
        "Columbia University": "Columbia",
        "Cornell University": "Cornell",
        "Williams College": "Williams",
    }
    short_names = {s: short_overrides.get(names[s], names[s]) for s in ordered}
    return ordered, short_names


def _is_present(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return bool(pd.notna(val))
    except (TypeError, ValueError):
        return False


def plot_missingness_and_gpa_basis(
    school_cycles_df: pd.DataFrame,
    registry: Sequence[SchoolRegistryEntry | Mapping[str, Any]] | None = None,
) -> plt.Figure:
    """Plot 15-school x 3-cycle CDS reporting coverage, C11 gpa_basis, and source tier."""
    apply_editorial_style()
    slugs, short_names = _registry_name_map(school_cycles_df, registry)
    cycles = [c for c in _CYCLE_ORDER if c in set(school_cycles_df["cycle_year"].astype(str))]
    n_s = len(slugs)
    lookup = {
        (str(r["slug"]), str(r["cycle_year"])): r
        for _, r in school_cycles_df.iterrows()
    }

    fields = [
        ("Total C1", "applied"),
        ("ED", "ed_applied"),
        ("EA", "ea_applied"),
        ("Residency", "residency_in_state_admitted"),
        ("SAT 25/75", "sat_p25"),
        ("SAT 50", "sat_p50"),
        ("% Sub", "pct_submitting_sat"),
        ("C11 GPA", "gpa_basis"),
    ]
    n_cols = len(cycles) * len(fields)

    fig, (ax_main, ax_src) = plt.subplots(
        1,
        2,
        figsize=(13.6, 6.8),
        gridspec_kw={"width_ratios": [10.5, 1.85], "wspace": 0.08},
        sharey=True,
    )
    ax_main.grid(False)
    ax_src.grid(False)

    # Cell states: observed=sage, masked/blind=ochre/slate, unreported=rust_soft, n/a=paper
    for r_idx, slug in enumerate(slugs):
        y = n_s - 1 - r_idx
        for c_i, cy in enumerate(cycles):
            row = lookup.get((slug, cy))
            for f_i, (_, col_key) in enumerate(fields):
                x = c_i * len(fields) + f_i
                facecolor = PALETTE["paper"]
                text = ""
                textcolor = PALETTE["ink"]
                if row is not None:
                    if col_key == "applied":
                        ok = _is_present(row["applied"]) and _is_present(row["admitted"])
                        facecolor = "#BFE3CC" if ok else PALETTE["rust_soft"]
                        text = "✓" if ok else "–"
                    elif col_key == "ed_applied":
                        if not bool(row["offers_ed"]):
                            facecolor = "#EFECE6"
                            text = "n/a"
                            textcolor = "#94A3B8"
                        elif _is_present(row["ed_applied"]) and _is_present(row["ed_admitted"]):
                            facecolor = "#BFE3CC"
                            text = "✓"
                        else:
                            facecolor = PALETTE["rust_soft"]
                            text = "–"
                    elif col_key == "ea_applied":
                        status = str(row["ea_reporting_status"])
                        if status == "not_offered":
                            facecolor = "#EFECE6"
                            text = "n/a"
                            textcolor = "#94A3B8"
                        elif status == "reported":
                            facecolor = "#BFE3CC"
                            text = "✓"
                        else:
                            facecolor = PALETTE["ochre_soft"]
                            text = "pool"
                            textcolor = PALETTE["ochre"]
                    elif col_key == "residency_in_state_admitted":
                        if str(row["control"]) != "public":
                            if _is_present(row["residency_in_state_admitted"]):
                                facecolor = "#E0E7FF"
                                text = "obs"
                                textcolor = "#3730A3"
                            else:
                                facecolor = "#EFECE6"
                                text = "n/a"
                                textcolor = "#94A3B8"
                        else:
                            ok = (
                                _is_present(row["residency_in_state_applied"])
                                and _is_present(row["residency_in_state_admitted"])
                            )
                            facecolor = "#BFE3CC" if ok else PALETTE["rust_soft"]
                            text = "✓" if ok else "–"
                    elif col_key in ("sat_p25", "sat_p50", "pct_submitting_sat"):
                        if str(row["test_policy"]) == "blind":
                            facecolor = "#DCE3EC"
                            text = "BLD"
                            textcolor = PALETTE["slate"]
                        elif col_key == "pct_submitting_sat":
                            ok_both = _is_present(row["pct_submitting_sat"]) and _is_present(
                                row["pct_submitting_act"]
                            )
                            ok_one = _is_present(row["pct_submitting_sat"]) or _is_present(
                                row["pct_submitting_act"]
                            )
                            if ok_both:
                                facecolor = "#BFE3CC"
                                text = "✓"
                            elif ok_one:
                                facecolor = PALETTE["ochre_soft"]
                                text = "1/2"
                                textcolor = PALETTE["ochre"]
                            else:
                                facecolor = PALETTE["rust_soft"]
                                text = "–"
                        else:
                            ok = _is_present(row[col_key])
                            facecolor = "#BFE3CC" if ok else PALETTE["rust_soft"]
                            text = "✓" if ok else "–"
                    elif col_key == "gpa_basis":
                        basis = str(row["gpa_basis"])
                        masked = bool(row["c11_masked"])
                        if masked or basis == "unknown":
                            facecolor = "#E6E4DD"
                            text = "MSK"
                            textcolor = "#64748B"
                        elif basis == "unweighted_4.0":
                            facecolor = "#BFE3CC"
                            text = "UNW"
                            textcolor = PALETTE["sage"]
                        elif basis == "truncated_4.0":
                            facecolor = PALETTE["ochre_soft"]
                            text = "TRN"
                            textcolor = PALETTE["ochre"]
                        else:
                            facecolor = PALETTE["cobalt_soft"]
                            text = "WTD"
                            textcolor = PALETTE["cobalt"]

                rect = mpatches.Rectangle(
                    (x - 0.48, y - 0.42),
                    0.96,
                    0.84,
                    facecolor=facecolor,
                    edgecolor=PALETTE["paper"],
                    linewidth=0.8,
                )
                ax_main.add_patch(rect)
                ax_main.text(
                    x,
                    y,
                    text,
                    ha="center",
                    va="center",
                    fontsize=6.3 if len(text) >= 3 else 7.2,
                    fontweight="bold" if text in ("MSK", "UNW", "TRN", "WTD", "1/2") else "normal",
                    color=textcolor,
                )

        # Source provenance strip across the 3 cycles
        for c_i, cy in enumerate(cycles):
            row = lookup.get((slug, cy))
            stype = str(row["source_type"]) if row is not None else ""
            if stype in ("official_cds_pdf", "official_cds_xlsx", "official_cds_html"):
                scolor, slbl = PALETTE["sage"], "P"
            elif stype == "official_admissions_profile_html":
                scolor, slbl = PALETTE["cobalt"], "A"
            elif stype == "official_cds_portal_summary":
                scolor, slbl = PALETTE["ochre"], "T"
            else:
                scolor, slbl = PALETTE["rust"], "S"
            rect = mpatches.Rectangle(
                (c_i - 0.46, y - 0.40),
                0.92,
                0.80,
                facecolor=scolor,
                alpha=0.18,
                edgecolor=scolor,
                linewidth=0.7,
            )
            ax_src.add_patch(rect)
            ax_src.text(c_i, y, slbl, ha="center", va="center", fontsize=7.0, fontweight="bold", color=scolor)

    # Thick dividers between cycles
    for c_i in range(1, len(cycles)):
        ax_main.axvline(c_i * len(fields) - 0.5, color=PALETTE["ink"], linewidth=1.2, alpha=0.65)

    for c_i, cy in enumerate(cycles):
        cx = c_i * len(fields) + (len(fields) - 1) / 2.0
        ax_main.text(
            cx,
            n_s - 0.12,
            cy,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=PALETTE["ink"],
        )

    ax_main.set_xlim(-0.55, n_cols - 0.45)
    ax_main.set_ylim(-0.6, n_s + 0.45)
    ax_main.set_yticks([n_s - 1 - i for i in range(n_s)])
    ax_main.set_yticklabels([short_names[s] for s in slugs], fontsize=8.8, fontweight="medium", color=PALETTE["ink"])
    xticks = list(range(n_cols))
    xlabels = [lbl for _ in cycles for lbl, _ in fields]
    ax_main.set_xticks(xticks)
    ax_main.set_xticklabels(xlabels, rotation=42, ha="right", fontsize=7.3)
    ax_main.tick_params(axis="x", length=0)
    ax_main.tick_params(axis="y", length=0)
    for sp in ("top", "right", "bottom", "left"):
        ax_main.spines[sp].set_visible(False)

    ax_src.set_xlim(-0.55, len(cycles) - 0.45)
    ax_src.set_xticks(range(len(cycles)))
    ax_src.set_xticklabels([c[-2:] for c in cycles], fontsize=8.0)
    ax_src.set_title("Source Tier", fontsize=9.2, fontweight="bold", pad=12)
    ax_src.tick_params(axis="both", length=0)
    for sp in ("top", "right", "bottom", "left"):
        ax_src.spines[sp].set_visible(False)

    fig.suptitle(
        "CDS Data Availability, C11 GPA Basis, and Source Verification Tier (15 Schools × 3 Cycles)",
        fontsize=12.5,
        fontweight="bold",
        x=0.04,
        y=0.985,
        ha="left",
    )
    legend_handles = [
        mpatches.Patch(facecolor="#BFE3CC", edgecolor=PALETTE["border"], label="Observed / Unwt 4.0 (UNW)"),
        mpatches.Patch(facecolor=PALETTE["ochre_soft"], edgecolor=PALETTE["border"], label="Pooled EA / Trunc 4.0 (TRN) / 1-of-2 sub%"),
        mpatches.Patch(facecolor=PALETTE["cobalt_soft"], edgecolor=PALETTE["border"], label="Weighted Recalc C11 (WTD)"),
        mpatches.Patch(facecolor="#E6E4DD", edgecolor=PALETTE["border"], label="Masked / Unknown C11 (MSK)"),
        mpatches.Patch(facecolor=PALETTE["rust_soft"], edgecolor=PALETTE["border"], label="Missing / Unreported (–)"),
        mpatches.Patch(facecolor="#DCE3EC", edgecolor=PALETTE["border"], label="Test-Blind (BLD)"),
        mpatches.Patch(facecolor="#EFECE6", edgecolor=PALETTE["border"], label="Not offered / N/A"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.48, 0.055),
        frameon=True,
        fontsize=7.6,
    )
    fig.text(
        0.50,
        0.014,
        "Source Tier:  P = Primary CDS PDF/XLSX/HTML   ·   A = Admissions Profile HTML   ·   T = Tableau Summary   ·   S = Search Excerpt (HTTP 403/202)",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=PALETTE["muted"],
    )
    fig.subplots_adjust(left=0.105, right=0.965, top=0.90, bottom=0.205)
    return fig


def plot_test_policy_timeline(
    school_cycles_df: pd.DataFrame,
    registry: Sequence[SchoolRegistryEntry | Mapping[str, Any]],
) -> plt.Figure:
    """Plot testing policy transitions from 2023-24 through announced 2026-27."""
    apply_editorial_style()
    slugs, short_names = _registry_name_map(school_cycles_df, registry)
    reg_map: dict[str, str] = {}
    for entry in registry:
        if isinstance(entry, Mapping):
            reg_map[str(entry["slug"])] = str(entry.get("announced_2026_27_test_policy", "optional"))
        else:
            reg_map[str(entry.slug)] = str(entry.announced_2026_27_test_policy)

    cycles = ["2023-24", "2024-25", "2025-26", "2026-27\n(announced)"]
    lookup = {
        (str(r["slug"]), str(r["cycle_year"])): str(r["test_policy"])
        for _, r in school_cycles_df.iterrows()
    }

    fig, ax = plt.subplots(figsize=(10.2, 6.1))
    ax.grid(False)
    n_s = len(slugs)

    for r_idx, slug in enumerate(slugs):
        y = n_s - 1 - r_idx
        row_policies = [
            lookup.get((slug, "2023-24"), "optional"),
            lookup.get((slug, "2024-25"), "optional"),
            lookup.get((slug, "2025-26"), "optional"),
            reg_map.get(slug, "optional"),
        ]
        changed = len(set(row_policies)) > 1
        if changed:
            ax.axhspan(y - 0.43, y + 0.43, color=PALETTE["ochre_soft"], alpha=0.35, zorder=0)

        for c_i, pol in enumerate(row_policies):
            color = _POLICY_COLORS.get(pol, PALETTE["slate"])
            edge = PALETTE["ink"] if changed and c_i > 0 and pol != row_policies[c_i - 1] else "none"
            lw = 1.6 if edge != "none" else 0.0
            box = mpatches.FancyBboxPatch(
                (c_i - 0.36, y - 0.28),
                0.72,
                0.56,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=color,
                edgecolor=edge,
                linewidth=lw,
                alpha=0.88 if c_i < 3 else 0.72,
                linestyle="--" if c_i == 3 and edge == "none" else "-",
                zorder=2,
            )
            ax.add_patch(box)
            ax.text(
                c_i,
                y,
                _POLICY_SHORT.get(pol, pol.upper()),
                ha="center",
                va="center",
                color="white",
                fontsize=7.6,
                fontweight="bold",
                zorder=3,
            )
            if c_i < 3 and row_policies[c_i + 1] != pol:
                ax.annotate(
                    "",
                    xy=(c_i + 0.62, y),
                    xytext=(c_i + 0.38, y),
                    arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.7},
                    zorder=4,
                )

        if changed:
            ax.text(
                3.48,
                y,
                "Policy shift",
                ha="left",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color=PALETTE["rust"],
            )

    ax.axvline(2.5, color=PALETTE["muted"], linestyle=":", linewidth=1.1, zorder=1)
    ax.set_xlim(-0.52, 4.15)
    ax.set_ylim(-0.65, n_s - 0.2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(cycles, fontsize=9.2, fontweight="bold", color=PALETTE["ink"])
    ax.set_yticks([n_s - 1 - i for i in range(n_s)])
    ax.set_yticklabels([short_names[s] for s in slugs], fontsize=9.0, color=PALETTE["ink"])
    ax.tick_params(axis="both", length=0)
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(False)

    ax.set_title(
        "Standardized Testing Policy Transitions Across Pilot Cohort (2023-24 to 2026-27 Announced)",
        loc="left",
        fontsize=12.0,
        pad=14,
    )
    fig.text(
        0.04,
        0.015,
        "4 policy-shifting schools highlighted (Dartmouth, Brown, Cornell, Stanford). Cornell 2025-26 coded 'flexible' (transitional); Stanford C7 updated for Fall 2026+.",
        fontsize=7.8,
        color=PALETTE["muted"],
    )
    handles = [
        mpatches.Patch(color=_POLICY_COLORS[k], label=lbl)
        for k, lbl in (
            ("required", "Required"),
            ("optional", "Optional"),
            ("flexible", "Flexible (transitional)"),
            ("blind", "Test-blind (UC)"),
        )
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.095), ncol=4, fontsize=8.2)
    fig.subplots_adjust(left=0.14, right=0.96, top=0.90, bottom=0.16)
    return fig


def plot_ppc_residuals(ppc_dict: Mapping[str, Any]) -> plt.Figure:
    """Plot CDS posterior predictive checks: admit rates, SAT quartiles, and worst residuals."""
    apply_editorial_style()
    raw_obs = ppc_dict["observations"]
    if isinstance(raw_obs, Mapping):
        obs = [entry for group in raw_obs.values() for entry in group]
    else:
        obs = list(raw_obs)
    metrics = ppc_dict["metrics"]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.0), gridspec_kw={"width_ratios": [1.05, 0.95, 1.20]})

    # Panel A: Observed vs predicted admit rates
    ax = axes[0]
    fam_styles = {
        "overall_admit_rate": ("Overall (n=45)", PALETTE["cobalt"], "o"),
        "ed_admit_rate": ("ED (n=18)", PALETTE["ochre"], "s"),
        "ea_admit_rate": ("EA (n=2)", PALETTE["plum"], "D"),
        "residency_in_state_admit_rate": ("In-state (n=11)", PALETTE["sage"], "^"),
        "residency_out_of_state_admit_rate": ("OOS (n=11)", "#0F766E", "v"),
        "residency_international_admit_rate": ("Intl (n=11)", PALETTE["rust"], "P"),
    }
    ax.plot([0, 0.58], [0, 0.58], color=PALETTE["ink"], linestyle="--", lw=0.9, alpha=0.55, zorder=1)
    for fam, (label, color, marker) in fam_styles.items():
        pts = [r for r in obs if r["family"] == fam]
        if not pts:
            continue
        x = np.array([r["observed"] for r in pts])
        y = np.array([r["q50"] for r in pts])
        yerr = np.vstack([y - np.array([r["q05"] for r in pts]), np.array([r["q95"] for r in pts]) - y])
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=0.9,
            markersize=4.5,
            alpha=0.82,
            label=label,
            zorder=3,
        )
    om = metrics["overall_admit_rate"]
    ax.text(
        0.03,
        0.95,
        f"Overall admit rate\nMAE = {om['mae']:.4f}\n90% cov = {om['coverage_90']:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": PALETTE["paper"], "edgecolor": PALETTE["border"]},
    )
    ax.set_xlabel("Observed CDS Admit Rate")
    ax.set_ylabel("Posterior Predictive Median (90% CrI)")
    ax.set_title("A. Admit-Rate Fit (Overall, Round & Residency)", loc="left")
    ax.legend(loc="lower right", fontsize=7.0, handletextpad=0.3)
    ax.set_xlim(0, 0.56)
    ax.set_ylim(0, 0.56)

    # Panel B: SAT quartile residuals (showing p75 ceiling bias)
    ax = axes[1]
    ax.axhline(0.0, color=PALETTE["ink"], linestyle="--", lw=0.9, alpha=0.6)
    q_meta = [
        ("sat_p25", "SAT p25", PALETTE["sage"]),
        ("sat_p50", "SAT p50", PALETTE["ochre"]),
        ("sat_p75", "SAT p75", PALETTE["rust"]),
    ]
    rng = np.random.default_rng(7)
    for pos, (fam, lbl, color) in enumerate(q_meta):
        pts = [r for r in obs if r["family"] == fam]
        res = np.array([r["residual"] for r in pts])
        jitter = rng.uniform(-0.18, 0.18, size=res.size)
        uncov = np.array([not r["covered_90"] for r in pts])
        ax.scatter(pos + jitter[~uncov], res[~uncov], s=26, color=color, alpha=0.72, edgecolor="white", lw=0.4)
        if np.any(uncov):
            ax.scatter(
                pos + jitter[uncov],
                res[uncov],
                s=34,
                color=color,
                marker="x",
                linewidths=1.4,
                label="Outside 90% CrI" if pos == 2 else None,
            )
        ax.hlines(np.mean(res), pos - 0.28, pos + 0.28, color=PALETTE["ink"], lw=2.0)
        fm = metrics[fam]
        ax.text(
            pos,
            -55,
            f"bias {fm['bias']:+.1f}\ncov90 {fm['coverage_90']:.2f}",
            ha="center",
            va="top",
            fontsize=7.3,
            color=color,
            fontweight="bold",
        )
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([lbl for _, lbl, _ in q_meta], fontweight="bold")
    ax.set_ylabel("Predicted Median − Observed (SAT pts)")
    ax.set_ylim(-70, 62)
    ax.set_title("B. SAT Quartile Residuals (Ceiling Bias at p75)", loc="left")
    ax.legend(loc="upper left", fontsize=7.2)

    # Panel C: Top 10 worst non-SAT residuals (highlighting C11 GPA bands)
    ax = axes[2]
    worst = list(ppc_dict.get("worst_residuals", []))[:10][::-1]
    short_map = {"uc-san-diego": "UCSD", "uc-berkeley": "UCB", "stanford": "Stanford", "ucla": "UCLA", "georgia-tech": "GaTech"}
    labels = [
        f"{short_map.get(r['school'], r['school'])} '{r['cycle'][-2:]} ({r['metric'].replace('c11:', '')})"
        for r in worst
    ]
    vals = [r["residual"] for r in worst]
    colors = [PALETTE["rust"] if not r["covered_90"] else PALETTE["slate"] for r in worst]
    y_pos = np.arange(len(worst))
    ax.barh(y_pos, vals, color=colors, height=0.66, alpha=0.88)
    ax.axvline(0.0, color=PALETTE["ink"], lw=0.9)
    for y, v in zip(y_pos, vals):
        offset = 0.008 if v >= 0 else -0.008
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, y, f"{v:+.3f}", va="center", ha=ha, fontsize=7.0, color=PALETTE["ink"])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.4)
    ax.set_xlim(-0.28, 0.25)
    ax.set_xlabel("Predicted Median − Observed Share/Rate")
    cm = metrics["c11_gpa_bands"]
    ax.set_title(f"C. Worst Residuals (C11 cov90={cm['coverage_90']:.3f})", loc="left")

    fig.suptitle(
        "Posterior Predictive Checks Against Observed CDS Marginals",
        fontsize=12.5,
        fontweight="bold",
        x=0.03,
        y=0.99,
        ha="left",
    )
    fig.subplots_adjust(left=0.055, right=0.98, top=0.84, bottom=0.14, wspace=0.52)
    return fig


def plot_uc_calibration(uc_val_dict: Mapping[str, Any]) -> plt.Figure:
    """Plot official UCOP marginal (residency='all') GPA-band admit rates vs model curves."""
    apply_editorial_style()
    rows = uc_val_dict["rows"]
    campuses = ["uc-berkeley", "ucla", "uc-san-diego"]
    titles = {"uc-berkeley": "UC Berkeley", "ucla": "UCLA", "uc-san-diego": "UC San Diego"}
    boost_styles = {
        0.2: (PALETTE["slate"], "--", "o"),
        0.3: (PALETTE["ochre"], "-.", "s"),
        0.4: (PALETTE["cobalt"], "-", "^"),
    }
    band_order = ["0.00-2.99", "3.00-3.29", "3.30-3.69", "3.70-3.99", "4.00-4.40"]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9), sharey=True)
    x_idx = np.arange(len(band_order))

    for ax, campus in zip(axes, campuses):
        # Use latest cycle (2025-26) for crisp readability; note all 3 cycles are evaluated in summary table
        sub = [r for r in rows if r["campus_slug"] == campus and r["cycle_year"] == "2025-26"]
        obs_by_band = {r["gpa_band"]: r["observed"] for r in sub if abs(r["rigor_boost"] - 0.4) < 1e-6}
        obs_y = [obs_by_band.get(b, np.nan) for b in band_order]

        for boost, (color, ls, marker) in boost_styles.items():
            b_map = {r["gpa_band"]: r for r in sub if abs(r["rigor_boost"] - boost) < 1e-6}
            y_med = np.array([b_map[b]["q50"] if b in b_map else np.nan for b in band_order])
            y_lo = np.array([b_map[b]["q05"] if b in b_map else np.nan for b in band_order])
            y_hi = np.array([b_map[b]["q95"] if b in b_map else np.nan for b in band_order])
            ax.plot(
                x_idx,
                y_med,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=5.0,
                lw=1.7,
                label=f"Model (+{boost:.2f} rigor)",
            )
            if abs(boost - 0.4) < 1e-6:
                ax.fill_between(x_idx, y_lo, y_hi, color=color, alpha=0.14, label="90% CrI (+0.40)")

        ax.plot(
            x_idx,
            obs_y,
            color=PALETTE["ink"],
            marker="D",
            markersize=6.2,
            lw=2.0,
            zorder=5,
            label="UCOP Observed (2025-26)",
        )

        if campus == "uc-san-diego" and "4.00-4.40" in obs_by_band:
            ucsd_40 = [r for r in sub if r["gpa_band"] == "4.00-4.40" and abs(r["rigor_boost"] - 0.4) < 1e-6][0]
            ax.annotate(
                f"Underpredicted\n{ucsd_40['residual']:+.3f}\n({ucsd_40['q50']:.2f} vs {ucsd_40['observed']:.2f})",
                xy=(4, ucsd_40["observed"]),
                xytext=(2.35, 0.415),
                fontsize=7.3,
                fontweight="bold",
                color=PALETTE["rust"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["rust"], "lw": 1.1},
                bbox={"boxstyle": "round,pad=0.25", "facecolor": PALETTE["rust_soft"], "edgecolor": PALETTE["rust"], "lw": 0.6},
            )

        ax.set_xticks(x_idx)
        ax.set_xticklabels(band_order, rotation=24, ha="right", fontsize=8.0)
        ax.set_title(titles[campus], loc="left")
        ax.set_ylim(-0.01, 0.50)

    axes[0].set_ylabel("Marginal Admit Rate (residency = 'all')")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.01), fontsize=8.0)
    fig.suptitle(
        "External UCOP Calibration: Weighted-Capped GPA Bands (2025-26 Shown; Unknown-Missing Excluded)",
        fontsize=12.0,
        fontweight="bold",
        x=0.04,
        y=0.985,
        ha="left",
    )
    fig.text(
        0.04,
        0.08,
        "Scope note: Official UCOP Froshdashboard exports publish marginal residency='all' tables (apps 4.7%–6.3% / admits 3.0%–8.4% below CDS on 8 complete campus-cycles; −12.0%/−5.8% UCSD 2023-24), NOT 2D residency × GPA cross-tabs.",
        fontsize=7.5,
        color=PALETTE["muted"],
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.21, wspace=0.10)
    return fig


def compute_oat_anchor_summaries(
    idata_by_config: Mapping[str, Mapping[str, np.ndarray]],
    oat_configs: Sequence[Mapping[str, Any]],
    school_meta: Sequence[dict[str, Any]],
    anchor_slugs: Sequence[str],
    profile: ApplicantProfile,
) -> list[dict[str, Any]]:
    """Evaluate baseline + 8 OAT sweep posterior summaries on an anchor applicant profile."""
    meta_idx = {str(m["slug"]): (i, m) for i, m in enumerate(school_meta)}
    rows: list[dict[str, Any]] = []
    for cfg in oat_configs:
        name = str(cfg["name"])
        if name not in idata_by_config:
            continue
        draws = idata_by_config[name]
        for slug in anchor_slugs:
            idx, meta = meta_idx[slug]
            summ = evaluate_school(draws, idx, meta, profile)
            rows.append(
                {
                    "config_name": name,
                    "label": str(cfg.get("label", name)),
                    "axis": str(cfg.get("axis", name)),
                    "slug": slug,
                    "school_name": summ.name,
                    "p_q05": summ.p_q05,
                    "p_q25": summ.p_q25,
                    "p_q50": summ.p_q50,
                    "p_q75": summ.p_q75,
                    "p_q95": summ.p_q95,
                }
            )
    return rows


def plot_oat_sensitivity(
    oat_summaries: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]],
    title: str = "One-at-a-Time Prior & Assumption Sensitivity (Anchor Applicant Profile)",
) -> plt.Figure:
    """Plot forest/whisker chart comparing baseline vs 8 OAT sweeps across anchor schools."""
    apply_editorial_style()
    if isinstance(oat_summaries, Mapping):
        records: list[Mapping[str, Any]] = []
        for slug, items in oat_summaries.items():
            for item in items:
                d = dict(item)
                d.setdefault("slug", slug)
                records.append(d)
    else:
        records = list(oat_summaries)

    slugs = list(dict.fromkeys(str(r["slug"]) for r in records))
    n_panels = len(slugs)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(max(4.0 * n_panels, 8.5), 5.2),
        sharey=True,
    )
    if n_panels == 1:
        axes = [axes]

    axis_colors = {
        "baseline": PALETTE["ink"],
        "rho_pool": PALETTE["cobalt"],
        "kappa1_prior_mean": PALETTE["ochre"],
        "tau_miss_scale": PALETTE["rust"],
        "yield_disp_scale": PALETTE["sage"],
    }

    first_order = list(dict.fromkeys(str(r["config_name"]) for r in records))
    for ax, slug in zip(axes, slugs):
        sub_map = {str(r["config_name"]): r for r in records if str(r["slug"]) == slug}
        base = sub_map.get("baseline")
        if base is not None:
            ax.axvspan(base["p_q05"], base["p_q95"], color=PALETTE["grid"], alpha=0.55, zorder=0)
            ax.axvline(base["p_q50"], color=PALETTE["ink"], linestyle="--", lw=1.0, alpha=0.7, zorder=1)

        labels = []
        for i, cname in enumerate(first_order):
            y = len(first_order) - 1 - i
            r = sub_map[cname]
            labels.append(str(r.get("label", cname)))
            color = axis_colors.get(str(r.get("axis", "")), PALETTE["slate"])
            ax.plot([r["p_q05"], r["p_q95"]], [y, y], color=color, lw=1.5, alpha=0.85, zorder=2)
            ax.plot([r["p_q25"], r["p_q75"]], [y, y], color=color, lw=4.2, alpha=0.92, zorder=3)
            ax.scatter([r["p_q50"]], [y], color="white", edgecolor=color, s=36, linewidths=1.7, zorder=4)
            ax.text(
                r["p_q95"] + 0.008,
                y,
                f"{100 * r['p_q50']:.1f}%",
                va="center",
                ha="left",
                fontsize=7.1,
                color=PALETTE["muted"],
            )

        ax.set_yticks([len(first_order) - 1 - i for i in range(len(first_order))])
        ax.set_yticklabels(labels, fontsize=8.3, color=PALETTE["ink"])
        ax.set_xlabel("Admit Probability (50% bar, 90% whisker)")
        xmax = max(r["p_q95"] for r in sub_map.values())
        ax.set_xlim(0.0, min(1.0, xmax * 1.24 + 0.03))
        pretty_slug = (
            slug.replace("-", " ")
            .title()
            .replace("Uc ", "UC ")
            .replace("Mit", "MIT")
            .replace("Nyu", "NYU")
            .replace("Uva", "UVA")
            .replace("Umich", "UMich")
        )
        ax.set_title(pretty_slug, loc="left", fontsize=10.5)

    fig.suptitle(title, fontsize=12.0, fontweight="bold", x=0.04, y=0.985, ha="left")
    fig.subplots_adjust(left=0.19, right=0.97, top=0.84, bottom=0.14, wspace=0.18)
    return fig


def plot_generative_dag() -> plt.Figure:
    """Draw a crisp editorial schematic DAG of the hierarchical admissions model."""
    apply_editorial_style()
    fig, ax = plt.subplots(figsize=(11.6, 5.2))
    ax.grid(False)
    ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        patch = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.25,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=PALETTE["ink"], zorder=3)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=7.0, color=PALETTE["muted"], zorder=3)

    def _arrow(p1: tuple[float, float], p2: tuple[float, float], color: str | None = None) -> None:
        ax.annotate(
            "",
            xy=p2,
            xytext=p1,
            arrowprops={"arrowstyle": "->,head_width=0.22,head_length=0.32", "color": color or PALETTE["slate"], "lw": 1.25},
            zorder=1,
        )

    # Column 1: Weakly informative hyperpriors & context
    _box(0.2, 3.65, 2.2, 0.95, "Scorecard & C7 Context", "ADM_RATE, SAT50 anchors\nC7 non-numeric holistic score", PALETTE["paper"], PALETTE["border"])
    _box(0.2, 2.20, 2.2, 1.05, "Hierarchical Priors", "α_s,0 + RW(σ_drift)\nβ_gpa, β_test (LogNormal)\nγ_ed, γ_ea, ρ_oos, ρ_intl", PALETTE["cobalt_soft"], PALETTE["cobalt"])
    _box(0.2, 0.70, 2.2, 1.10, "Submission & Omission", "κ₀, κ₁ (TruncatedNormal)\nμ_miss + τ_miss·δ_miss_raw\nσ_h (holistic residual SD)", PALETTE["ochre_soft"], PALETTE["ochre"])

    # Column 2: Applicant Pool Quadrature
    _box(3.35, 2.20, 2.45, 1.20, "Latent Pool Quadrature", "Bivariate Gauss-Hermite (K=11×11)\nρ_pool = 0.55  |  (z_gpa, z_test)\nμ_gpa, μ_test, σ_pool", "#EFECE6", PALETTE["slate"])
    _box(3.35, 0.65, 2.45, 1.10, "Strategic Policy Gate", "P(M=1|z_test)=σ(κ₀+κ₁(z−q_bench))\nblind: test_used=0\noptional/flex: miss_active=1", PALETTE["ochre_soft"], PALETTE["ochre"])

    # Column 3: Latent Index Probabilities
    _box(6.7, 2.00, 2.25, 1.45, "Probit Admit Model", "η_m1 = α+β_g·z_g+β_t·z_t+off\nη_m0 = α+β_g·z_g+β_t·μ_t\n+δ_miss+off\np = Φ(η / √(1+σ_h²))", PALETTE["sage_soft"], PALETTE["sage"])

    # Column 4: Observed CDS Likelihoods
    _box(9.65, 3.65, 1.95, 0.88, "Admit Counts (1×)", "BetaBinomial via Potential\n0.5× weight on dual-split\n(ED/EA/RD & Residency)", "#FFFFFF", PALETTE["cobalt"])
    _box(9.65, 2.48, 1.95, 0.88, "SAT 25/50/75 CDF", "Smooth kernel h_sat=0.09\nNormal(F_m1(q), yield_disp)\nMasked on test-blind", "#FFFFFF", PALETTE["cobalt"])
    _box(9.65, 1.32, 1.95, 0.88, "Submit Share (Bayes)", "P(M=1|A=1) exact rule\nBoth SAT & ACT req'd\nσ=0.08 (0.12 flex)", "#FFFFFF", PALETTE["ochre"])
    _box(9.65, 0.16, 1.95, 0.88, "C11 GPA Bands", "DirichletMultinomial\nh_gpa=0.22 + basis shifts\nMasked if basis unknown", "#FFFFFF", PALETTE["sage"])

    _arrow((1.3, 3.65), (1.3, 3.27))
    _arrow((2.42, 2.72), (3.33, 2.78))
    _arrow((2.42, 1.25), (3.33, 1.20))
    _arrow((4.57, 2.18), (4.57, 1.77))
    _arrow((5.82, 2.80), (6.68, 2.80))
    _arrow((5.82, 1.20), (6.68, 2.38))
    _arrow((2.42, 2.50), (6.68, 3.12), PALETTE["cobalt"])
    _arrow((8.97, 3.05), (9.63, 4.06))
    _arrow((8.97, 2.82), (9.63, 2.92))
    _arrow((8.97, 2.50), (9.63, 1.76))
    _arrow((8.97, 2.25), (9.63, 0.62))

    ax.set_xlim(0.0, 11.85)
    ax.set_ylim(-0.05, 4.85)
    ax.set_title("Generative DAG: Hierarchical Latent-Index College Admissions Model", loc="left", fontsize=12.0, pad=10)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.03)
    return fig


def plot_posterior_forest(draws: Mapping[str, np.ndarray], school_slugs: Sequence[str]) -> plt.Figure:
    """Plot 90% / 50% posterior intervals for key school-level structural parameters."""
    apply_editorial_style()
    n_s = len(school_slugs)
    y = np.arange(n_s)[::-1]
    short = [s.replace("-", " ").title().replace("Uc ", "UC ").replace("Mit", "MIT").replace("Nyu", "NYU").replace("Uva", "UVA").replace("Umich", "UMich") for s in school_slugs]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.6), sharey=True)
    panels = [
        ("Academic Slopes (Probit SD units)", [("beta_gpa", PALETTE["cobalt"], "β_gpa", -0.14), ("beta_test", PALETTE["ochre"], "β_test", 0.14)]),
        ("Round Effects (vs. RD)", [("gamma_ed", PALETTE["rust"], "γ_ed", -0.14), ("gamma_ea", PALETTE["plum"], "γ_ea", 0.14)]),
        ("Residency Effects (vs. In-State)", [("rho_oos", PALETTE["sage"], "ρ_oos", -0.14), ("rho_intl", PALETTE["slate"], "ρ_intl", 0.14)]),
    ]

    for ax, (title, specs) in zip(axes, panels):
        ax.axvline(0.0, color=PALETTE["ink"], lw=0.85, linestyle="--", alpha=0.5)
        for var_name, color, lbl, dy in specs:
            arr = np.asarray(draws[var_name], dtype=float)
            q05, q25, q50, q75, q95 = np.quantile(arr, [0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
            active = np.std(arr, axis=0) > 1e-6
            ax.plot([], [], color=color, lw=2.5, marker="o", markersize=4, label=lbl)
            for i in range(n_s):
                if not active[i]:
                    continue
                yi = y[i] + dy
                ax.plot([q05[i], q95[i]], [yi, yi], color=color, lw=1.2, alpha=0.8)
                ax.plot([q25[i], q75[i]], [yi, yi], color=color, lw=3.6, alpha=0.9)
                ax.scatter([q50[i]], [yi], color="white", edgecolor=color, s=22, lw=1.2, zorder=4)
        ax.set_title(title, loc="left", fontsize=10.0)
        ax.legend(loc="lower right", fontsize=7.6)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(short, fontsize=8.6, color=PALETTE["ink"])
    fig.suptitle("Baseline Posterior Summaries Across 15 Pilot Schools (50% Bar, 90% CrI)", fontsize=12.0, fontweight="bold", x=0.04, y=0.98, ha="left")
    fig.subplots_adjust(left=0.11, right=0.98, top=0.87, bottom=0.09, wspace=0.12)
    return fig


def plot_synthetic_recovery(synth_dict: Mapping[str, Any]) -> plt.Figure:
    """Plot 90% CrI coverage and bias across all canonical synthetic recovery parameters."""
    apply_editorial_style()
    per_param = synth_dict["all_canonical_metrics"]["per_parameter"]
    order = [
        "alpha", "beta_gpa", "beta_test", "gamma_ed", "gamma_ea",
        "rho_oos", "rho_intl", "delta_miss", "sigma_h", "sigma_drift",
        "kappa0", "kappa1", "mu_gpa", "mu_test",
    ]
    names = [p for p in order if p in per_param]
    cov90 = [per_param[p]["coverage_90"] for p in names]
    bias = [per_param[p]["bias"] for p in names]
    y = np.arange(len(names))[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.2), sharey=True)

    c_bars = [PALETTE["sage"] if c >= 0.80 else (PALETTE["ochre"] if c >= 0.60 else PALETTE["rust"]) for c in cov90]
    ax1.barh(y, cov90, color=c_bars, height=0.62, alpha=0.88)
    ax1.axvline(0.90, color=PALETTE["ink"], linestyle="--", lw=1.1, label="Nominal 90%")
    for yi, c in zip(y, cov90):
        ax1.text(min(c + 0.02, 1.03), yi, f"{c:.2f} (n={per_param[names[len(names)-1-yi]]['n_params']})", va="center", fontsize=7.5, color=PALETTE["ink"])
    ax1.set_xlim(0, 1.24)
    ax1.set_xlabel("90% Credible Interval Coverage")
    ax1.set_title("A. Empirical 90% Coverage (All 228 Canonical Params)", loc="left", fontsize=10.2)
    ax1.legend(loc="lower right", fontsize=7.8)

    b_bars = [PALETTE["rust"] if abs(b) >= 0.20 else PALETTE["cobalt"] for b in bias]
    ax2.barh(y, bias, color=b_bars, height=0.62, alpha=0.88)
    ax2.axvline(0.0, color=PALETTE["ink"], lw=0.9)
    for yi, b in zip(y, bias):
        off = 0.012 if b >= 0 else -0.012
        ha = "left" if b >= 0 else "right"
        ax2.text(b + off, yi, f"{b:+.3f}", va="center", ha=ha, fontsize=7.5, color=PALETTE["ink"])
    ax2.set_xlim(-0.46, 0.42)
    ax2.set_xlabel("Mean Bias (Posterior Mean − True Value)")
    ax2.set_title("B. Recovery Bias (Compensating β_gpa / β_test Tilt)", loc="left", fontsize=10.2)

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.8, fontweight="medium", color=PALETTE["ink"])
    fig.suptitle(
        "Synthetic Ground-Truth Recovery (Post Bayes-Rule Fix: 2 Divergences, max R̂ = 1.025)",
        fontsize=12.0,
        fontweight="bold",
        x=0.04,
        y=0.985,
        ha="left",
    )
    fig.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.13, wspace=0.14)
    return fig


def plot_backtest_calibration(backtest_dict: Mapping[str, Any]) -> plt.Figure:
    """Plot LOO 2025-26 temporal backtest admit rates and SAT quartiles (switchers flagged)."""
    apply_editorial_style()
    switchers = set(backtest_dict.get("policy_switching_school_slugs", []))
    rows = sorted(backtest_dict["per_school_admit_rate"], key=lambda r: r["observed"])
    sat_rows = backtest_dict["per_school_sat_quartiles"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        is_sw = r["school"] in switchers
        color = PALETTE["rust"] if is_sw else PALETTE["cobalt"]
        ax1.plot([r["q05"], r["q95"]], [i, i], color=color, lw=1.3, alpha=0.85)
        ax1.plot([r["q25"], r["q75"]], [i, i], color=color, lw=3.8, alpha=0.90)
        ax1.scatter([r["q50"]], [i], color="white", edgecolor=color, s=26, lw=1.4, zorder=4)
        ax1.scatter([r["observed"]], [i], color=PALETTE["ink"], marker="D", s=24, zorder=5)
    labels = [f"{r['school']}*" if r["school"] in switchers else r["school"] for r in rows]
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.set_xlabel("2025-26 Admit Rate (♦ observed, bar/whisker = 50%/90% CrI)")
    adm_m = backtest_dict["metrics"]["admit_rate"]
    ax1.set_title(
        f"A. Admit Rate Forecast (MAE={adm_m['all_schools']['mae']:.4f}, cov90=1.00)",
        loc="left",
        fontsize=10.2,
    )
    h = [
        mpatches.Patch(color=PALETTE["cobalt"], label=f"Stable (n=12, MAE={adm_m['stable_policy_schools']['mae']:.4f})"),
        mpatches.Patch(color=PALETTE["rust"], label=f"Policy switcher* (n=3, MAE={adm_m['policy_switching_schools']['mae']:.4f})"),
        mpl.lines.Line2D([0], [0], marker="D", color="none", markerfacecolor=PALETTE["ink"], markersize=5, label="Observed 2025-26"),
    ]
    ax1.legend(handles=h, loc="lower right", fontsize=7.2)

    q_colors = {"sat_p25": PALETTE["sage"], "sat_p50": PALETTE["ochre"], "sat_p75": PALETTE["rust"]}
    q_labels = {"sat_p25": "SAT p25", "sat_p50": "SAT p50", "sat_p75": "SAT p75"}
    ax2.plot([1260, 1610], [1260, 1610], color=PALETTE["ink"], linestyle="--", lw=0.9, alpha=0.5)
    for fam in ("sat_p25", "sat_p50", "sat_p75"):
        pts = [r for r in sat_rows if r["family"] == fam]
        if not pts:
            continue
        x = np.array([r["observed"] for r in pts])
        yp = np.array([r["q50"] for r in pts])
        yerr = np.vstack([yp - np.array([r["q05"] for r in pts]), np.array([r["q95"] for r in pts]) - yp])
        ax2.errorbar(x, yp, yerr=yerr, fmt="o", color=q_colors[fam], markersize=4.5, elinewidth=0.9, alpha=0.85, label=q_labels[fam])
    ax2.set_xlim(1270, 1610)
    ax2.set_ylim(1270, 1610)
    ax2.set_xlabel("Observed 2025-26 SAT Quartile")
    ax2.set_ylabel("Forecast Median (90% CrI)")
    sat_m = backtest_dict["metrics"]["sat_quartiles"]["sat_p75"]
    ax2.set_title(f"B. SAT Forecast (p75 bias={sat_m['bias']:+.1f}, cov90={sat_m['coverage_90']:.2f})", loc="left", fontsize=10.2)
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Leave-One-Year-Out Temporal Backtest: Train 2023-24 & 2024-25 → Predict 2025-26",
        fontsize=12.0,
        fontweight="bold",
        x=0.04,
        y=0.985,
        ha="left",
    )
    fig.subplots_adjust(left=0.11, right=0.97, top=0.85, bottom=0.13, wspace=0.25)
    return fig


def plot_sigma_h_demo(
    draws: Mapping[str, np.ndarray],
    school_meta: Sequence[dict[str, Any]],
    slugs: Sequence[str],
    base_profile: ApplicantProfile,
) -> plt.Figure:
    """Plot analytical holistic-variance multiplier (sigma_h: 0.25x to 3.0x) curves."""
    apply_editorial_style()
    multipliers = np.linspace(0.25, 3.0, 23)
    meta_idx = {str(m["slug"]): (i, m) for i, m in enumerate(school_meta)}
    colors = [PALETTE["cobalt"], PALETTE["ochre"], PALETTE["sage"], PALETTE["rust"]]

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    for i, slug in enumerate(slugs):
        idx, meta = meta_idx[slug]
        med, lo, hi = [], [], []
        for mult in multipliers:
            prof = ApplicantProfile(
                gpa=base_profile.gpa,
                sat=base_profile.sat,
                act=base_profile.act,
                round=base_profile.round,
                home_state=base_profile.home_state,
                is_international=base_profile.is_international,
                cycle=base_profile.cycle,
                sigma_h_multiplier=float(mult),
            )
            summ = evaluate_school(draws, idx, meta, prof)
            med.append(summ.p_q50)
            lo.append(summ.p_q05)
            hi.append(summ.p_q95)
        color = colors[i % len(colors)]
        ax.plot(multipliers, med, color=color, lw=2.0, label=f"{meta['name']} (median)")
        ax.fill_between(multipliers, lo, hi, color=color, alpha=0.11)

    ax.axvline(1.0, color=PALETTE["ink"], linestyle="--", lw=1.0, alpha=0.6)
    ax.text(1.03, ax.get_ylim()[1] * 0.94, "Baseline\n(1.0×)", fontsize=7.6, color=PALETTE["muted"], va="top")
    ax.set_xlabel("Holistic Residual SD Multiplier (σ_h × m)")
    ax.set_ylabel("Predicted Admit Probability (90% CrI Band)")
    ax.set_title(
        f"Analytical σ_h Sensitivity: Higher Unobserved Holistic Noise Flattens Odds (GPA={base_profile.gpa:.2f}, SAT={int(base_profile.sat) if base_profile.sat else 'omit'})",
        loc="left",
        fontsize=10.8,
    )
    ax.legend(loc="best", fontsize=7.8)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.14)
    return fig
