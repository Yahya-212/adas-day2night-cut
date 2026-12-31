"""Visualization tools for the 2D quality filter (Image Mining).

Produces:
1. A 2D scatter plot ``(S_geom, S_night)`` with the 4 annotated quadrants and
   threshold lines ``(tau_geom, tau_night)``.
2. A comparative thumbnail grid contrasting kept images vs rejected geometric
   failures vs rejected nocturnal-realism failures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


QUADRANT_STYLES: dict[str, dict[str, str]] = {
    "kept": {"label": "Kept (géométrie + nuit OK)", "color": "#2ca02c"},
    "reject_night": {"label": "Rejeté : échec nocturne (S_night bas)", "color": "#ff7f0e"},
    "reject_geom": {"label": "Rejeté : échec géométrique (S_geom bas)", "color": "#d62728"},
    "reject_both": {"label": "Rejeté : double échec", "color": "#7f7f7f"},
}


def _load_dataframe(scores_csv_or_df: Path | str | pd.DataFrame) -> pd.DataFrame:
    if isinstance(scores_csv_or_df, pd.DataFrame):
        return scores_csv_or_df.copy()
    return pd.read_csv(Path(scores_csv_or_df), encoding="utf-8")


def plot_2d_scatter(
    scores_csv_or_df: Path | str | pd.DataFrame,
    tau_geom: float,
    tau_night: float,
    output_path: Path | str,
    ref_night_stats: Mapping[str, Any] | None = None,
    title: str = "Filtre Qualité 2D — DINOv2 (S_geom) vs OpenCLIP (S_night)",
) -> Path:
    """Plot 2D scatter (S_geom, S_night) with 4 annotated quadrants and threshold lines."""
    df = _load_dataframe(scores_csv_or_df)
    if df.empty:
        raise ValueError("Cannot generate 2D scatter plot from an empty scores table.")

    fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=150)

    for quad_key, style in QUADRANT_STYLES.items():
        subset = df[df["quadrant"] == quad_key]
        if subset.empty:
            continue
        ax.scatter(
            subset["s_geom"],
            subset["s_night"],
            c=style["color"],
            label=f"{style['label']} ({len(subset)}, {100.0 * len(subset) / len(df):.1f}%)",
            s=28,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.35,
        )

    ax.axvline(tau_geom, color="#1f2937", linestyle="--", linewidth=1.4, label=f"τ_geom = {tau_geom:.3f}")
    ax.axhline(tau_night, color="#1d4ed8", linestyle="--", linewidth=1.4, label=f"τ_night = {tau_night:.3f}")

    if ref_night_stats is not None and "q50" in ref_night_stats:
        q50 = float(ref_night_stats["q50"])
        ax.axhline(
            q50,
            color="#6b21a8",
            linestyle=":",
            linewidth=1.3,
            label=f"Médiane night_train = {q50:.3f}",
        )

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    pad_x = (x_max - x_min) * 0.03 if x_max > x_min else 0.05
    pad_y = (y_max - y_min) * 0.04 if y_max > y_min else 0.05

    total = len(df)
    quad_annotations = [
        ("kept", x_max - pad_x, y_max - pad_y, "right", "top", "KEPT"),
        ("reject_geom", x_min + pad_x, y_max - pad_y, "left", "top", "ÉCHEC GÉOM."),
        ("reject_night", x_max - pad_x, y_min + pad_y, "right", "bottom", "ÉCHEC NUIT"),
        ("reject_both", x_min + pad_x, y_min + pad_y, "left", "bottom", "DOUBLE ÉCHEC"),
    ]
    for q_key, ax_x, ax_y, ha, va, short_label in quad_annotations:
        count = int((df["quadrant"] == q_key).sum())
        pct = 100.0 * count / total
        ax.text(
            ax_x,
            ax_y,
            f"{short_label}\n{count} img ({pct:.1f}%)",
            ha=ha,
            va=va,
            fontsize=8.5,
            fontweight="bold",
            color=QUADRANT_STYLES[q_key]["color"],
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.82, "edgecolor": "#d1d5db"},
        )

    ax.set_xlabel("Axe X : S_geom — Similarité cosinus patchs DINOv2 (448×252, 576 tokens)", fontsize=10.5)
    ax.set_ylabel("Axe Y : S_night — Score zero-shot OpenCLIP (nuit − jour)", fontsize=10.5)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5, frameon=True)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_kept_vs_rejected_grid(
    scores_csv_or_df: Path | str | pd.DataFrame,
    output_path: Path | str,
    samples_per_group: int = 4,
    thumb_size: tuple[int, int] = (320, 180),
) -> Path:
    """Create a 3-row visual comparison grid: kept, geom failures, night failures."""
    df = _load_dataframe(scores_csv_or_df)
    if df.empty:
        raise ValueError("Cannot generate comparison grid from an empty scores table.")

    groups: list[tuple[str, pd.DataFrame, str]] = [
        (
            "Gardées (quadrant haut-droit)",
            df[df["quadrant"] == "kept"].sort_values(["s_geom", "s_night"], ascending=[False, False]),
            "#2ca02c",
        ),
        (
            "Rejetées — échec géométrique (S_geom bas)",
            df[df["quadrant"].isin(["reject_geom", "reject_both"])].sort_values("s_geom", ascending=True),
            "#d62728",
        ),
        (
            "Rejetées — échec nocturne (S_night bas)",
            df[df["quadrant"].isin(["reject_night", "reject_both"])].sort_values("s_night", ascending=True),
            "#ff7f0e",
        ),
    ]

    n_rows = len(groups)
    n_cols = max(1, int(samples_per_group))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.4, n_rows * 2.5), dpi=140)
    if n_rows == 1:
        axes = [axes]
    if n_cols == 1:
        axes = [[ax] for ax in axes]

    for row_idx, (row_title, sub_df, border_color) in enumerate(groups):
        picked = sub_df.head(n_cols)
        for col_idx in range(n_cols):
            ax = axes[row_idx][col_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx < len(picked):
                rec = picked.iloc[col_idx]
                img_path = Path(str(rec["fake_path"]))
                if img_path.is_file():
                    with Image.open(img_path) as raw:
                        thumb = raw.convert("RGB").resize(thumb_size, Image.Resampling.BILINEAR)
                    ax.imshow(thumb)
                else:
                    ax.text(0.5, 0.5, "Image\nabsente", ha="center", va="center", fontsize=8)
                ax.set_title(
                    f"{rec['image_id']} | G={rec['s_geom']:.2f} N={rec['s_night']:.2f}",
                    fontsize=7.5,
                    color=border_color,
                    pad=3,
                )
                for spine in ax.spines.values():
                    spine.set_edgecolor(border_color)
                    spine.set_linewidth(1.8)
            else:
                ax.axis("off")

        axes[row_idx][0].set_ylabel(row_title, fontsize=9, fontweight="bold", color=border_color, labelpad=8)

    fig.suptitle("Exemples du filtre 2D : images gardées vs rejetées", fontsize=12, fontweight="bold", y=1.01)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot 2D quality filter scatter plot and thumbnail grid.")
    parser.add_argument("--scores-csv", type=Path, default=Path("results/quality_scores.csv"))
    parser.add_argument("--summary-json", type=Path, default=Path("results/quality_filter_summary.json"))
    parser.add_argument("--scatter-out", type=Path, default=Path("results/quality_filter_2d_scatter.png"))
    parser.add_argument("--grid-out", type=Path, default=Path("results/quality_filter_examples.png"))
    parser.add_argument("--samples-per-group", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = json.loads(args.summary_json.read_text(encoding="utf-8"))
    calibration = summary["calibration"]
    tau_geom = float(calibration["tau_geom"])
    tau_night = float(calibration["tau_night"])
    ref_stats = calibration.get("night_train_ref_stats")

    scatter_path = plot_2d_scatter(
        scores_csv_or_df=args.scores_csv,
        tau_geom=tau_geom,
        tau_night=tau_night,
        output_path=args.scatter_out,
        ref_night_stats=ref_stats,
    )
    grid_path = plot_kept_vs_rejected_grid(
        scores_csv_or_df=args.scores_csv,
        output_path=args.grid_out,
        samples_per_group=args.samples_per_group,
    )
    print(f"Saved 2D scatter plot: {scatter_path}")
    print(f"Saved comparison grid: {grid_path}")


if __name__ == "__main__":
    main()
