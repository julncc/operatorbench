"""Render forecast-error curves and final-frame metric tables."""

from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np


def metric_comparison_figure(case, results, count, steps, *, vorticity):
    """Plot averaged errors and final-step statistics for one fold."""
    first = next(iter(results.values()))
    physical = first.get("physical_metrics", {}).get("metrics", {})
    figure, (axis, table_axis) = plt.subplots(
        1,
        2,
        figsize=(14 if physical else 13, 5),
        gridspec_kw={"width_ratios": [1, 1.2]},
    )
    figure.subplots_adjust(left=0.07, right=0.97, top=0.75, bottom=0.20, wspace=0.26)
    ink = "#273449"
    muted = "#68778a"
    colors = {"FNO": "#4069aa", "LSNO": "#08867f", "SNO": "#c7783f"}
    fallback = ("#8a69ab", "#bd5b6c", "#4787a8", "#758c49")
    model_colors = {}
    positions = np.unique(
        np.append(np.arange(0, steps, max(1, steps // 10)), steps - 1)
    )
    for index, (label, stats) in enumerate(results.items()):
        color = colors.get(label.split()[0], fallback[index % len(fallback)])
        model_colors[label] = color
        axis.plot(
            np.arange(1, steps + 1),
            100 * stats["errors"],
            label=label,
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=3.5,
            markevery=positions.tolist(),
        )
        mean = stats["errors"][positions]
        deviation = stats["error_std"][positions]
        axis.errorbar(
            positions + 1,
            100 * mean,
            yerr=100 * np.stack((np.minimum(mean, deviation), deviation)),
            fmt="none",
            color=color,
            alpha=0.5,
            elinewidth=1,
            capsize=2,
            label="_nolegend_",
        )
    step_label = "Autoregressive step"
    if case.times is not None:
        spacing = np.diff(case.times)
        if len(spacing) and np.allclose(spacing, spacing[0], rtol=1e-7, atol=1e-12):
            step_label = f"Autoregressive step (Δt = {spacing[0]:g})"
    figure.text(
        0.07,
        0.95,
        case.name.replace("_", " ").title(),
        fontsize=19,
        fontweight="bold",
        color=ink,
        va="top",
    )
    figure.text(
        0.07,
        0.87,
        f"Fold {case.fold}  ·  {count} test trajectories",
        fontsize=10.5,
        color=muted,
        va="top",
    )
    figure.text(
        0.07,
        0.035,
        "Error bars: ±1 standard deviation across trajectories (lower bound at zero)",
        fontsize=9,
        color=muted,
    )
    axis.set_title(
        "Rollout error", loc="left", fontsize=12, fontweight="bold", color=ink, pad=14
    )
    axis.set_xlabel(step_label, fontsize=10, color=ink, labelpad=9)
    axis.set_ylabel("Mean relative L2 error (%)", fontsize=10, color=ink, labelpad=9)
    axis.set_ylim(bottom=0)
    axis.set_axisbelow(True)
    axis.yaxis.grid(True, color="#e3e9ef", linewidth=0.8)
    axis.tick_params(colors=muted, labelsize=9, length=0, pad=6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#c9d2dd")
    axis.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=ink)
    table_axis.axis("off")
    table_axis.set_title(
        "Test metrics", loc="left", fontsize=12, fontweight="bold", color=ink, pad=14
    )
    if vorticity:
        square_label = "Enstrophy ½ mean(ω²)"
        reference_square = first["reference_mean_square"] / 2
        reference_square_std = first["reference_mean_square_std"] / 2
        square_factor = 0.5
    else:
        square_label = "Mean squared field"
        reference_square = first["reference_mean_square"]
        reference_square_std = first["reference_mean_square_std"]
        square_factor = 1.0
    rows = [
        (
            "One-step relative L2",
            lambda s: f"{100 * s['errors'][0]:.2f} ± {100 * s['error_std'][0]:.2f}%",
        ),
        (
            f"{steps}-step relative L2",
            lambda s: f"{100 * s['errors'][-1]:.2f} ± {100 * s['error_std'][-1]:.2f}%",
        ),
        (
            square_label,
            lambda s: f"{square_factor * s['mean_square']:.3e}\n± {square_factor * s['mean_square_std']:.2e}",
        ),
        (
            "Peak / reference peak",
            lambda s: f"{s['peak_ratio']:.3f} ± {s['peak_ratio_std']:.3f}",
        ),
    ]
    for name, description in physical.items():
        label = fill(
            f"{description['label']}: final error [{description['error_unit']}]", 38
        )

        def physical_value(stats, metric=name):
            values = stats["physical_metrics"]["metrics"][metric]
            return (
                f"{values['final_error_mean']:.3e}\n± {values['final_error_std']:.2e}"
            )

        rows.append((label, physical_value))
    row_weights = [1.0] * len(rows)
    if physical:
        row_weights = [
            max(
                label.count("\n") + 1,
                max(value(stats).count("\n") + 1 for stats in results.values()),
            )
            + 0.8
            for label, value in rows
        ]
        figure.set_size_inches(14, max(6, 0.36 * sum(row_weights)))
    table_axis.text(
        0,
        0.94,
        "METRIC · MEAN ± SD",
        transform=table_axis.transAxes,
        fontsize=9,
        fontweight="bold",
        color=muted,
    )
    positions = np.linspace(0.56, 0.96, len(results)) if len(results) > 1 else [0.78]
    text_size = 8.5 if len(results) <= 3 else 7.5
    for position, label in zip(positions, results):
        table_axis.text(
            position,
            0.94,
            label,
            transform=table_axis.transAxes,
            ha="center",
            fontsize=text_size,
            fontweight="bold",
            color=model_colors[label],
        )
    row_top = 0.855
    for weight, (label, value) in zip(row_weights, rows):
        spacing = 0.76 * weight / sum(row_weights)
        y = row_top - spacing / 2
        row_top -= spacing
        table_axis.plot(
            [0, 1],
            [y + spacing / 2, y + spacing / 2],
            transform=table_axis.transAxes,
            color="#e3e9ef",
            linewidth=0.8,
        )
        table_axis.text(
            0,
            y,
            label,
            transform=table_axis.transAxes,
            va="center",
            fontsize=9.5,
            color=ink,
        )
        for position, stats in zip(positions, results.values()):
            table_axis.text(
                position,
                y,
                value(stats),
                transform=table_axis.transAxes,
                ha="center",
                va="center",
                fontsize=text_size,
                color=ink,
            )
    reference_name = "enstrophy" if vorticity else "mean square"
    table_axis.text(
        0,
        -0.04,
        f"Final frame · reference {reference_name}: {reference_square:.3e} ± {reference_square_std:.2e}",
        transform=table_axis.transAxes,
        fontsize=9,
        color=muted,
    )
    return figure
