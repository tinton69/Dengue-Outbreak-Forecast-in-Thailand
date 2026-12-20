"""Forecast-versus-actual and coverage figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {"seasonal_naive": "Seasonal naive", "last_value": "Last value", "sarima": "SARIMA",
          "negbin": "Neg. binomial", "negbin_climate": "Neg. binomial + climate",
          "lgbm": "LightGBM", "lgbm_climate": "LightGBM + climate", "ensemble": "Ensemble"}
SHOWN = ["sarima", "negbin_climate", "lgbm_climate", "ensemble"]
BLUE = "#2a78d6"


def forecast_plot(forecasts, horizon, path):
    frame = forecasts[forecasts.horizon == horizon]
    fig, axes = plt.subplots(len(SHOWN), 1, figsize=(11, 2.8 * len(SHOWN)),
                             sharex=True, sharey=True)
    top = 1.25 * frame.y.max()
    for ax, model in zip(axes, SHOWN):
        part = frame[frame.model == model]
        ax.fill_between(part.target, part.q05, part.q95, color=BLUE, alpha=0.18,
                        linewidth=0, label="90% interval")
        ax.fill_between(part.target, part.q25, part.q75, color=BLUE, alpha=0.35,
                        linewidth=0, label="50% interval")
        ax.plot(part.target, part.q50, color=BLUE, linewidth=2, label="Median forecast")
        ax.plot(part.target, part.y, color="black", linewidth=1.2, label="Observed")
        ax.set_title(LABELS[model], loc="left")
        ax.set_ylabel("Cases per month")
        ax.set_ylim(0, top)  # wide intervals are clipped so outbreaks stay readable
        ax.grid(alpha=0.25)
    axes[0].legend(ncols=4, frameon=False, fontsize=9)
    fig.suptitle(f"Thailand dengue, forecasts {horizon} month(s) ahead", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def coverage_plot(scores, path):
    horizons = sorted(scores.horizon.unique())
    order = [m for m in LABELS if m in set(scores.model)]
    fig, axes = plt.subplots(1, len(horizons), figsize=(10, 4.8), sharey=True)
    for ax, horizon in zip(axes, horizons):
        part = scores[scores.horizon == horizon].set_index("model").loc[order]
        rows = range(len(order))
        ax.barh([i - 0.2 for i in rows], part.cov50, 0.38, color="#86b6ef",
                label="50% interval")
        ax.barh([i + 0.2 for i in rows], part.cov90, 0.38, color="#1c5cab",
                label="90% interval")
        for level in (0.5, 0.9):
            ax.axvline(level, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(f"{horizon} month(s) ahead")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Share of months inside interval")
    axes[0].set_yticks(range(len(order)), [LABELS[m] for m in order])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=2, loc="lower center")
    fig.suptitle("Interval coverage (dashed lines are the targets)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)
