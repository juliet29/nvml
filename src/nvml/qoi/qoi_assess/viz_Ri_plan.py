import pandas as pd
import xarray as xr
from ptpython.repl import embed  # noqa


def temp_plot(binned: xr.Dataset):
    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    from matplotlib.colors import SymLogNorm
    from matplotlib.lines import Line2D

    matplotlib.use("module://matplotlib-backend-kitty")

    # 1. Flatten binned dataset and clamp Ri to [-0.1, 0.1]
    df = binned.to_dataframe().dropna(subset=["T", "U", "Ri"]).reset_index()
    df["Ri_clamped"] = df["Ri"].clip(lower=-0.1, upper=0.1)
    df["abs_Ri"] = df["Ri"].abs()

    # 2. Discretize |Ri| into 4 magnitude regimes
    bins = [0, 0.1, 1, 10, np.inf]
    labels = ["< 0.1 (Pressure-driven)", "0.1 – 1 (Mixed)", "1 – 10", "10+"]
    df["Ri_regime"] = pd.cut(
        df["abs_Ri"], bins=bins, labels=labels, include_lowest=True
    )

    markers = {
        "< 0.1 (Pressure-driven)": "o",
        "0.1 – 1 (Mixed)": "s",
        "1 – 10": "^",
        "10+": "D",
    }
    sizes = {
        "< 0.1 (Pressure-driven)": 55,
        "0.1 – 1 (Mixed)": 115,
        "1 – 10": 180,
        "10+": 260,
    }

    # Reusable axis limits (adjust once and reuse across all cases)
    T_LIM = (11.5, 26.5)
    U_LIM = (-0.3, 8.2)
    BOUNDARY_COLOR = "#00ffff"  # crisp cyan (or use "white")

    # 3. Plot using constrained layout
    fig, ax = plt.subplots(figsize=(9.5, 7), layout="constrained")

    # Dashed |Ri| = 0.1 boundary line only (no green tint over markers)
    ax.tricontour(
        df["T"],
        df["U"],
        # np.log10(df["abs_Ri"]),
        # levels=[-1.0],
        # np.log10(df["abs_Ri"]),
        df["abs_Ri"],
        levels=[0.1],
        colors=[BOUNDARY_COLOR],
        linestyles="--",
        linewidths=1.8,
        zorder=1,
    )

    # Scatter points with white edges for dark-background pop
    color_norm = SymLogNorm(linthresh=0.005, vmin=-0.1, vmax=0.1)

    sns.scatterplot(
        data=df,
        x="T",
        y="U",
        hue="Ri_clamped",
        hue_norm=color_norm,
        palette="coolwarm",
        style="Ri_regime",
        markers=markers,
        size="Ri_regime",
        sizes=sizes,
        edgecolor="white",
        linewidth=0.8,
        ax=ax,
        zorder=2,
    )

    # 4. Keep ONLY the 4 regime shapes + dashed boundary line in the legend
    handles, leg_labels = ax.get_legend_handles_labels()
    regime_start = leg_labels.index("Ri_regime")
    regime_handles = handles[regime_start + 1 :]
    regime_labels = leg_labels[regime_start + 1 :]

    boundary_line = Line2D(
        [0],
        [0],
        color=BOUNDARY_COLOR,
        linestyle="--",
        linewidth=1.8,
        label="|Ri| = 0.1 boundary",
    )
    ax.legend(
        handles=[boundary_line] + regime_handles,
        labels=["|Ri| = 0.1 boundary"] + regime_labels,
        title="Magnitude Regime (|Ri|)",
        loc="upper right",
        framealpha=0.85,
    )

    # 5. Add continuous SymLogNorm colorbar focused on [-0.1, 0.1]
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=color_norm)
    cbar = fig.colorbar(sm, ax=ax, extend="both", pad=0.02)
    cbar.set_label("Richardson Number, Ri (clamped to [-0.1, 0.1])")
    cbar.set_ticks([-0.1, -0.05, -0.01, 0, 0.01, 0.05, 0.1])
    cbar.set_ticklabels(["-0.1", "-0.05", "-0.01", "0", "0.01", "0.05", "0.1"])

    # 6. Lock axes
    ax.set_xlim(T_LIM)
    ax.set_ylim(U_LIM)
    ax.set_xlabel("T")
    ax.set_ylabel("U")
    ax.set_title("Flow Regimes by Richardson Number ($Ri$)")
    plt.show()
