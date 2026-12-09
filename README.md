"""
Temperature Prediction and Visualization (Python, Matplotlib, Pandas)
---------------------------------------------------------------------
Analyses temperature patterns across weather conditions, generates
summary charts, and fits a simple model to test how predictable
temperature is from the other weather measurements.

Dataset columns: Temperature, Humidity, Wind_Speed, Cloud_Cover, Pressure, Rain

If your dataset also has a 'Date' column and/or a 'Region' column
(also accepted: City, Location, Station), the script automatically adds
time-trend and region charts. Otherwise it segments the data by weather
condition (rain, humidity, cloud cover, pressure) instead.

Run:  python temperature_analysis.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove this line to show plots in a window
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
DATA_PATH = "weather_forecast_data.csv"
OUT_DIR = "charts"
RANDOM_STATE = 42

plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold",
})
COLORS = {"rain": "#2b6cb0", "no rain": "#ed8936", "main": "#2c7a7b"}


# ---------------------------------------------------------------------------
# 1. Load and prepare
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates().dropna(subset=["Temperature"]).reset_index(drop=True)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
        df["Month"] = df["Date"].dt.month
        df["Year"] = df["Date"].dt.year

    df["Rain_Flag"] = (df["Rain"].astype(str).str.lower() == "rain").astype(int)

    # Temperature categories used in several charts
    df["Temp_Category"] = pd.cut(
        df["Temperature"], bins=[-np.inf, 15, 25, 30, np.inf],
        labels=["Cool (<15C)", "Mild (15-25C)", "Warm (25-30C)", "Hot (>30C)"])

    # Quartile bands for the other weather variables
    for col, labels in {
        "Humidity": ["Low", "Mod-Low", "Mod-High", "High"],
        "Cloud_Cover": ["Clear", "Light", "Cloudy", "Overcast"],
        "Pressure": ["Low", "Mod-Low", "Mod-High", "High"],
        "Wind_Speed": ["Calm", "Light", "Breezy", "Windy"],
    }.items():
        df[f"{col}_Band"] = pd.qcut(df[col], 4, labels=labels)

    print(f"Loaded {len(df):,} rows | columns: {list(df.columns[:6])}")
    print(f"Rain share: {df['Rain_Flag'].mean():.1%}\n")
    return df


def find_region_col(df):
    for c in ("Region", "City", "Location", "Station"):
        if c in df.columns:
            return c
    return None


def boxplot(ax, data, labels, **kw):
    """Boxplot that works across Matplotlib versions (labels/tick_labels rename)."""
    bp = ax.boxplot(data, patch_artist=True, **kw)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    return bp


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Charts
# ---------------------------------------------------------------------------
def chart_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["Temperature"], bins=30, color=COLORS["main"], alpha=0.85, edgecolor="white")
    mean, med = df["Temperature"].mean(), df["Temperature"].median()
    ax.axvline(mean, color="red", ls="--", label=f"Mean {mean:.1f}°C")
    ax.axvline(med, color="black", ls=":", label=f"Median {med:.1f}°C")
    ax.set(title="Temperature Distribution", xlabel="Temperature (°C)", ylabel="Count")
    ax.legend()
    save(fig, "01_temperature_distribution.png")


def chart_rain_vs_temp(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    groups = [df.loc[df["Rain"] == k, "Temperature"] for k in ("no rain", "rain")]
    bp = boxplot(axes[0], groups, ["No rain", "Rain"], widths=0.5)
    for patch, c in zip(bp["boxes"], (COLORS["no rain"], COLORS["rain"])):
        patch.set_facecolor(c)
        patch.set_alpha(0.8)
    axes[0].set(title="Temperature on Rain vs No-Rain Days", ylabel="Temperature (°C)")

    rate = df.groupby("Temp_Category")["Rain_Flag"].mean() * 100
    bars = axes[1].bar(rate.index.astype(str), rate.values, color=COLORS["rain"])
    axes[1].bar_label(bars, fmt="%.1f%%")
    axes[1].set(title="Chance of Rain by Temperature Category", ylabel="Rain probability (%)")
    axes[1].tick_params(axis="x", rotation=15)
    save(fig, "02_rain_vs_temperature.png")


def chart_correlation(df):
    cols = ["Temperature", "Humidity", "Wind_Speed", "Cloud_Cover", "Pressure", "Rain_Flag"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation Heatmap")
    save(fig, "03_correlation_heatmap.png")
    return corr


def chart_segments(df):
    """Mean temperature across weather-condition segments."""
    bands = ["Humidity_Band", "Cloud_Cover_Band", "Pressure_Band", "Wind_Speed_Band"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    overall = df["Temperature"].mean()
    for ax, b in zip(axes.ravel(), bands):
        g = df.groupby(b)["Temperature"].agg(["mean", "sem"])
        ax.bar(g.index.astype(str), g["mean"], yerr=1.96 * g["sem"],
               color=COLORS["main"], capsize=4, alpha=0.9)
        ax.axhline(overall, color="red", ls="--", lw=1, label="Overall mean")
        ax.set_title(f"Mean Temperature by {b.replace('_Band', '').replace('_', ' ')}")
        ax.set_ylim(0, df["Temperature"].mean() * 1.4)
        ax.set_ylabel("°C")
    axes[0, 0].legend()
    save(fig, "04_temperature_by_segments.png")


def chart_scatter(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col in zip(axes, ("Humidity", "Cloud_Cover")):
        for k in ("no rain", "rain"):
            s = df[df["Rain"] == k]
            ax.scatter(s[col], s["Temperature"], s=8, alpha=0.35,
                       color=COLORS[k], label=k.title())
        ax.set(title=f"Temperature vs {col.replace('_', ' ')}",
               xlabel=col.replace("_", " "), ylabel="Temperature (°C)")
        ax.legend(markerscale=2)
    save(fig, "05_temperature_scatter.png")


def chart_time_if_available(df):
    if "Date" not in df.columns:
        return False
    m = df.set_index("Date")["Temperature"].resample("M").mean()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(m.index, m.values, color=COLORS["main"], lw=1.5, label="Monthly mean")
    ax.plot(m.index, m.rolling(12, min_periods=3).mean(), color="red", lw=2, label="12-month trend")
    ax.set(title="Temperature Trend Over Time", ylabel="°C")
    ax.legend()
    save(fig, "06_temperature_over_time.png")

    seasonal = df.groupby("Month")["Temperature"].mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(seasonal.index, seasonal.values, color=COLORS["main"])
    ax.set(title="Average Temperature by Month", xlabel="Month", ylabel="°C")
    ax.set_xticks(range(1, 13))
    save(fig, "07_monthly_pattern.png")
    return True


def chart_region_if_available(df):
    col = find_region_col(df)
    if col is None:
        return False
    order = df.groupby(col)["Temperature"].mean().sort_values().index
    fig, ax = plt.subplots(figsize=(11, 5))
    boxplot(ax, [df.loc[df[col] == r, "Temperature"] for r in order], list(order))
    ax.set(title=f"Temperature by {col}", ylabel="°C")
    ax.tick_params(axis="x", rotation=30)
    save(fig, "08_temperature_by_region.png")
    return True


# ---------------------------------------------------------------------------
# 3. Prediction: how predictable is temperature?
# ---------------------------------------------------------------------------
def predict_temperature(df):
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import mean_absolute_error, r2_score
        from sklearn.model_selection import train_test_split
    except ImportError:
        print("scikit-learn not installed - skipping prediction (pip install scikit-learn)")
        return None

    feats = ["Humidity", "Wind_Speed", "Cloud_Cover", "Pressure", "Rain_Flag"]
    X, y = df[feats], df["Temperature"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    baseline = np.full(len(yte), ytr.mean())
    rows = [{"Model": "Baseline (always predict mean)",
             "MAE": mean_absolute_error(yte, baseline), "R2": r2_score(yte, baseline)}]
    preds = {}
    for name, model in {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=6, min_samples_leaf=15,
            random_state=RANDOM_STATE, n_jobs=-1),
    }.items():
        model.fit(Xtr, ytr)
        p = model.predict(Xte)
        preds[name] = p
        rows.append({"Model": name, "MAE": mean_absolute_error(yte, p), "R2": r2_score(yte, p)})
    res = pd.DataFrame(rows).set_index("Model").round(3)
    print("=== Temperature Prediction (test set) ===")
    print(res.to_string(), "\n")

    best = res.drop(index=res.index[0])["R2"].idxmax()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(yte, preds[best], s=10, alpha=0.4, color=COLORS["main"])
    lims = [yte.min(), yte.max()]
    ax.plot(lims, lims, "r--", label="Perfect prediction")
    ax.set(title=f"Actual vs Predicted Temperature ({best})",
           xlabel="Actual (°C)", ylabel="Predicted (°C)")
    ax.legend()
    save(fig, "09_actual_vs_predicted.png")
    return res


# ---------------------------------------------------------------------------
# 4. Insights and dashboard
# ---------------------------------------------------------------------------
def write_insights(df, corr, results):
    t = df["Temperature"]
    rain, dry = df[df["Rain"] == "rain"]["Temperature"], df[df["Rain"] == "no rain"]["Temperature"]
    temp_corr = corr["Temperature"].drop(["Temperature", "Rain_Flag"]).abs()
    lines = [
        "KEY INSIGHTS",
        f"- Temperatures range from {t.min():.1f}°C to {t.max():.1f}°C "
        f"(mean {t.mean():.1f}°C, std {t.std():.1f}°C).",
        f"- Rain days average {rain.mean():.1f}°C versus {dry.mean():.1f}°C on dry days "
        f"({dry.mean() - rain.mean():.1f}°C cooler).",
        f"- Rain occurs on {df['Rain_Flag'].mean():.1%} of observations, and only when "
        f"temperature is at or below {rain.max():.1f}°C and humidity is above "
        f"{df.loc[df['Rain'] == 'rain', 'Humidity'].min():.0f}%.",
        f"- Strongest linear link to temperature among measurements: "
        f"{temp_corr.idxmax()} (|r| = {temp_corr.max():.2f}); temperature is largely "
        f"independent of humidity, wind, cloud cover and pressure.",
    ]
    cat = df["Temp_Category"].value_counts(normalize=True).sort_index()
    lines.append("- Share of observations: " + ", ".join(f"{k} {v:.0%}" for k, v in cat.items()) + ".")
    if results is not None:
        best = results.drop(index=results.index[0])["R2"].max()
        lines.append(f"- Best model explains about {best:.0%} of temperature variance "
                     f"(R2 = {best:.2f}), so temperature is hard to predict from these features.")
    text = "\n".join(lines)
    print(text)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "insights.txt"), "w", encoding="utf-8") as f:
        f.write(text)


def dashboard(df):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Temperature Analysis Dashboard", fontsize=18, fontweight="bold")

    ax = axes[0, 0]
    ax.hist(df["Temperature"], bins=30, color=COLORS["main"], edgecolor="white")
    ax.set(title="Temperature Distribution", xlabel="°C")

    ax = axes[0, 1]
    boxplot(ax, [df.loc[df["Rain"] == k, "Temperature"] for k in ("no rain", "rain")],
            ["No rain", "Rain"])
    ax.set(title="Rain vs No-Rain Temperature", ylabel="°C")

    ax = axes[0, 2]
    rate = df.groupby("Temp_Category")["Rain_Flag"].mean() * 100
    ax.bar(rate.index.astype(str), rate.values, color=COLORS["rain"])
    ax.set(title="Rain Probability by Temperature", ylabel="%")
    ax.tick_params(axis="x", rotation=15)

    ax = axes[1, 0]
    g = df.groupby("Humidity_Band")["Temperature"].mean()
    ax.bar(g.index.astype(str), g.values, color=COLORS["main"])
    ax.set(title="Mean Temperature by Humidity", ylabel="°C")

    ax = axes[1, 1]
    for k in ("no rain", "rain"):
        s = df[df["Rain"] == k]
        ax.scatter(s["Humidity"], s["Temperature"], s=6, alpha=0.3, color=COLORS[k], label=k.title())
    ax.set(title="Temperature vs Humidity", xlabel="Humidity (%)", ylabel="°C")
    ax.legend(markerscale=3)

    ax = axes[1, 2]
    cols = ["Temperature", "Humidity", "Wind_Speed", "Cloud_Cover", "Pressure", "Rain_Flag"]
    c = df[cols].corr()
    ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(6), cols, rotation=40, ha="right")
    ax.set_yticks(range(6), cols)
    ax.grid(False)
    ax.set_title("Correlations")

    save(fig, "00_dashboard.png")


def main():
    df = load_data(DATA_PATH)
    chart_distribution(df)
    chart_rain_vs_temp(df)
    corr = chart_correlation(df)
    chart_segments(df)
    chart_scatter(df)
    has_time = chart_time_if_available(df)
    has_region = chart_region_if_available(df)
    results = predict_temperature(df)
    dashboard(df)
    write_insights(df, corr, results)
    print(f"\nTime charts: {'yes' if has_time else 'no Date column'} | "
          f"Region charts: {'yes' if has_region else 'no Region column'}")
    print(f"All charts saved in ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
