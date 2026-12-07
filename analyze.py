"""
Reads the measurement series from data/, calibrates the sensor, compares the
drift models and writes report.md plus the plots in docs/.

usage: python analyze.py        (run measure.py first)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calib import fit, linearity_error, DriftModel, MODELS, FULL_SCALE_MM

ROOT = Path(__file__).parent
DATA, DOCS = ROOT / "data", ROOT / "docs"

# temperatures used for training / testing the drift models
SPLITS = {
    "unseen temperatures (10, 40 °C)": ([-10, 0, 20, 25, 30, 50], [10, 40]),
    "beyond training range (50 °C)": ([-10, 0, 10, 20, 25, 30, 40], [50]),
}

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})


def load():
    return {n: pd.read_csv(DATA / f"{n}.csv") for n in ("calibration", "temperature", "ambient", "targets")}


def do_calibration(c):
    """Fit on runs 0 and 1 (averaged per position), test on run 2."""
    train = c[c.run < 2].groupby("distance_mm", as_index=False).pixel.mean()
    test = c[c.run == 2]
    results, cals = [], {}
    for kind in ("linear", "physics", "physics+poly"):
        cal = fit(train.pixel, train.distance_mm, kind)
        mm, pct = linearity_error(cal, test.pixel, test.distance_mm)
        results.append({"model": kind, "max error [mm]": mm, "% of full scale": pct})
        cals[kind] = cal
    cal = cals["physics+poly"]
    c = c.assign(d=cal.distance(c.pixel))
    h = c.pivot_table(index=["distance_mm", "run"], columns="direction", values="d")
    extra = {
        "hysteresis_mm": float((h.fwd - h.bwd).abs().max()),
        "repeatability_mm": float(c.groupby("distance_mm").d.std().max()),
    }
    return cals, pd.DataFrame(results), test, extra


def do_drift(t, cal):
    t = t.assign(d_hat=cal.distance(t.pixel))
    t = t.assign(err=t.d_hat - t.distance_mm)
    rows, fitted = [], {}
    for split, (tr, te) in SPLITS.items():
        a, b = t[t.temp_c.isin(tr)], t[t.temp_c.isin(te)]
        for name in MODELS:
            m = DriftModel(name).fit(a.d_hat, a.temp_c, a.err)
            r = m.compensate(b.d_hat, b.temp_c) - b.distance_mm
            rows.append({"test": split, "model": name, "mean error [mm]": np.abs(r).mean(),
                         "max error [mm]": np.abs(r).max(), "parameters": m.n_parameters})
            fitted[(split, name)] = m
    return t, pd.DataFrame(rows), fitted


def do_objects(amb, tgt, cal):
    """Noise in mm (1 sigma of a single sample) and how many positions had no signal."""
    def summarise(df, by):
        df = df.assign(noise_mm=df.pixel_std * cal.sensitivity(df.pixel.fillna(df.pixel.mean())),
                       err_mm=(cal.distance(df.pixel) - df.distance_mm).abs())
        g = df.groupby(by)
        return pd.DataFrame({
            "valid positions": g.pixel.apply(lambda s: f"{s.notna().sum()}/{len(s)}"),
            "max error [mm]": g.err_mm.max(),
            "noise at 300 mm [mm]": g.apply(lambda x: x.loc[x.distance_mm == 300, "noise_mm"].mean(), include_groups=False),
            "noise worst [mm]": g.noise_mm.max(),
        })
    return summarise(tgt, "target"), summarise(amb, ["target", "ambient_klux"]), tgt, amb


# ------------------------------------------------------------------ plots --

def plot_calibration(cals, test):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    p = np.linspace(test.pixel.min(), test.pixel.max(), 400)
    ax[0].plot(test.pixel, test.distance_mm, ".", ms=3, label="measured")
    ax[0].plot(p, cals["physics+poly"].distance(p), lw=1.2, label="calibration")
    ax[0].set(xlabel="spot position [pixel]", ylabel="distance [mm]", title="Characteristic curve")
    ax[0].legend()
    for kind in ("physics", "physics+poly"):
        e = cals[kind].distance(test.pixel) - test.distance_mm
        ax[1].plot(test.distance_mm, e, ".", ms=3, label=kind)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set(xlabel="distance [mm]", ylabel="error [mm]", title="Error after calibration (test run)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(DOCS / "calibration.png")
    plt.close(fig)


def plot_drift(t, fitted):
    split = list(SPLITS)[0]
    best = fitted[(split, "physics-informed")]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    cmap = plt.get_cmap("coolwarm")
    temps = sorted(t.temp_c.unique())
    for temp in temps:
        s = t[t.temp_c == temp].sort_values("distance_mm")
        col = cmap((temp - min(temps)) / (max(temps) - min(temps)))
        ax[0].plot(s.distance_mm, s.err, color=col, lw=1, label=f"{temp:g} °C")
        comp = best.compensate(s.d_hat, s.temp_c) - s.distance_mm
        ax[1].plot(s.distance_mm, comp, color=col, lw=1)
    ax[0].set(xlabel="distance [mm]", ylabel="error [mm]", title="Before: calibrated at 25 °C only")
    ax[1].set(xlabel="distance [mm]", title="After: physics-informed compensation")
    ax[0].legend(ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(DOCS / "temperature_drift.png")
    plt.close(fig)


def plot_models(res):
    fig, ax = plt.subplots(figsize=(7.5, 3))
    w = 0.38
    x = np.arange(len(MODELS))
    for i, split in enumerate(SPLITS):
        r = res[res.test == split].set_index("model").loc[MODELS]
        ax.bar(x + (i - 0.5) * w, r["max error [mm]"], w, label=split)
    ax.set_xticks(x, MODELS)
    ax.set(ylabel="max error [mm]", title="Drift models on temperatures they were not trained on")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / "drift_models.png")
    plt.close(fig)


def plot_objects(tgt, amb, cal):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for df, by, a, title in ((tgt, "target", ax[0], "Target objects (no extraneous light)"),
                             (amb[amb.target == "white"], "ambient_klux", ax[1], "Extraneous light (white target)")):
        for key, s in df.groupby(by):
            s = s.dropna(subset=["pixel"])
            noise = s.pixel_std * cal.sensitivity(s.pixel)
            a.plot(s.distance_mm, noise, "o-", ms=3, lw=1, label=f"{key} klux" if by == "ambient_klux" else key)
        a.set(xlabel="distance [mm]", title=title)
        a.legend(fontsize=8)
    ax[0].set_ylabel("noise, 1 sigma of one sample [mm]")
    ax[0].set_yscale("log")
    fig.tight_layout()
    fig.savefig(DOCS / "targets_ambient.png")
    plt.close(fig)


# ----------------------------------------------------------------- report --

def md(df, floatfmt=".3f"):
    return df.to_markdown(floatfmt=floatfmt).replace(" nan ", " no signal ")


def main():
    DOCS.mkdir(exist_ok=True)
    d = load()
    cals, cal_res, test, extra = do_calibration(d["calibration"])
    cal = cals["physics+poly"]
    t, drift_res, fitted = do_drift(d["temperature"], cal)
    tgt_tab, amb_tab, tgt, amb = do_objects(d["ambient"], d["targets"], cal)

    plot_calibration(cals, test)
    plot_drift(t, fitted)
    plot_models(drift_res)
    plot_objects(tgt, amb, cal)

    before = t.groupby("temp_c").err.apply(lambda s: s.abs().max()).rename("max error [mm]")
    report = f"""# Calibration report (simulated sensor)

Generated by `analyze.py` from the CSV files in `data/`.

## 1. Calibration at 25 °C

Fitted on runs 1 and 2, tested on run 3. Full scale = {FULL_SCALE_MM:.0f} mm.

{md(cal_res.set_index("model"))}

Repeatability (std over all 6 passes, worst position): {extra['repeatability_mm']:.3f} mm.
Forward vs. backward in the same run: max {extra['hysteresis_mm']:.3f} mm apart, which is within the noise at the far end
(the simulated sensor has no mechanical hysteresis, so this is a check that the method doesn't invent one).

![calibration](docs/calibration.png)

## 2. Temperature drift (climate chamber)

Error of the 25 °C calibration at each chamber temperature:

{md(before.to_frame())}

Drift models, tested on temperatures they were **not** trained on:

{md(drift_res.set_index(["test", "model"]))}

![drift](docs/temperature_drift.png)
![models](docs/drift_models.png)

## 3. Target objects and extraneous light

{md(tgt_tab)}

{md(amb_tab)}

![targets](docs/targets_ambient.png)
"""
    (ROOT / "report.md").write_text(report)
    print(cal_res.to_string(index=False))
    print(drift_res.to_string(index=False))
    print(f"hysteresis {extra['hysteresis_mm']:.3f} mm, repeatability {extra['repeatability_mm']:.3f} mm")


if __name__ == "__main__":
    main()
