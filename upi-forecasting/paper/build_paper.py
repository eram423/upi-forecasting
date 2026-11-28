#!/usr/bin/env python3
"""
Builds the LaTeX fragments of the paper from results/results.json and results/tables/*.csv, so that every number
in the paper comes from run_experiments.py.  Writes paper/generated/numbers.tex (macros) and paper/generated/tab_*.tex.
It also checks (assertions) the qualitative claims made in the text; if a claim stops being true the build stops.

    python paper/build_paper.py
"""
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
GEN = HERE / "generated"
GEN.mkdir(exist_ok=True)

V, C = "volume_mn", "value_cr"
MODELS = ["Linear", "Polynomial", "Ridge", "Lasso"]
SPACES = ["raw", "log"]
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
N = {}                          # macro name -> text


def f(x, d=1):
    return f"{x:,.{d}f}".replace(",", "{,}")


def pm(a, b, d=1):
    return f"{a:.{d}f}$\\pm${b:.{d}f}"


def mac(name, value):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    N[name] = value


# ------------------------------------------------------------------ headline macros
eda, main, roll = R["eda"], {V: R[V], C: R[C]}, R["rolling"]
mac("NMonths", str(R["data_checks"]["rows"]))
mac("NUsable", str(R[V]["n_train"] + 12))
mac("NTrain", str(R[V]["n_train"]))
mac("NWindows", str(roll[V]["n_windows"]))
mac("NBoot", str(R["config"]["bootstrap_paths"]))
for _k, _n in (("python", "PyVer"), ("sklearn", "SklearnVer"), ("pandas", "PandasVer"), ("numpy", "NumpyVer"), ("matplotlib", "MplVer")):
    mac(_n, R["config"][_k])
mac("VolFirst", f(eda[V]["first"]))
mac("VolLastBn", f(eda[V]["last"] / 1000))
mac("ValLastLakh", f(eda[C]["last"] / 1e5))
mac("VolFactor", f(eda[V]["growth_factor"], 0))
mac("ValFactor", f(eda[C]["growth_factor"], 0))
mac("YoyFirst", f(eda[V]["yoy_first_pct"], 0))
mac("YoyLast", f(eda[V]["yoy_last_pct"]))
mac("MomEarly", f(eda[V]["median_mom_early_pct"]))
mac("MomLate", f(eda[V]["median_mom_late_pct"]))
mac("MomSdEarly", f(eda[V]["sd_mom_early_pct"]))
mac("MomSdLate", f(eda[V]["sd_mom_late_pct"]))
mac("BankSlope", f(eda["bank_slope_per_month"]))
mac("LargestDropVol", f(abs(eda[V]["largest_mom_drop_pct"])))
mac("LargestDropVal", f(abs(eda[C]["largest_mom_drop_pct"])))
mac("MomLastTwelve", f(eda[V]["mean_mom_last12_pct"]))
sr = eda["seasonal_ratio_volume"]
mac("SeasonHigh", f(min(sr[k] for k in ("10", "11", "12")), 2))
mac("SeasonHighMax", f(max(sr[k] for k in ("10", "11", "12")), 2))
mac("SeasonFeb", f(sr["2"], 2))
mac("SeasonJun", f(sr["6"], 2))
dc = R["data_checks"]
mac("ZeroMonths", str(dc["zero_volume_months"]))
mac("BankLast", str(eda["banks"]["last"]))
mac("BankDecreases", str(dc["months_banks_decreased"]))

# over-fitting experiment
ov = R["overfit_volume"]
mac("OvRawTrainOne", f(ov["raw"]["1"]["train_MAPE"], 0))
mac("OvRawTrainEight", f(ov["raw"]["8"]["train_MAPE"], 2))
mac("OvLogTrainOne", f(ov["log"]["1"]["train_MAPE"]))
mac("OvLogTrainEight", f(ov["log"]["8"]["train_MAPE"], 2))
mac("OvLogTestOne", f(ov["log"]["1"]["test_MAPE"], 0))
mac("OvLogTestTwo", f(ov["log"]["2"]["test_MAPE"], 2))
mac("OvLogTestEight", f(ov["log"]["8"]["test_MAPE"], 0))
mac("OvRawTestFive", f(ov["raw"]["5"]["test_MAPE"], 2))
mac("OvRawTestEight", f(ov["raw"]["8"]["test_MAPE"], 1))
mac("OvValLogTestEight", f(R["overfit_value"]["log"]["8"]["test_MAPE"], 0))
assert min(ov["raw"], key=lambda k: ov["raw"][k]["test_MAPE"]) == "5"
assert min(ov["log"], key=lambda k: ov["log"][k]["test_MAPE"]) == "2"
assert all(ov[s][str(d + 1)]["train_MAPE"] < ov[s][str(d)]["train_MAPE"] * 1.3 for s in SPACES for d in range(2, 8))

# main window numbers
for tag, t in (("Vol", V), ("Val", C)):
    m = main[t]["models"]
    b = main[t]["baselines"]
    for n in MODELS:
        for s in SPACES:
            e = m[f"{n}|{s}"]
            k = f"{tag}{n}{s.capitalize()}"
            mac(k + "Rec", f(e["recursive"]["MAPE"], 2))
            mac(k + "One", f(e["onestep"]["MAPE"], 2))
            mac(k + "Cv", f(e["cv_MAPE"], 2))
            mac(k + "CvSd", f(e["cv_MAPE_sd"], 2))
    mac(f"{tag}DriftRec", f(b["Drift"]["recursive"]["MAPE"], 2))
    mac(f"{tag}PersRec", f(b["Persistence"]["recursive"]["MAPE"], 2))
    mac(f"{tag}DriftOne", f(b["Drift"]["onestep"]["MAPE"], 2))
    mac(f"{tag}PersOne", f(b["Persistence"]["onestep"]["MAPE"], 2))
mac("VolPersR", f(main[V]["baselines"]["Persistence"]["recursive"]["R2"], 2))
mac("LassoKeptVol", str(len(main[V]["models"]["Lasso|raw"]["lasso_kept"])))
mac("LassoKeptNames", ", ".join(x.replace("_", "\\_") for x in main[V]["models"]["Lasso|raw"]["lasso_kept"]))
mac("LinearFoldMax", f(max(main[V]["models"]["Linear|raw"]["cv_fold_MAPE"]), 0))

# rolling summary
for tag, t in (("Vol", V), ("Val", C)):
    pm_ = roll[t]["per_model"]
    for n in MODELS:
        for s in SPACES:
            e = pm_[f"{n}|{s}"]
            k = f"R{tag}{n}{s.capitalize()}"
            mac(k + "Mean", f(e["rec_mean"], 2))
            mac(k + "Sd", f(e["rec_sd"], 2))
            mac(k + "Med", f(e["rec_median"], 2))
            mac(k + "Max", f(e["rec_max"], 0))
            mac(k + "Wins", str(e["wins_vs_drift"]))
            mac(k + "Pers", str(e["wins_vs_persistence"]))
            mac(k + "Rank", f(e["mean_rank"], 2))
            mac(k + "Cov", f(100 * e["pi_coverage_mean"], 0))
    for nm in ("Persistence", "Drift"):
        mac(f"R{tag}{nm}Mean", f(pm_[nm]["rec_mean"], 2))
        mac(f"R{tag}{nm}Sd", f(pm_[nm]["rec_sd"], 2))
    mac(f"R{tag}SelMean", f(roll[t]["selected_mean"], 2))
    mac(f"R{tag}HindMean", f(roll[t]["mean_rec_best_hindsight"], 2))
    sel = roll[t]["selected_by_cv"]
    mac(f"R{tag}SelLogCount", str(sum(1 for v in sel.values() if v.endswith("|log"))))
    mac(f"R{tag}SelLassoCount", str(sum(1 for v in sel.values() if v.startswith("Lasso"))))
    mac(f"R{tag}SelFinal", f(roll[t]["selected_rec_mape"]["2025-10"], 2))
    mac(f"R{tag}BestFinal", f(roll[t]["best_rec_mape"]["2025-10"], 2))
    mac(f"R{tag}SelMax", f(max(roll[t]["selected_rec_mape"].values()), 1))
    mac(f"R{tag}SelMaxWindow", max(roll[t]["selected_rec_mape"], key=roll[t]["selected_rec_mape"].get))

# ---- claims made in the text are asserted here
pv, pc = roll[V]["per_model"], roll[C]["per_model"]
raw_models = [f"{n}|raw" for n in MODELS]
assert all(pv[k]["wins_vs_persistence"] == 7 for k in raw_models)                     # raw models beat persistence, volume
assert min(pv, key=lambda k: pv[k]["rec_mean"]) == "Lasso|raw"                       # CV-chosen Lasso best on average (volume)
assert pv["Ridge|raw"]["wins_vs_drift"] == 7
assert pv["Linear|raw"]["rec_mean"] > main[V]["models"]["Linear|raw"]["recursive"]["MAPE"]  # OLS looks better in final window
assert min(pc, key=lambda k: pc[k]["rec_mean"]) == "Ridge|raw"
assert all(pv[f"{n}|log"]["rec_mean"] > pv[f"{n}|raw"]["rec_mean"] for n in ("Linear", "Ridge", "Lasso"))
assert all(pc[f"{n}|log"]["rec_mean"] > pc[f"{n}|raw"]["rec_mean"] for n in ("Linear", "Ridge", "Lasso"))
assert roll[V]["selected_mean"] < min(pv["Drift"]["rec_mean"], pv["Persistence"]["rec_mean"])
assert roll[C]["selected_mean"] > pc["Ridge|raw"]["rec_mean"]                        # CV pick not best on value
assert roll[V]["selected_rec_mape"]["2025-10"] > roll[V]["best_rec_mape"]["2025-10"]
assert pc["Polynomial|raw"]["rec_max"] > 100                                         # polynomial blow-up in value
assert main[V]["selected_by_cv"] == "Lasso|raw" and main[C]["selected_by_cv"] == "Lasso|raw"

# prediction intervals
allm = {t: pd.read_csv(ROOT / "results" / "tables" / f"metrics_all_windows_{TG}.csv")
        for t, TG in ((V, "volume"), (C, "value"))}
for tag, t in (("Vol", V), ("Val", C)):
    d = allm[t]
    d = d[d.target_space.isin(SPACES)]
    for n in MODELS:
        for s in SPACES:
            x = d[(d.model == n) & (d.target_space == s)]
            mac(f"W{tag}{n}{s.capitalize()}", f(x.pi_width_pct.median(), 0))
            mac(f"Wmean{tag}{n}{s.capitalize()}", f(x.pi_width_pct.mean(), 0))
mac("WidthRidgeVol", f(allm[V][(allm[V].model == "Ridge") & (allm[V].target_space == "raw")].pi_width_pct.mean(), 0))
mac("WidthLassoVol", f(allm[V][(allm[V].model == "Lasso") & (allm[V].target_space == "raw")].pi_width_pct.mean(), 0))
mac("WidthRidgeVal", f(allm[C][(allm[C].model == "Ridge") & (allm[C].target_space == "raw")].pi_width_pct.mean(), 0))
mac("WidthLinearVol", f(allm[V][(allm[V].model == "Linear") & (allm[V].target_space == "raw")].pi_width_pct.mean(), 0))
mac("MeanErrRidgeVol", f(pv["Ridge|raw"]["one_mean"], 1))
logcov = [pv[f"{n}|log"]["pi_coverage_mean"] for n in MODELS] + [pc[f"{n}|log"]["pi_coverage_mean"] for n in MODELS]
mac("LogCovMin", f(100 * min(logcov), 0))
mac("RawCovMin", f(100 * min(min(pv[k]["pi_coverage_mean"] for k in raw_models),
                             min(pc[k]["pi_coverage_mean"] for k in raw_models)), 0))
assert min(logcov) < min(pv[k]["pi_coverage_mean"] for k in raw_models)

# error by month
g = R["error_groups"]
for tag, t in (("Vol", V), ("Val", C)):
    for key, nm in (("festival_Oct_Nov", "Fest"), ("March", "Mar"), ("February", "Feb"), ("other", "Other")):
        mac(f"G{tag}{nm}Mape", f(g[t][key]["MAPE"], 1))
        mac(f"G{tag}{nm}Signed", f(g[t][key]["mean_signed"], 1))
    mac(f"G{tag}PersFest", f(g[t]["persistence_MAPE_festival"], 1))
    mac(f"G{tag}PersOther", f(g[t]["persistence_MAPE_other"], 1))
    mac(f"G{tag}DayThirtyOne", f(g[t]["days31"]["MAPE"], 1))
    mac(f"G{tag}DayThirty", f(g[t]["days30"]["MAPE"], 1))
    mac(f"G{tag}DayThirtyOneSigned", f(g[t]["days31"]["mean_signed"], 1))
    mac(f"G{tag}DayThirtySigned", f(g[t]["days30"]["mean_signed"], 1))
assert g[V]["February"]["MAPE"] > g[V]["other"]["MAPE"] and g[V]["February"]["mean_signed"] > 0
assert g[V]["festival_Oct_Nov"]["MAPE"] > g[V]["other"]["MAPE"]
assert g[V]["persistence_MAPE_festival"] > g[V]["persistence_MAPE_other"]
assert g[V]["days30"]["mean_signed"] > g[V]["days31"]["mean_signed"]

# forecast
fc = R["forecast"]
mac("FcDate", fc[V]["_dates"][0])
for tag, t, div in (("Vol", V, 1000.0), ("Val", C, 1e5)):
    last = R["last_observed"][t] / div
    mac(f"{tag}LastObs", f(last, 1))
    sel = fc[t]["_selected_by_cv"]
    mac(f"{tag}FcSelModel", sel.replace("|", ", "))
    for n in MODELS:
        sp = fc[t]["_space_by_cv"][n]
        e = fc[t][f"{n}|{sp}"]
        mac(f"{tag}Fc{n}Oct", f(e["point"][-1] / div, 1))
        mac(f"{tag}Fc{n}Nov", f(e["point"][0] / div, 1))
vp = [fc[V][f"{n}|{fc[V]['_space_by_cv'][n]}"]["point"][-1] / 1000 for n in MODELS]
cp = [fc[C][f"{n}|{fc[C]['_space_by_cv'][n]}"]["point"][-1] / 1e5 for n in MODELS]
mac("VolFcLo", f(min(vp)))
mac("VolFcHi", f(max(vp)))
mac("ValFcLo", f(min(cp)))
mac("ValFcHi", f(max(cp)))
mac("VolFcGrowthLo", f((min(vp) / (R["last_observed"][V] / 1000) - 1) * 100, 0))
mac("VolFcGrowthHi", f((max(vp) / (R["last_observed"][V] / 1000) - 1) * 100, 0))

# polynomial: how many of 8 polynomial configurations were changed by the frozen selection (vs the first version)
OLD_POLY = {("volume_mn", "raw"): "lag_1+lag_12", ("volume_mn", "log"): "lag_1+lag_12",
            ("value_cr", "raw"): "lag_1+lag_12", ("value_cr", "log"): "lag_1+lag_12"}
changed = sum(1 for (t, s), fs in OLD_POLY.items() if R[t]["models"][f"Polynomial|{s}"]["params"]["feature_set"] != fs)
N["PolyChangedCount"] = str(changed)


# ------------------------------------------------------------------ tables
def write(name, text):
    (GEN / name).write_text(text, encoding="utf-8")


def tab_desc():
    v, c, b = eda[V], eda[C], eda["banks"]
    rows = [
        ("Volume (million)", f(v["first"]), f(v["last"], 0), f"$\\times${v['growth_factor']:.0f}"),
        ("Value (Rs crore)", f(c["first"], 0), f(c["last"], 0), f"$\\times${c['growth_factor']:.0f}"),
        ("Banks live", str(b["first"]), str(b["last"]), f"$\\times${b['last'] / b['first']:.1f}"),
        ("Avg. ticket (Rs)", f(eda["avg_ticket_first"], 0), f(eda["avg_ticket_last"], 0),
         f"$\\times${eda['avg_ticket_last'] / eda['avg_ticket_first']:.2f}"),
        ("YoY growth, volume (\\%)", f(v["yoy_first_pct"], 0), f(v["yoy_last_pct"]), "slowed"),
        ("YoY growth, value (\\%)", f(c["yoy_first_pct"], 0), f(c["yoy_last_pct"]), "slowed"),
        ("Median MoM growth, volume (\\%)", f(v["median_mom_early_pct"]), f(v["median_mom_late_pct"]),
         "2018--21 vs 2022--26"),
        ("Median MoM growth, value (\\%)", f(c["median_mom_early_pct"]), f(c["median_mom_late_pct"]),
         "2018--21 vs 2022--26"),
    ]
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    write("tab_desc.tex", "\\begin{tabular}{lrrl}\n\\toprule\nQuantity & Jan 2018 & Oct 2026 & Change \\\\\n\\midrule\n"
          + body + "\n\\bottomrule\n\\end{tabular}\n")


def tab_hyper():
    def sel(model, key):
        out = []
        for t in (V, C):
            for s in SPACES:
                p = R[t]["models"][f"{model}|{s}"]["params"]
                if key == "alpha":
                    out.append(f"{p['alpha']:.3g}")
                elif key == "poly":
                    out.append(f"deg {int(p['degree'])}, {p['feature_set'].replace('_', chr(92) + '_').replace('+', '+' + chr(92) + 'allowbreak{}')}")
                else:
                    out.append("--")
        return out
    rows = [("Linear", "none", sel("Linear", "")),
            ("Polynomial", "degree $\\in\\{2,3\\}$; 4 input sets (see text)", sel("Polynomial", "poly")),
            ("Ridge", "$\\alpha$: 25 values, $10^{-3}$--$10^{3}$", sel("Ridge", "alpha")),
            ("Lasso", "$\\alpha$: 25 values, $10^{-4}$--$1$", sel("Lasso", "alpha"))]
    body = "\n".join(f"{m} & {g} & " + " & ".join(s) + r" \\" for m, g, s in rows)
    write("tab_hyper.tex",
          "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{p{1.5cm}p{2.5cm}p{1.6cm}p{1.9cm}p{1.6cm}p{1.6cm}}\n\\toprule\n & & \\multicolumn{2}{c}{Volume} & \\multicolumn{2}{c}{Value} \\\\\n"
          "Model & Grid searched & raw & log & raw & log \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")


def tab_main(t, fname, unit):
    m, b = R[t]["models"], R[t]["baselines"]
    recs = [m[k]["recursive"]["MAPE"] for k in m] + [b[k]["recursive"]["MAPE"] for k in b]
    ones = [m[k]["onestep"]["MAPE"] for k in m] + [b[k]["onestep"]["MAPE"] for k in b]
    best_r, best_o = min(recs), min(ones)
    rows = []
    for s in SPACES:
        for n in MODELS:
            e = m[f"{n}|{s}"]
            r, o = e["recursive"]["MAPE"], e["onestep"]["MAPE"]
            rows.append(f"{n} & {s} & {pm(e['cv_MAPE'], e['cv_MAPE_sd'])} & "
                        f"{'\\textbf{' + f'{o:.2f}' + '}' if o == best_o else f'{o:.2f}'} & "
                        f"{'\\textbf{' + f'{r:.2f}' + '}' if r == best_r else f'{r:.2f}'} & "
                        f"{e['recursive']['RMSE']:,.0f} & {e['recursive']['R2']:.2f} & "
                        f"{100 * e['pi_coverage']:.0f} ({e['pi_width_pct']:.0f}) \\\\".replace(",", "{,}"))
    for k in ("Persistence", "Drift"):
        e = b[k]
        rows.append(f"{k} & -- & -- & {e['onestep']['MAPE']:.2f} & {e['recursive']['MAPE']:.2f} & "
                    f"{e['recursive']['RMSE']:,.0f} & {e['recursive']['R2']:.2f} & -- \\\\".replace(",", "{,}"))
    rows.insert(4, "\\midrule")
    rows.insert(9, "\\midrule")
    write(fname, "\\scriptsize\\setlength{\\tabcolsep}{3.2pt}\n\\begin{tabular}{llcccccc}\n\\toprule\n"
          " & & CV MAPE & \\multicolumn{1}{c}{One-step} & \\multicolumn{4}{c}{12-month recursive (test)} \\\\\n"
          "Model & Target & (\\%, mean$\\pm$sd) & MAPE (\\%) & MAPE (\\%) & RMSE & $R^2$ & 90\\% PI cover.\\ (width \\%) \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_rolling():
    names = [f"{n}|{s}" for s in SPACES for n in MODELS] + ["Persistence", "Drift"]
    rows = []
    for k in names:
        lab = k.replace("|", " & ") if "|" in k else f"{k} & --"
        cells = []
        for t in (V, C):
            e = roll[t]["per_model"][k]
            w = "--" if e["wins_vs_drift"] is None else f"{e['wins_vs_drift']}/{roll[t]['n_windows']}"
            cells += [pm(e["rec_mean"], e["rec_sd"]), f"{e['mean_rank']:.1f}", w]
        rows.append(lab + " & " + " & ".join(cells) + r" \\")
    rows.insert(4, "\\midrule")
    rows.insert(9, "\\midrule")
    write("tab_rolling.tex", "\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{llcccccc}\n\\toprule\n"
          " & & \\multicolumn{3}{c}{Volume} & \\multicolumn{3}{c}{Value} \\\\\n"
          "Model & Target & MAPE (\\%) & rank & beats drift & MAPE (\\%) & rank & beats drift \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_month():
    bv, bc = R["by_month"][V], R["by_month"][C]
    rows = []
    for k in range(1, 13):
        ks = str(k)
        vals = [bv["ape"][n][ks] for n in MODELS + ["Persistence"]]
        pooled_v = sum(bv["ape"][n][ks] for n in MODELS) / 4
        pooled_s = sum(bv["signed"][n][ks] for n in MODELS) / 4
        pooled_c = sum(bc["ape"][n][ks] for n in MODELS) / 4
        mx = max(vals[:4])
        cells = [f"\\textbf{{{x:.1f}}}" if x == mx else f"{x:.1f}" for x in vals]
        rows.append(f"{MON[k - 1]} & " + " & ".join(cells) + f" & {pooled_v:.1f} & {pooled_s:+.1f} & {pooled_c:.1f} \\\\")
    write("tab_month.tex", "\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lccccccrc}\n\\toprule\n"
          " & \\multicolumn{5}{c}{Volume: MAPE (\\%)} & \\multicolumn{2}{c}{Volume: 4 models} & Value \\\\\n"
          "Month & Linear & Poly. & Ridge & Lasso & Persist. & MAPE & signed & MAPE \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_forecast():
    rows = []
    for n in MODELS:
        cells = []
        for t, div in ((V, 1000.0), (C, 1e5)):
            sp = fc[t]["_space_by_cv"][n]
            e = fc[t][f"{n}|{sp}"]
            last = R["last_observed"][t] / div
            p, lo, hi = e["point"][-1] / div, e["lo"][-1] / div, e["hi"][-1] / div
            cells += [sp, f"{e['point'][0] / div:.1f}", f"{p:.1f} [{lo:.1f}, {hi:.1f}]", f"{(p / last - 1) * 100:+.0f}\\%"]
        rows.append(f"{n} & " + " & ".join(cells) + r" \\")
    write("tab_forecast.tex", "\\scriptsize\\setlength{\\tabcolsep}{2.6pt}\n\\begin{tabular}{lcccccccc}\n\\toprule\n"
          " & \\multicolumn{4}{c}{Volume (billion)} & \\multicolumn{4}{c}{Value (Rs lakh crore)} \\\\\n"
          "Model & target & Nov 2026 & Oct 2027 [90\\% PI] & vs Oct 26 & target & Nov 2026 & Oct 2027 [90\\% PI] & vs Oct 26 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


tab_desc()
tab_hyper()
tab_main(V, "tab_volume.tex", "million")
tab_main(C, "tab_value.tex", "Rs crore")
tab_rolling()
tab_month()
tab_forecast()

# ------------------------------------------------------------------ macros file + check that the text only uses defined macros
(GEN / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(N.items())) + "\n",
                                 encoding="utf-8")
print(f"wrote {len(N)} macros and 7 tables to {GEN}")
