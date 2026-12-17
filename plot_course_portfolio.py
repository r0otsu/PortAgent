"""Plot the three course experiments from saved backtests, without API calls."""
import json
from portfolio_course import market, MarketEnv, FEE, metrics as calculate_metrics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "figures"
BASE = RESULTS / "experiment1"
MODELS = {
    "DeepSeek-Flash": BASE / "djia/llm",
    "Kimi K2.6": RESULTS / "experiment2_kimi/djia/llm",
    "Qwen-Plus": RESULTS / "experiment2_qwen/djia/llm",
}
COLORS = dict(zip(
    ["DeepSeek-Flash", "Kimi K2.6", "Qwen-Plus", "DDPG", "TD3", "PPO",
     "Equal weight", "Min. variance", "DJIA", "Buy and hold"],
    ["#1649ad", "#cb5315", "#007c70", "#007c70", "#9658a0", "#c65017",
     "#8a7420", "#5b88a6", "#394559", "#007c70"]))
DOW = {"DeepSeek-Flash":"llm", "DDPG":"ddpg_s42_100000", "TD3":"td3_s42_100000",
       "PPO":"ppo_s42_100000", "Equal weight":"equal", "Min. variance":"minvar", "DJIA":"index"}
SIX = {k:DOW[k] for k in ["DeepSeek-Flash","PPO","Equal weight"]}
SIX["Buy and hold"] = "hold"


def experiment_path(name):
    """Resolve Experiment 3 outputs independently from Experiment 1."""
    return RESULTS / "experiment3" / "six" / name


def read_table(path):
    data = pd.read_csv(path, index_col=0, parse_dates=True)
    if not (data.index.is_unique and data.index.is_monotonic_increasing and
            np.isfinite(data.to_numpy()).all()):
        raise ValueError(f"Invalid dates or nonfinite values in {path}")
    return data


def curves(paths):
    table = pd.DataFrame({k:read_table(v/"equity.csv")["account_value"] for k,v in paths.items()})
    if table.isna().any().any() or not np.allclose(table.iloc[0], 1e6):
        raise ValueError("Check dates and initial capital")
    return table


STYLES = {
    "DeepSeek-Flash": "-", "Kimi K2.6": "--", "Qwen-Plus": "-.",
    "DDPG": (0, (5, 1.6)), "TD3": "-.", "PPO": (0, (3, 1.4)),
    "Equal weight": (0, (1, 1.3)), "Min. variance": (0, (6, 2, 1, 2, 1, 2)),
    "DJIA": (0, (8, 2.5)), "Buy and hold": "-.",
}


def chart(pdf, filename, data, mode, axis=None):
    # 180 mm wide at final print size. Captions belong in the manuscript.
    if axis is None:
        fig, ax = plt.subplots(figsize=(180/25.4, 93.4/25.4))
        fig.subplots_adjust(left=.103, right=.977, bottom=.17,
                            top=.825 if len(data.columns) > 4 else .88)
    else:
        ax = axis
    if mode == "return":
        series = data / data.iloc[0] - 1
        ylabel = "Cumulative return (%)"
    elif mode == "drawdown":
        series = data / data.cummax() - 1
        ylabel = "Drawdown (%)"
        ax.set_ylim(min(-.12, series.min().min() * 1.05), .004)
    elif mode == "turnover":
        series = data.rolling(20, min_periods=20).mean()
        ylabel = "Gross turnover (%)"
        ax.set_yticks(np.arange(0, series.max().max() + .02, .02))
    else:
        series = data.rolling(10, min_periods=1).mean()
        ylabel = "Target equity exposure (%)"
        ax.set_ylim(-.02, 1.02)
    ax.axhline(0, color=".55", lw=.5)
    for i, label in enumerate(series):
        ax.plot(series.index, series[label], color=COLORS[label],
                lw=1.05 if label in MODELS else .85, ls=STYLES[label],
                label=label, zorder=10-i)
    ax.set_xlim(series.index[0].replace(day=1), series.index[-1]+pd.offsets.MonthEnd(0))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=""))
    ax.set_xlabel("Date", labelpad=4)
    ax.set_ylabel(ylabel, labelpad=5)
    ax.grid(axis="y", color=".87", linewidth=.4)
    ax.set_axisbelow(True)
    ax.tick_params(direction="in", length=3, width=.6, pad=4)
    if axis is not None:
        return
    legend = ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.025),
                       ncol=min(4, len(series.columns)), frameon=False,
                       handlelength=3, columnspacing=1.45, handletextpad=.55,
                       borderaxespad=0, labelspacing=.45)
    for line in legend.get_lines():
        line.set_linewidth(1.25)
    save_plot(fig, pdf, filename)
    print(filename, len(series), series.min().min(), series.max().max())


def save_plot(fig, pdf, filename):
    fig.savefig(OUT/f"{filename}.png", dpi=600)
    fig.savefig(OUT/f"{filename}.pdf")
    if pdf is not None:
        pdf.savefig(fig)
    plt.close(fig)


def risk_return(pdf, filename, data):
    returns = data.pct_change(fill_method=None).iloc[1:]
    metrics = pd.DataFrame({
        "annualized_volatility_pct": 100 * returns.std(ddof=1) * np.sqrt(252),
        "annualized_return_pct": 100 * ((data.iloc[-1]/data.iloc[0]) ** (252/len(returns)) - 1)
    })
    metrics.to_csv(OUT/f"{filename}.csv", index_label="strategy")
    fig, ax = plt.subplots(figsize=(180/25.4, 93.4/25.4))
    fig.subplots_adjust(left=.103, right=.977, bottom=.17, top=.88)
    groups = [
        ("LLM agent", ["DeepSeek-Flash"], "o", "#1649ad"),
        ("Deep reinforcement learning", ["PPO", "TD3", "DDPG"], "^", "#be4e12"),
        ("Traditional strategies", ["Equal weight", "Min. variance"], "s", "#007c70"),
        ("Market benchmark", ["DJIA"], "D", "#485263"),
    ]
    offsets = {"DJIA": (-15, 10), "DDPG": (9, 10), "TD3": (12, -8),
               "Equal weight": (-12, -14), "Min. variance": (-6, 0), "PPO": (-7, 0)}
    for group, names, marker, color in groups:
        xy = metrics.loc[names].to_numpy()
        ax.scatter(*xy.T, marker=marker, s=29, color=color, label=group,
                   edgecolors="white", linewidths=.5, zorder=3)
        for name, point in zip(names, xy):
            dx, dy = offsets.get(name, (6, 0))
            ax.annotate(name, point, xytext=(dx, dy), textcoords="offset points",
                        ha="left" if dx > 0 else "right", va="center", fontsize=8.5,
                        arrowprops=dict(arrowstyle="-", lw=.5, color=".45", shrinkB=4)
                        if dy else None)
    ax.set_xlim(14, max(33, metrics.iloc[:,0].max()+4))
    ax.set_ylim(min(0, metrics.iloc[:,1].min()-2), metrics.iloc[:,1].max()+2)
    ax.set_xlabel("Annualized volatility (%)", labelpad=4)
    ax.set_ylabel("Annualized return (%)", labelpad=5)
    ax.tick_params(direction="in", length=3, width=.6, pad=4)
    ax.grid(color=".88", linewidth=.4)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.025), ncol=4,
              frameon=False, borderaxespad=0, handletextpad=.25, columnspacing=1.3)
    save_plot(fig, pdf, filename)


def main():
    OUT.mkdir(exist_ok=True)
    dow = curves({k:BASE/"djia"/v for k,v in DOW.items()})
    six = curves({k:experiment_path(v) for k,v in SIX.items()})
    llms = curves(MODELS)
    if not (dow.index.equals(six.index) and dow.index.equals(llms.index)):
        raise ValueError("Experiments have different trading calendars")
    tables = {}
    for prefix, data in [("1_djia", dow), ("2a_llms", llms), ("3_six", six)]:
        tables[prefix] = pd.DataFrame({k: calculate_metrics(v) for k,v in data.items()}).T
    names, dates, cube = market("djia")
    if not dates[-len(llms):].equals(llms.index):
        raise ValueError("Replay dates do not match saved results")
    exposures, turnover, behavior = {}, {}, {}
    for name,folder in MODELS.items():
        weights = read_table(folder/"decisions.csv")
        if not weights.index.equals(llms.index[:-1]) or weights.shape[1]!=30:
            raise ValueError(f"Check decisions for {name}")
        if list(weights.columns) != names:
            raise ValueError("Unexpected ticker order")
        env = MarketEnv(cube[-len(llms):])
        env.reset()
        gross, fees = [], []
        # Restore the original policy precision before rounding to whole shares.
        for i, action in enumerate(weights.to_numpy(dtype=np.float32)):
            open_nav = env.cash + env.shares @ env.x[i+1,:,0]
            *_, info = env.step(action)
            fees.append(info["fee"])
            gross.append(info["fee"] / FEE / open_nav)
            if abs(env.value - llms[name].iloc[i+1]) > .01:
                raise ValueError(f"Replay mismatch {name} {i}")
        recorded = pd.read_csv(folder/"metrics.csv").transaction_cost.iloc[0]
        if abs(sum(fees)-recorded) > .01:
            raise ValueError(f"Fee mismatch {name}")
        exposures[name] = (weights.clip(0,1) * (env.x[:-1,:,1]>0)).sum(axis=1).clip(upper=1)
        turnover[name] = pd.Series(gross, index=llms.index[1:])
        rows = [json.loads(line) for line in (folder/"responses.jsonl").read_text().splitlines()]
        if not pd.DatetimeIndex([r["date"] for r in rows]).equals(weights.index):
            raise ValueError("Response log dates differ from decisions")
        behavior[name] = dict(mean_exposure=exposures[name].mean(), daily_gross_turnover=np.mean(gross),
                              trading_days=np.count_nonzero(gross), fees_usd=sum(fees),
                              tokens=sum(r["usage"]["total_tokens"] for r in rows),
                              seconds_per_decision=np.mean([r["seconds"] for r in rows]))
    tables["2b_behavior"] = pd.DataFrame(behavior).T
    for key, frame in tables.items():
        frame.to_csv(OUT/f"table_{key}.csv", index_label="strategy")
        print(key, frame.to_string())
    pd.DataFrame(turnover).to_csv(OUT/"daily_gross_turnover.csv", index_label="execution_date")
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 8, "axes.labelsize": 9,
        "legend.fontsize": 8, "axes.linewidth": .6, "pdf.fonttype": 42,
    })
    panels = [
        ("01_djia", dow, "return"),
        ("02_risk_return", dow, "scatter"),
        ("03_llm_returns", llms, "return"),
        ("04_drawdown", llms, "drawdown"),
        ("05_exposure", pd.DataFrame(exposures), "exposure"),
        ("06_turnover", pd.DataFrame(turnover), "turnover"),
        ("07_six", six, "return"),
    ]
    for start, stem in [(2, "03_04_performance"), (4, "05_06_behavior")]:
        fig, axes = plt.subplots(2, 1, figsize=(180/25.4, 5.0), sharex=True)
        fig.subplots_adjust(left=.105, right=.978, top=.91, bottom=.12, hspace=.13)
        for ax, panel in zip(axes, panels[start:start+2]):
            chart(None, *panel, axis=ax)
        axes[0].set_xlabel("")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                   ncol=3, frameon=False, handlelength=3)
        save_plot(fig, None, stem)
    with PdfPages(OUT/"portfolio_figures.pdf") as pdf:
        for name, data, mode in panels:
            if mode == "scatter":
                risk_return(pdf, name, data)
            else:
                chart(pdf, name, data, mode)
    preview = Image.new("RGB",(1632,10+427*((len(panels)+1)//2)),"#dfe6ed")
    for i,panel in enumerate(panels):
        with Image.open(OUT/f"{panel[0]}.png") as img:
            preview.paste(img.resize((804,417),Image.Resampling.LANCZOS),
                          (8+812*(i%2),10+427*(i//2)))
    preview.save(OUT/"preview.png")
    preview.crop((0, 854, 1632, 1291)).save(OUT/"preview_05_06.png")


if __name__ == "__main__":
    main()
