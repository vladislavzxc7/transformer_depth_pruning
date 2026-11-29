"""Paired article-level analysis for the Early/Late depth-pruning experiment."""
import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

COLORS = {"Early": "#21658a", "Late": "#b8522d", "Baseline": "#333333"}


def read_table(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def bootstrap(values, indices):
    """Every column resamples a whole article; keep the same paired draws."""
    values = np.asarray(values, dtype=float)
    lo, hi = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return float(values.mean()), float(lo), float(hi)


def interval_rows(directory):
    raw = read_table(directory / "articles.csv")
    tables = {}
    for row in raw:
        key = (row["split"], row["variant"], float(row["rate"]))
        articles = tables.setdefault(key, {})
        if row["article"] in articles:
            raise ValueError(f"Duplicate article: {key}, {row['article']}")
        articles[row["article"]] = (float(row["loss"]), int(row["hits"])/int(row["n"]))
    splits = list(dict.fromkeys(key[0] for key in tables))
    rates = sorted({key[2] for key in tables if key[2] > 0})
    records, individual = [], {}
    for split in splits:
        base = tables[(split, "Baseline", 0.)]
        ids = list(base)
        baseline = np.array([base[article] for article in ids])
        indices = np.random.default_rng(2026).integers(len(ids), size=(10000,len(ids)))
        def add(metric, variant, rate, values):
            m, lo, hi = bootstrap(values, indices)
            records.append(dict(split=split, metric=metric, variant=variant, rate=rate,
                                mean=m, low=lo, high=hi, articles=len(ids)))
        add("loss","Baseline",0.,baseline[:,0])
        add("accuracy","Baseline",0.,baseline[:,1])
        add("delta_loss","Baseline",0.,np.zeros(len(ids)))
        for rate in rates:
            loss = {}
            for variant in ("Early","Late"):
                rows = tables[(split,variant,rate)]
                if rows.keys() != base.keys():
                    raise ValueError(f"Different articles in {split}/{variant}/{rate}")
                values = np.array([rows[article] for article in ids])
                loss[variant] = values[:,0]
                add("loss", variant, rate, values[:,0])
                add("accuracy", variant, rate, values[:,1])
                add("delta_loss", variant, rate, values[:,0]-baseline[:,0])
            gaps = loss["Early"]-loss["Late"]
            add("early_minus_late","Pair",rate,gaps)
            individual[split,rate] = gaps
    return records, individual, splits, rates


def plot_results(directory):
    directory = Path(directory)
    records,individual,splits,rates = interval_rows(directory)
    with (directory/"metric_intervals.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=records[0]); writer.writeheader(); writer.writerows(records)
    figures = directory/"figures"
    figures.mkdir(exist_ok=True)
    def panels():
        fig, axes = plt.subplots(1,len(splits),figsize=(5.1*len(splits),3.45),sharey=True,squeeze=False)
        return fig,axes[0]
    def save(fig,name):
        fig.tight_layout()
        for ext in ("png","svg"):
            fig.savefig(figures/f"{name}.{ext}",bbox_inches="tight",dpi=200)
        plt.close(fig)
    def trace(ax, rows, color, marker, label):
        x=np.array([r["rate"]*100 for r in rows]); y=np.array([r["mean"] for r in rows])
        lo=np.array([r["low"] for r in rows]); hi=np.array([r["high"] for r in rows])
        ax.plot(x,y,marker=marker,lw=1.8,ms=4,color=color,label=label)
        ax.vlines(x,lo,hi,color=color,lw=1.2)
        ax.fill_between(x,lo,hi,color=color,alpha=.12)
    for metric,name,ylabel,limit in (
        ("loss","loss_by_rate","Потеря на токен",1.),
        ("accuracy","accuracy_by_rate","Доля верных первых прогнозов",1.),
        ("delta_loss","delta_loss","Изменение потери относительно Baseline",1.),
        ("early_minus_late","paired_intervals","Разность потерь Early − Late",1.),
        ("early_minus_late","paired_low_rates","Разность потерь Early − Late",.3)):
        fig,axes=panels()
        for ax,split in zip(axes,splits):
            sub=[x for x in records if x["split"]==split and x["metric"]==metric and x["rate"]<=limit]
            ax.set_title(f"{split} · {sub[0]['articles']} статей")
            if metric=="early_minus_late":
                ax.axhline(0,color="gray",ls="--",lw=1)
                trace(ax,sub,"#315c6f","o","Early − Late")
            else:
                base=next(x for x in sub if x["variant"]=="Baseline")
                ax.axhline(base["mean"],color="#777777",ls="--",lw=1,label="Baseline")
                for variant,marker in (("Early","o"),("Late","s")):
                    trace(ax,[base]+[x for x in sub if x["variant"]==variant],COLORS[variant],marker,variant)
                ax.legend(frameon=False,fontsize=9)
            if metric=="accuracy": ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_xlabel("Доля маски в выбранных матрицах, %")
            ax.set_xticks([0]+[round(100*r) for r in rates if r<=limit])
            ax.grid(axis="y",alpha=.2)
            ax.spines[["top","right"]].set_visible(False)
        axes[0].set_ylabel(ylabel)
        save(fig,name)
    if .5 in rates:
        fig,axes=panels()
        for ax,split in zip(axes,splits):
            gaps=np.sort(individual[split,.5])
            ax.scatter(np.arange(1,len(gaps)+1),gaps,s=12,color="#21658a")
            ax.axhline(0,color="gray",ls="--",lw=1)
            ax.set(xlabel="Номер статьи после сортировки",title=split)
        axes[0].set_ylabel("Разность потерь Early − Late при 50%")
        save(fig,"article_gaps")


def plot_weight_norms(summary, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
    for variant, color in [("Early", "#21658a"), ("Late", "#b8522d")]:
        rows = [r for r in summary if r["variant"] == variant]
        x = [0] + [float(r["rate"])*100 for r in rows]
        for ax, key, scale in zip(axes, ["removed_norm","relative_norm"], [1,100]):
            ax.plot(x, [0] + [float(r[key])*scale for r in rows], "o-",label=variant,color=color)
            ax.set_xlabel("Доля выбранных весов, %")
            ax.set_xticks(range(0,71,10))
    for ax, label in zip(axes, ["Удалённая норма Фробениуса","Доля исходной нормы, %"]):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    directory = Path(out)/"figures"
    directory.mkdir(exist_ok=True)
    for ext in ["png","svg"]:
        fig.savefig(directory/("weight_norms."+ext),dpi=200,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",default=os.environ.get("PRUNING_OUT","results_extended"))
    directory = Path(parser.parse_args().directory)
    plot_results(directory)
    if (directory/"weight_norms.csv").is_file():
        plot_weight_norms(read_table(directory/"weight_norms.csv"), directory)
