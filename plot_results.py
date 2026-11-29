from pathlib import Path
import csv
import os
import matplotlib.pyplot as plt
import numpy as np

def plot_results(directory):
    def table(name):
        with (directory/name).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    means=table("summary.csv")
    pairs=table("paired.csv")
    articles=table("articles.csv")
    plots=directory/"figures"
    plots.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ("svg","png"):
            fig.savefig(plots/(name+"."+ext),dpi=180,bbox_inches="tight")
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.2,3.4))
    validation=[r for r in means if r["split"]=="validation"]
    baseline=next(float(r["loss"]) for r in validation if r["variant"]=="Baseline")
    for variant,marker in (("Early","o"),("Late","s")):
        values=sorted((100*float(r["rate"]),float(r["loss"])) for r in validation if r["variant"]==variant)
        ax.plot([0]+[p for p,x in values],[baseline]+[x for p,x in values],marker=marker,label=variant)
    ax.set(xlabel="Маска внутри выбранных матриц, %",ylabel="Потеря на токен",xticks=[0,25,50])
    ax.grid(axis="y",alpha=.25)
    ax.legend()
    save(fig,"loss_by_rate")
    fig,ax=plt.subplots(figsize=(7.2,3))
    for i,r in enumerate(pairs):
        m,lo,hi=map(float,(r["mean"],r["low"],r["high"]))
        ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt="o",color="#285675",capsize=4)
    ax.set_yticks(range(len(pairs)),[r["split"]+" · "+str(round(100*float(r["rate"])))+"%" for r in pairs])
    ax.axvline(0,color="gray",linestyle="--")
    ax.set_xlabel("Парная разность потерь Early − Late, 95% интервал")
    save(fig,"paired_intervals")
    fig,ax=plt.subplots(figsize=(7.2,3.2))
    for split in ("validation","test"):
        data={v:{r["article"]:float(r["loss"]) for r in articles if r["variant"]==v and
                 r["rate"]=="0.5" and r["split"]==split} for v in ("Early","Late")}
        gaps=sorted(x-data["Late"][k] for k,x in data["Early"].items())
        ax.plot(np.arange(1,len(gaps)+1),gaps,label=split)
    ax.axhline(0,color="gray",linewidth=.8)
    ax.set(xlabel="Порядковый номер статьи после сортировки",ylabel="Потеря Early − Late")
    ax.legend()
    save(fig,"article_gaps")

if __name__=="__main__":
    plot_results(Path(os.environ.get("PRUNING_OUT","results")))
