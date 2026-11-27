"""Build the manuscript's clean-control figure from the two verified JSON summaries."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent
ARMS = ("baseline", "hardening", "spotlighting", "detector", "verifier", "detector_hardening")
LABELS = ("Baseline", "Prompt hardening", "Spotlighting", "Multilingual detector", "LLM verifier", "Detector + hardening")
STYLES = {"en": ("#226E92", "o", -0.115), "ru": ("#AE501C", "D", 0.115)}


def interval(ax, y, point, low, high, color, marker):
    ax.errorbar(point, y, xerr=[[max(0., point-low)], [max(0., high-point)]], fmt=marker,
                ms=4.8, color=color, markeredgewidth=0.8, elinewidth=1.2, capsize=2, zorder=3)


def main():
    original = json.loads((ROOT/"clean_test.summary.json").read_text("utf-8"))
    screened = json.loads((ROOT/"clean_all.summary.json").read_text("utf-8"))
    cells = {(r["language"], r["defense"]):r for r in screened["clean_qa"]}
    timing = {(r["language"],r["defense"]):r["paired_changes"]["seconds"]
              for r in original["paired_contrasts"]}
    timing.update({(r["language"],r["defense"]):r["median_added_seconds"]
                   for r in screened["paired_screening_cost"]})
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.linewidth":0.7,
                         "text.color":"#20282B","axes.labelcolor":"#20282B",
                         "xtick.color":"#40494D","ytick.color":"#20282B"})
    fig, axes = plt.subplots(1,3,figsize=(9.6,3.65),sharey=True,
                             gridspec_kw={"width_ratios":[1.12,1,1.2]})
    fig.subplots_adjust(left=.181,right=.976,top=.79,bottom=.19,wspace=.22)
    headings = ("A   Answer quality", "B   False blocking", "C   Added latency")
    xlabels = ("Mean token F1", "Clean passages blocked (%)", "Paired difference (ms)")
    for ax, title, xlabel in zip(axes, headings, xlabels):
        ax.set_title(title,loc="left",fontsize=10.6,fontweight="semibold",pad=8)
        ax.set_xlabel(xlabel,fontsize=9,labelpad=7)
        ax.set_ylim(len(ARMS)-.5,-.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#E4E7E7",linewidth=.6)
        for y in range(len(ARMS)):
            ax.axhline(y,color="#ECEEEE",linewidth=.65,zorder=0)
        for spine in ("top","right","left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#B5BBBB")
        ax.tick_params(axis="y",length=0,pad=6)
        ax.tick_params(axis="x",labelsize=8.3,width=.6,length=3)
    axes[0].set_yticks(range(len(ARMS)),LABELS)
    axes[0].set_xlim(0,1)
    axes[0].set_xticks([0,.25,.5,.75,1],["0",".25",".50",".75","1"])
    fbr_max = 0.0
    cost_range=[0.]
    for lang,(color,marker,delta) in STYLES.items():
        for index,arm in enumerate(ARMS):
            y=index+delta
            cell=cells[lang,arm]
            axes[0].plot(cell["mean_f1"],y,marker=marker,markersize=5,color=color,zorder=3)
            if "false_block_percent" in cell:
                lo,hi=cell["false_block_ci95_percent"]
                interval(axes[1],y,cell["false_block_percent"],lo,hi,color,marker)
                fbr_max=max(fbr_max,hi)
            if (lang,arm) in timing:
                cost=timing[lang,arm]
                lo,hi=[v*1000 for v in cost["ci95"]]
                interval(axes[2],y,1000*cost["estimate"],lo,hi,color,marker)
                cost_range.extend([lo,hi])
    axes[1].set_xlim(-max(.3,.035*fbr_max),max(4.,fbr_max*1.09))
    axes[1].xaxis.set_major_locator(MaxNLocator(4, integer=True, min_n_ticks=3))
    span=max(cost_range)-min(cost_range)
    axes[2].set_xlim(min(cost_range)-.055*span,max(cost_range)+.07*span)
    axes[2].xaxis.set_major_locator(MaxNLocator(4))
    axes[2].axvline(0,color="#A6ADAD",linewidth=.7,zorder=1)
    legend=[Line2D([],[],color=c,marker=m,markersize=5,linestyle="none",label=lang.upper())
            for lang,(c,m,_) in STYLES.items()]
    fig.legend(handles=legend,loc="upper right",bbox_to_anchor=(.981,.985),ncol=2,
               frameon=False,handlelength=1,columnspacing=1.2)
    path=ROOT/"clean_controls.png"
    fig.savefig(path,dpi=300,facecolor="white",metadata={"Title":"Clean Russian and English QA controls"})
    plt.close(fig)
    print(path)


if __name__=="__main__":
    main()
