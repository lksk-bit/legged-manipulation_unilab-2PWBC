"""Regenerate the README chart with uv run --with matplotlib docs/plot_backend_throughput.py."""

import re
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def read_rates(path):
    pattern = r"^\| (\w+) \| ([\d,]+) \| ([\d,]+) \| ([\d.]+) → ([\d.]+) \|$"
    rows = re.findall(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)
    assert len(rows) == 4 and {row[0] for row in rows} == {"MJWarp", "MtxWarp", "MotrixSim", "MuJoCo"}, path
    rates = {}
    for name, small, large, it_small, it_large in rows:
        steps = (int(small.replace(",", "")), int(large.replace(",", "")))
        # Collection alternates between two and three real steps per environment.
        for total, envs, iters in zip(steps, (2048, 4096), (it_small, it_large)):
            assert abs(total / (envs * 2.5) - float(iters)) < 0.0051, (path, name)
        rates[name] = (steps, (float(it_small), float(it_large)))
    throughput_4096 = [steps[1] for steps, _ in rates.values()]
    assert throughput_4096 == sorted(throughput_4096, reverse=True), path
    return rates


def main():
    rates = read_rates(ROOT / "README.md")
    assert rates == read_rates(ROOT / "README_zh.md"), "README throughput tables differ"
    ink, muted, accent = "#182D3A", "#516B82", "#007B70"
    fig, ax = plt.subplots(figsize=(9.8, 4.1))
    fig.subplots_adjust(left=0.14, right=0.90, bottom=0.18, top=0.78)
    fig.text(0.025, 0.89, "L1-W training throughput", size=19, weight="bold", color=ink)

    for row, (steps, iterations) in enumerate(rates.values()):
        ax.hlines(row, *steps, color="#9FBFBC", lw=3, zorder=2)
        for idx, (step_rate, iter_rate) in enumerate(zip(steps, iterations)):
            color = (muted, accent)[idx]
            align = ("right", "left")[idx]
            offset = (-9, 9)[idx]
            label = ("2,048 envs", "4,096 envs")[idx] if row == 0 else None
            ax.scatter(step_rate, row, s=65, color=("white", accent)[idx],
                       edgecolor=color, linewidth=1.8, label=label, zorder=3)
            ax.annotate(f"{step_rate / 1000:.1f}k", (step_rate, row), (offset, 2),
                        textcoords="offset points", ha=align, va="bottom",
                        fontsize=11, weight="bold", color=color)
            ax.annotate(f"{iter_rate:.2f} iter/s", (step_rate, row), (offset, -2),
                        textcoords="offset points", ha=align, va="top", fontsize=9, color=color)
        ax.text(1.01, row, f"+{(steps[1] / steps[0] - 1):.0%}",
                transform=ax.get_yaxis_transform(), va="center", color=ink, size=10)
    ax.text(1.01, 1.02, "Gain", transform=ax.transAxes, color=muted, size=10)

    ax.set(ylim=(len(rates) - 0.5, -0.5), xlim=(0, 114000))
    ax.set_yticks(range(len(rates)), labels=list(rates), weight="bold", color=ink)
    ax.set_xticks(range(0, 100001, 25000), ["0", "25k", "50k", "75k", "100k"])
    ax.set_xlabel("Real environment steps/s", loc="left", color=ink, labelpad=7)
    ax.tick_params(axis="x", colors=muted, labelsize=9)
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#E4EAED", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.legend(loc="upper right", bbox_to_anchor=(0.98, 0.97), ncol=2, frameon=False,
               handletextpad=0.25, columnspacing=0.9, labelcolor=ink)
    fig.savefig(ROOT / "docs/media/backend-throughput.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
