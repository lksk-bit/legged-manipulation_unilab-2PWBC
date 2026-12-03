"""Regenerate the README chart with uv run --with matplotlib docs/plot_backend_throughput.py."""

import re
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def read_rates(path):
    text = path.read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\w+) \| ([\d.]+) \| ([\d,]+) \|$", text, re.MULTILINE)
    rates = {name: (float(iters), int(steps.replace(",", ""))) for name, iters, steps in rows}
    assert set(rates) == {"MJWarp", "MtxWarp", "MotrixSim", "MuJoCo"}, path
    iterations, steps = rates["MJWarp"]
    assert re.search(rf"\*\*{re.escape(f'{iterations:.1f}')} (?:iterations/s|轮/秒)\*\*", text), path
    assert re.search(rf"\*\*{steps:,} (?:real environment steps/s|个真实环境步/秒)\*\*", text), path
    return rates


def main():
    rates = read_rates(ROOT / "README.md")
    assert rates == read_rates(ROOT / "README_zh.md"), "README throughput tables differ"
    fig, ax = plt.subplots(figsize=(8.3, 3.4), layout="constrained")
    for i, (name, (iterations, steps)) in enumerate(rates.items()):
        color = "#17675f" if name in {"MJWarp", "MtxWarp"} else "#54728b"
        ax.barh(i, steps, height=0.55, color=color, zorder=3)
        ax.text(steps + 850, i, f"{steps:,}  ·  {iterations:.1f} iter/s",
                va="center", size=10, color="#243742")
    ax.set_yticks(range(len(rates)), labels=list(rates))
    ax.invert_yaxis()
    ax.set_xlim(0, 72500)
    ax.set_xticks([0, 15000, 30000, 45000, 60000], ["0", "15k", "30k", "45k", "60k"])
    ax.set_xlabel("Real environment steps per second", loc="left", labelpad=8)
    fig.suptitle("L1-W training throughput", x=0.02, ha="left", weight="bold", size=16)
    ax.set_title("MJWarp averaged over 20,000 iterations   ·   Other backends measured at steady state",
                 loc="left", fontsize=10, pad=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="x", color="#e4e9ea")
    fig.savefig(ROOT / "docs/media/backend-throughput.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
