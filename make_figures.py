"""Make the results table and both plots from the saved results.

Run this after final_test.py and analyse_failures.py:
    python make_figures.py
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")  # draw straight to a file, without opening a window
import matplotlib.pyplot as plt
import numpy as np

import config

BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
LIGHT_GREY = "#bdbdbd"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "svg.fonttype": "none",
                     "svg.hashsalt": "fixed"})

ROW_NAMES = {
    "mean_baseline": "Mean baseline",
    "ridge_shuffled": "Ridge, shuffled control",
    "ridge_averaged": "**Ridge, repeats averaged**",
    "ridge_single_trial": "Ridge, single trials",
}


def summarise(scores):
    """Return the mean and standard deviation over the draws, in percent."""
    return 100 * np.mean(scores), 100 * np.std(scores, ddof=1)


def make_table(report):
    """Write the results table for the model trained on the most sessions."""
    main_result = report["session_counts"][-1]
    lines = [
        f"Trained on {main_result['sessions']} sessions "
        f"({main_result['training_trials']:,} trials).",
        "",
        "| Model | Top-1 out of 300 | Spread over 30 draws |",
        "|---|---|---|",
        f"| Chance | {100 * report['chance']:.2f}% | |",
    ]
    for key, name in ROW_NAMES.items():
        mean, spread = summarise(main_result["draw_scores"][key])
        lines.append(f"| {name} | {mean:.2f}% | ± {spread:.2f} |")
    lines += ["", "The spread shows how much the score depends on which 300 photos are drawn.",
              "It does not show how results would vary between people."]
    config.RESULTS_TABLE_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def make_sessions_plot(report):
    """Draw accuracy against the number of training sessions."""
    counts = report["session_counts"]
    sessions = [item["sessions"] for item in counts]
    figure, axis = plt.subplots(figsize=(8, 4.8))

    for key, label, colour in [("ridge_averaged", "Three viewings averaged", BLUE),
                               ("ridge_single_trial", "One viewing", ORANGE)]:
        summary = [summarise(item["draw_scores"][key]) for item in counts]
        means = np.array([mean for mean, _ in summary])
        spreads = np.array([spread for _, spread in summary])
        axis.fill_between(sessions, means - spreads, means + spreads,
                          color=colour, alpha=0.15, linewidth=0)
        axis.plot(sessions, means, color=colour, linewidth=2, marker="o", markersize=8,
                  markeredgecolor="white", markeredgewidth=1.5)
        axis.annotate(f"{label}\n{means[-1]:.1f}%", (sessions[-1], means[-1]), xytext=(12, 0),
                      textcoords="offset points", va="center", color=INK)

    chance = 100 * report["chance"]
    axis.axhline(chance, color=GREY, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    axis.annotate(f"Chance\n{chance:.2f}%", (sessions[-1], chance), xytext=(26, 0),
                  textcoords="offset points", va="center", color=GREY)

    # Each step roughly doubles the data, so a log scale spaces the points evenly.
    axis.set_xscale("log")
    axis.set_xticks(sessions, [str(count) for count in sessions])
    axis.minorticks_off()
    axis.set_ylim(bottom=-1)
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    axis.set_xlabel("Training sessions (log scale)", color=GREY)
    axis.set_ylabel("Right photo ranked first, out of 300", color=GREY)
    axis.set_title("Accuracy on held-out photos, by amount of training data",
                   loc="left", color=INK, fontsize=13, pad=14)
    axis.grid(axis="y", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=GREY, length=0)
    figure.text(0.01, 0.01, "One participant (subj01). Shading: ±1 standard deviation over "
                "30 random sets of 300 photos.", fontsize=9, color=GREY)
    figure.subplots_adjust(left=0.1, right=0.76, top=0.88, bottom=0.2)

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.SESSIONS_FIGURE_FILE, metadata={"Date": None})
    plt.close(figure)


def make_rank_plot(summary):
    """Draw where the right photo landed in the ranking, beside random guessing."""
    names = [str(first) if first == last else f"{first}–{last}"
             for first, last in summary["place_groups"]]
    positions = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for offset, key, label, colour in [(-0.2, "share_in_group", "Ridge", BLUE),
                                       (0.2, "share_in_group_if_guessing", "Guessing", LIGHT_GREY)]:
        shares = 100 * np.array(summary[key])
        bars = axis.bar(positions + offset, shares, width=0.37, color=colour, label=label)
        labels = [f"{share:.0f}%" if share >= 1 else f"{share:.1f}%" for share in shares]
        axis.bar_label(bars, labels, padding=3, color=INK, fontsize=10)
    axis.set_xticks(positions, names)
    axis.set_yticks([])
    axis.set_xlabel("Place of the right photo among 300 (groups are not equally wide)", color=GREY)
    axis.set_title("Where the right photo landed in the ranking (share of answers)", loc="left", color=INK,
                   fontsize=13, pad=14)
    axis.legend(frameon=False, loc="upper center", ncols=2, labelcolor=INK)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=GREY, length=0)
    figure.text(0.01, 0.01, "One participant (subj01), held-out photos, three viewings averaged, "
                "30 draws.", fontsize=9, color=GREY)
    figure.subplots_adjust(left=0.04, right=0.97, top=0.88, bottom=0.2)
    figure.savefig(config.RANK_FIGURE_FILE, metadata={"Date": None})
    plt.close(figure)


def main():
    """Make the table and the plots. Every number comes from the results files."""
    report = json.loads(config.TEST_RESULTS_FILE.read_text())
    make_table(report)
    make_sessions_plot(report)
    print(config.RESULTS_TABLE_FILE.read_text(encoding="utf-8"))
    print(f"Saved {config.SESSIONS_FIGURE_FILE}")
    if config.FAILURE_SUMMARY_FILE.exists():
        make_rank_plot(json.loads(config.FAILURE_SUMMARY_FILE.read_text()))
        print(f"Saved {config.RANK_FIGURE_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
