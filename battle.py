"""Локальное сравнение SA, PL и SA + PL на одинаковых наборах seed."""
import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from functions import get_function
from optimizer import optimize
from run import BudgetExceeded, CountedF


METHODS = {"sa": "SA", "pl": "PL", "hybrid": "SA + PL"}
OUTPUT = Path(__file__).resolve().parent / "img" / "battle.png"


@dataclass
class Summary:
    method: str
    successes: int
    median_error: float
    accuracy: float
    mean_time: float
    mean_nfe: float


def run_once(tf, mode, seed, budget):
    counted = CountedF(tf, budget)
    start = time.perf_counter()
    result = optimize(counted, tf.bounds, max_nfe=budget, seed=seed,
                      constraints=tf.constraints, mode=mode)
    elapsed = time.perf_counter() - start

    if counted.nfe != result["nfe"] or counted.nfe > budget:
        raise RuntimeError(f"Ошибка учёта NFE в режиме {mode}, seed={seed}")
    x = np.asarray(result["x"], dtype=float)
    if x.shape != tf.lower.shape or not np.isfinite(x).all() or not tf.is_feasible(x):
        raise RuntimeError(f"Недопустимая точка в режиме {mode}, seed={seed}")
    # Контрольный вызов после поиска не входит в бюджет и время оптимизатора.
    value = tf(x)
    if not math.isfinite(value) or value != result["f"]:
        raise RuntimeError(f"Ошибка при проверке f(x) в режиме {mode}, seed={seed}")
    return tf.error(value), elapsed, counted.nfe


def compare(tf, seeds, budget):
    trials = {mode: [] for mode in METHODS}
    for seed in seeds:
        for mode in METHODS:
            trials[mode].append(run_once(tf, mode, seed, budget))

    rows = []
    for mode, name in METHODS.items():
        errors, times, nfe = np.asarray(trials[mode]).T
        accuracy = np.median(np.log10(np.maximum(errors, 1e-12)))
        rows.append(Summary(name, np.count_nonzero(errors <= tf.eps), np.median(errors),
                            accuracy, np.mean(times), np.mean(nfe)))
    return rows


def choose_winner(rows):
    best = min(row.median_error for row in rows)
    leaders = [row for row in rows if math.isclose(
        row.median_error, best, rel_tol=1e-12, abs_tol=np.finfo(float).eps
    )]
    if len(leaders) == 1:
        return leaders[0].method, "минимальная медиана нормированной ошибки"
    fastest = min(leaders, key=lambda row: row.mean_time)
    return fastest.method, "при равных медианах решило среднее время"


def print_table(rows, runs):
    line = "{:<7}  {:>9}  {:>8}  {:>12}  {:>8}  {:>10}  {:>9}"
    header = line.format("Метод", "Успехи", "Доля", "Медиана e", "A", "Ср. t, с", "Ср. NFE")
    print(header)
    print("─" * len(header))
    for row in rows:
        print(line.format(row.method, f"{row.successes}/{runs}", f"{row.successes/runs:.1%}",
                          f"{row.median_error:.6g}", f"{row.accuracy:.3f}",
                          f"{row.mean_time:.6f}", f"{row.mean_nfe:.1f}"))


def plot_results(tf, rows, runs, settings, winner, reason):
    ink, muted = "#132e49", "#405870"
    colors = ["#265cac", "#b54d17", "#00796d"]
    fig = Figure(figsize=(11, 5.2))
    fig.text(0.055, 0.88, f"Сравнение методов  /  {tf.title}", color=ink, size=17, weight="bold")
    fig.text(0.055, 0.81, settings, color=muted, size=11)
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.15, right=0.96, top=0.67, bottom=0.21, wspace=0.22)
    panels = [
        ("Медиана ошибки", [row.median_error for row in rows], ".4g"),
        ("Доля успехов", [row.successes / runs for row in rows], ".1%"),
        ("Среднее время, с", [row.mean_time for row in rows], ".5f"),
    ]
    for ax, (title, values, fmt) in zip(axes, panels):
        ax.set_title(title, loc="left", color=ink, size=12, weight="bold", pad=10)
        bars = ax.barh(range(len(rows)), values, height=0.4, color=colors)
        ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=5, color=ink, size=10)
        limit = 1 if fmt == ".1%" else max(map(abs, values)) or 1
        ax.set_xlim(min(0, min(values)), 1.8 * limit)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_axis_off()
    for i, row in enumerate(rows):
        axes[0].text(-0.08, i, row.method, transform=axes[0].get_yaxis_transform(),
                     va="center", ha="right", color=colors[i], weight="bold", size=12)
    fig.text(0.055, 0.088, f"Победитель локального сравнения — {winner}  ·  {reason}",
             color=ink, weight="bold", size=11)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=170, bbox_inches="tight", pad_inches=0.35)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--func", default="ackley", help="тестовая функция (по умолчанию ackley)")
    parser.add_argument("--runs", type=int, default=30, help="запусков на метод (30)")
    parser.add_argument("--seed", type=int, default=1, help="начальный seed (1)")
    parser.add_argument("--nfe", type=int, default=10_000, help="бюджет на запуск (10000)")
    args = parser.parse_args()
    if args.runs < 1 or args.nfe < 1 or args.seed < 0:
        parser.error("--runs и --nfe должны быть положительными, --seed неотрицательным")
    try:
        tf = get_function(args.func)
    except (KeyError, ValueError):
        parser.error(f"Неизвестная функция или неверный вариант: {args.func}")

    seeds = range(args.seed, args.seed + args.runs)
    settings = f"Запусков на метод: {args.runs}   ·   seed {seeds[0]}–{seeds[-1]}   ·   Бюджет: {args.nfe} NFE"
    print(f"Функция {tf.title}   ·   {settings}\n", flush=True)
    try:
        rows = compare(tf, seeds, args.nfe)
    except (BudgetExceeded, RuntimeError) as exc:
        parser.exit(1, f"Сравнение остановлено. {exc}\n")
    print_table(rows, args.runs)
    winner, reason = choose_winner(rows)
    print(f"\nПобедитель локального сравнения — {winner} ({reason}).")
    print("Локальное сравнение по медианной ошибке. Официальный рейтинг битвы из методички не рассчитывается.")
    plot_results(tf, rows, args.runs, settings, winner, reason)
    print("График сохранён в img/battle.png")


if __name__ == "__main__":
    main()
