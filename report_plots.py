"""Воспроизведение четырёх рисунков отчёта по варианту № 5.

Запуск из папки проекта: python report_plots.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import numpy as np

from functions import get_function
from optimizer import optimize
from run import CountedF


OUTPUT = Path(__file__).resolve().parent / "img"
BUDGET = 10_000
SEEDS = range(1, 31)
MODES = {"hybrid": "SA + PL", "sa": "SA", "pl": "PL"}
INK, SLATE, GRID = "#132e49", "#405870", "#dae4e9"
TEAL, BLUE, ORANGE = "#00796d", "#265cac", "#b54d17"
RELIEF = LinearSegmentedColormap.from_list(
    "relief", ["#171f4a", "#234e87", "#137c9b", "#39a89b", "#a1d69b", "#f4e595", "#ffba66"]
)
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": GRID, "axes.titlecolor": INK,
    "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
    "axes.labelpad": 8, "xtick.color": SLATE, "ytick.color": SLATE,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 7, "ytick.major.pad": 7,
    "grid.color": GRID, "grid.linewidth": 0.8, "mathtext.default": "regular",
}


def compare(tf):
    """Собирает ошибки трёх режимов и траекторию лучшего решения гибрида при seed=1."""
    errors = {mode: [] for mode in MODES}
    evaluated_points = []

    # Координаты проб нужны для траектории без повторных вызовов функции.
    def record_point(x):
        evaluated_points.append(x.copy())
        return tf(x)

    for seed in SEEDS:
        for mode in MODES:
            record_path = mode == "hybrid" and seed == 1
            counted = CountedF(record_point if record_path else tf, BUDGET)
            result = optimize(counted, tf.bounds, max_nfe=BUDGET, seed=seed, mode=mode)
            if not (counted.nfe == result["nfe"] == len(result["history"]) == BUDGET):
                raise RuntimeError(f"Ошибка учёта NFE в режиме {mode}, seed={seed}")
            # Независимая проверка после завершения поиска.
            value = tf(result["x"])
            if not tf.is_feasible(result["x"]) or value != result["f"]:
                raise RuntimeError(f"Некорректный результат в режиме {mode}, seed={seed}")
            errors[mode].append(tf.error(value))
            if record_path:
                hybrid_result = result

    history = np.asarray(hybrid_result["history"])
    improvement_indices = np.flatnonzero(np.r_[True, np.diff(history) < 0])
    path = np.asarray(evaluated_points)[improvement_indices]
    return np.array([errors[mode] for mode in MODES]), hybrid_result, path, improvement_indices


def print_results(tf, errors):
    for label, row in zip(MODES.values(), errors):
        # Нижний порог для показателя A по разделу 7.3.
        accuracy = np.median(np.log10(np.maximum(row, 1e-12)))
        print(f"{label}: успехов {np.count_nonzero(row <= tf.eps)}/{len(row)}, "
              f"медиана e = {np.median(row):.6g}, A = {accuracy:.3f}, NFE = {BUDGET}")


def grid(tf, size):
    """Сетка значений функции для поверхности и линий уровня."""
    x, y = np.meshgrid(*(np.linspace(lo, hi, size) for lo, hi in tf.bounds))
    z = np.apply_along_axis(tf, 0, np.stack([x, y]))
    return x, y, z


def format_number(number, _position=None):
    return f"{number:,.0f}".replace(",", " ").replace("-", "−")


def format_scientific(value, *, compact=False):
    mantissa, power = f"{value:.2e}".split("e")
    text = mantissa.replace(".", ",")
    if int(power):
        exponent = str(int(power)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        if compact and mantissa == "1.00":
            return "10" + exponent
        text += " × 10" + exponent
    return text


def header(title, description):
    fig = plt.figure(figsize=(10, 6.4), dpi=110)
    fig.text(0.066, 0.91, title, fontsize=19, weight="bold")
    fig.text(0.067, 0.85, description, fontsize=11, color=SLATE)
    return fig


def save(fig, name):
    fig.savefig(OUTPUT / name, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Создан img/{name}")


def plot_surface(tf):
    x, y, z = grid(tf, 181)
    fig = header("Экли  /  Поверхность функции",
                 "Область поиска  [−5, 5] × [−5, 5]   ·   глобальный минимум  f(0, 0) = 0")
    ax = fig.add_axes([0.06, 0.025, 0.78, 0.785], projection="3d", computed_zorder=False)
    ax.view_init(elev=35, azim=-53)
    ax.set_box_aspect((1, 1, 0.62), zoom=1.015)
    ax.set_proj_type("ortho")
    surface = ax.plot_surface(x, y, z, cmap=RELIEF, vmin=0, vmax=15, rcount=181, ccount=181,
                              linewidth=0, antialiased=False, shade=False)
    ax.set(xlim=tf.bounds[0], ylim=tf.bounds[1], zlim=(0, 15),
           xlabel="x₁", ylabel="x₂", zlabel="f(x₁, x₂)")
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_zticks(range(0, 16, 3))
    ax.tick_params(pad=0, labelsize=9.5)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.965, 0.977, 0.986, 1))
    colorbar = fig.colorbar(surface, cax=fig.add_axes([0.861, 0.17, 0.018, 0.5]), ticks=range(0, 16, 3))
    colorbar.ax.set_title("f", fontsize=11)
    save(fig, "surface.png")


def plot_contour(tf, result, path):
    x, y, z = grid(tf, 401)
    fig = header("Экли  /  Траектория лучшего решения",
                 f"SA + PL   ·   seed = 1   ·   {format_number(BUDGET)} вычислений   ·   цвет показывает значение функции")
    ax = fig.add_axes([0.078, 0.14, 0.42, 0.65625])
    levels = ax.contourf(x, y, z, levels=np.linspace(0, 15, 101), cmap=RELIEF)
    ax.contour(x, y, z, levels=np.arange(1, 15), colors=INK, linewidths=0.5, alpha=0.52)
    ax.set(xlabel="x₁", ylabel="x₂", xlim=tf.bounds[0], ylim=tf.bounds[1])
    ax.set_xticks(range(-5, 6, 2))
    ax.set_yticks(range(-5, 6, 2))
    colorbar = fig.colorbar(levels, cax=fig.add_axes([0.514, 0.14, 0.015, 0.65625]), ticks=range(0, 16, 3))
    colorbar.ax.set_title("f", fontsize=11)
    ax.plot(*path.T, lw=2.8, color=INK)
    ax.plot(*path.T, lw=1.35, color="white", marker="o", ms=4, mec=INK, mew=0.7)
    ax.scatter(*path[0], s=73, color="#ff6834", edgecolor=INK, zorder=6)
    ax.scatter(*path[-1], s=245, color="#ffe397", edgecolor=INK, zorder=7, marker="*")

    panel = fig.add_axes([0.61, 0.12, 0.362, 0.68])
    panel.axis("off")
    panel.set(xlim=(0, 1), ylim=(0, 1))
    panel.scatter(0.048, 0.925, s=73, color="#ff6834", edgecolor=INK)
    panel.plot([0.012, 0.084], [0.825, 0.825], lw=1.5, color=INK, marker="o", mfc="white", ms=4)
    panel.scatter(0.048, 0.725, s=245, color="#ffe397", edgecolor=INK, marker="*")
    labels = ["Стартовая точка", "Последовательные улучшения", "Лучшее решение"]
    for j, label in enumerate(labels):
        panel.text(0.126, 0.925 - j * 0.10, label, va="center", fontsize=10.4)
    panel.text(0, 0.565, "Положение цепи SA", fontsize=12, weight="bold")
    panel.text(0, 0.48, "NFE", fontsize=10, color=SLATE)
    panel.text(0.91, 0.48, "Расстояние до минимума", ha="right", fontsize=10, color=SLATE)
    for i, (nfe, _, states) in enumerate(result["snapshots"]):
        row = 0.39 - i * 0.103
        panel.axhline(row + 0.056, xmax=0.93, lw=0.8, color=GRID)
        panel.text(0, row, format_number(nfe), fontsize=11, va="center")
        panel.text(0.91, row, format_scientific(tf.distance(states[0])), ha="right", va="center",
                   fontsize=11, weight="bold")
    if tf.distance(path[-1]) < 0.001:
        fig.text(0.61, 0.065, "В масштабе карты решение совпадает с (0, 0).", fontsize=9.6, color=SLATE)
    save(fig, "contour.png")


def plot_convergence(tf, result, improvement_indices):
    # Для ступенчатого графика достаточно первой пробы и моментов улучшения.
    nfe = improvement_indices + 1
    errors = tf.error(np.asarray(result["history"])[improvement_indices])
    hits = np.flatnonzero(errors <= tf.eps)
    if hits.size:
        first_hit = hits[0]
        note = f"первое достижение порога на {format_number(nfe[first_hit])}-м вычислении"
    else:
        note = "порог не достигнут"
    fig = header("Экли  /  Сходимость SA + PL",
                 f"seed = 1   ·   {format_number(BUDGET)} вычислений   ·   {note}")
    ax = fig.add_axes([0.115, 0.20, 0.83, 0.55])
    ax.grid(axis="y")
    log_errors = np.log10(np.maximum(errors, np.finfo(float).tiny))
    ax.step(np.r_[nfe, BUDGET], np.r_[log_errors, log_errors[-1]], where="post", color=BLUE, lw=2.0, zorder=4)
    ax.set(xlim=(-160, BUDGET + 160), ylim=(min(-13, log_errors[-1] - 0.7), 1.9),
           xlabel="Число вычислений функции (NFE)", ylabel="Логарифм лучшей ошибки, lg e")
    ax.set_xticks(np.arange(0, BUDGET + 1, 1000))
    ax.xaxis.set_major_formatter(FuncFormatter(format_number))
    ax.set_yticks(np.arange(-12, 2, 2))
    switches = result["switches"]
    for i, (step, label) in enumerate(switches):
        if i == 0:
            align = "left"
        elif i == len(switches) - 1:
            align = "right"
        else:
            align = "center"
        ax.axvline(step, color="#899caf", ls=(0, (4, 4)), lw=1)
        ax.text(step, 1.04, f"{label}  ·  {format_number(step)}", fontsize=10, color=SLATE,
                ha=align, transform=ax.get_xaxis_transform())
    threshold = np.log10(tf.eps)
    ax.axhline(threshold, ls=(0, (3, 3)), color=ORANGE, lw=1.4)
    ax.text(0.945 * BUDGET, threshold + 0.45, f"Порог успеха  e = {format_scientific(tf.eps, compact=True)}",
            ha="right", color=ORANGE, fontsize=10)
    if hits.size:
        ax.scatter(nfe[first_hit], log_errors[first_hit], s=50, facecolor=ORANGE, edgecolor="white", zorder=6)
    ax.scatter(BUDGET, log_errors[-1], s=45, facecolor=BLUE, edgecolor="white", zorder=6)
    ax.text(0.957 * BUDGET, min(-12.52, log_errors[-1] - 0.29), format_scientific(errors[-1]),
            ha="right", color=BLUE, fontsize=10, weight="bold")
    total = len(result["all_switches"]) - 1  # первая запись отмечает начало SA
    fig.text(0.068, 0.045, f"Пунктиром отмечены {len(switches)} из {format_number(total)} переключений. "
             "Поиск PL выполняется внутри каждого шага SA.", fontsize=10, color=SLATE)
    save(fig, "convergence.png")


def plot_boxplot(tf, errors):
    count = len(SEEDS)
    fig = header("Экли  /  Сравнение трёх методов",
                 f"По {count} запусков на метод   ·   seed от 1 до {count}   ·   "
                 f"{format_number(BUDGET)} вычислений на запуск")
    ax = fig.add_axes([0.12, 0.225, 0.83, 0.565])
    ax.grid(axis="y")
    # На диаграмме виден и разброс ошибок ниже 10⁻¹².
    log_errors = np.log10(np.maximum(errors, np.finfo(float).tiny))
    # Шаг 13 взаимно прост с 30 и задаёт перестановку горизонтальных смещений.
    order = np.argsort(np.arange(count) * 13 % count)
    offsets = np.linspace(-0.064, 0.064, count)[order]
    for i, (values, color) in enumerate(zip(log_errors, (TEAL, BLUE, ORANGE)), 1):
        ax.boxplot([values], positions=[i], widths=0.38, patch_artist=True, manage_ticks=False,
                   showfliers=False, boxprops=dict(facecolor=color + "23", edgecolor=color, lw=1.6),
                   medianprops=dict(color=INK, lw=2.3), whiskerprops=dict(color=color, lw=1.35),
                   capprops=dict(color=color, lw=1.35))
        ax.scatter(i + 0.31 + offsets, values, color=color, alpha=0.72, s=18,
                   edgecolors="white", linewidths=0.45, zorder=4)
    ax.set(xlim=(0.5, 3.55), ylim=(min(-13.05, log_errors.min() - 0.1), max(-10.65, log_errors.max() + 0.1)),
           ylabel="Десятичный логарифм ошибки, lg e")
    ticks = np.arange(-13, -10.6, 0.5)
    ax.set_yticks(ticks, [f"{v:.1f}".replace(".", ",").replace("-", "−") for v in ticks])
    ax.set_xticks([1, 2, 3], list(MODES.values()), weight="bold", color=INK, fontsize=12)
    fig.text(0.067, 0.093, "Линия внутри ящика показывает медиану. Каждая точка соответствует одному запуску.",
             fontsize=10, color=SLATE)
    successes = np.count_nonzero(errors <= tf.eps)
    summary = f"Все {errors.size} запусков" if successes == errors.size else f"{successes} из {errors.size} запусков"
    fig.text(0.067, 0.046, f"{summary} достигли порога e ≤ {format_scientific(tf.eps, compact=True)}. "
             "На графике показаны фактические ошибки без округления.", fontsize=10, color=TEAL)
    save(fig, "boxplot.png")


def main():
    tf = get_function("ackley")
    errors, result, path, improvement_indices = compare(tf)
    print_results(tf, errors)
    OUTPUT.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        plot_surface(tf)
        plot_contour(tf, result, path)
        plot_convergence(tf, result, improvement_indices)
        plot_boxplot(tf, errors)


if __name__ == "__main__":
    main()
