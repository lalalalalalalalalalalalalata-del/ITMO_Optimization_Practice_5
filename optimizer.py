"""
Имитация отжига с поиском по направлению методом Пиявского, вариант № 5.

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         — np.ndarray shape (2,) — найденная точка (обязательно)
    f         — float — значение f(x) (обязательно)
    nfe       — int — число вычислений f (обязательно)
    history   — list[float] — лучшее значение после каждого вычисления f (для графика сходимости)
    switches  — выборка переключений для подписей в demo.py
    all_switches — полный журнал (nfe, "название этапа")
    snapshots — положения цепи: (nfe, подпись, точки (n, 2))

Правила:
  * никакой печати и рисования внутри optimize (это искажает время);
  * все случайные числа — только из rng = np.random.default_rng(seed);
  * не превышать max_nfe: на битве лишнее вычисление прерывает запуск (запуск — неуспешный);
  * параметры метода задаются значениями по умолчанию ниже и на защите не меняются.
"""
from __future__ import annotations

from math import exp

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    mode="hybrid",        # hybrid, sa или pl
    line_nfe=12,          # максимум новых проб на одном направлении
    reliability=1.5,      # запас при оценке константы Липшица
    temp_start=2.0,
    temp_end=1e-12,
    wide_share=0.25,      # доля бюджета на поиск по всему сечению области
    radius_end=1e-11,     # конечный радиус в долях диагонали области
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots}


# ------------------------------------------------------------- компоненты гибрида
def _segment(B, x, rng, radius):
    """Пересечение x + t*d с прямоугольником при |t| <= radius."""
    d = rng.normal(size=x.size)
    d[B.lo == B.hi] = 0.0
    # На границе направляем вектор внутрь области.
    d[x == B.lo] = abs(d[x == B.lo])
    d[x == B.hi] = -abs(d[x == B.hi])
    d /= np.linalg.norm(d)
    left, right = -radius, radius
    for xi, di, lo, hi in zip(x, d, B.lo, B.hi):
        if di != 0:
            a, b = (lo - xi) / di, (hi - xi) / di
            left = max(left, min(a, b))
            right = min(right, max(a, b))
    return d, left, right


def _piyavskii(B, x, fx, d, left, right, line_nfe, reliability):
    """Поиск лучшей из новых проб для phi(t) = f(x + t*d) методом Пиявского."""
    stop = B.nfe + min(line_nfe, B.left)
    # При t = 0 значение fx уже известно. Оно нужно для ломаной, но в отборе
    # участвуют только новые пробы, чтобы SA мог принять и ухудшение.
    nodes = [(0.0, fx)]
    best_x, best_f = x, np.inf
    for t in (left, right):
        if t == 0 or B.nfe == stop:
            continue
        point = B.clip(x + t * d)
        value = B.eval(point)
        nodes.append((t, value))
        if value < best_f:
            best_x, best_f = point, value
    nodes.sort()

    while B.nfe < stop:
        # Оценка константы Липшица по наклонам секущих с запасом.
        pairs = list(zip(nodes, nodes[1:]))
        slope = max(abs(fb - fa) / (b - a) for (a, fa), (b, fb) in pairs)
        L = max(reliability * slope, 1e-12)
        # Минимум max(fa - L*(t-a), fb - L*(b-t)) на каждом интервале.
        lower_bounds = [(fa + fb - L * (b - a)) / 2 for (a, fa), (b, fb) in pairs]
        i = lower_bounds.index(min(lower_bounds))
        (a, fa), (b, fb) = pairs[i]
        t = (a + b) / 2 + (fa - fb) / (2 * L)
        if not a < t < b:  # после округления проба может совпасть с концом интервала
            break
        point = B.clip(x + t * d)
        value = B.eval(point)
        nodes.insert(i + 1, (t, value))
        if value < best_f:
            best_x, best_f = point, value
    return best_x, best_f


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """Режимы поиска: hybrid — PL внутри SA, sa — отжиг, pl — ломаные без отжига.

    В demo.py local_share задаёт долю NFE на PL после SA.
    Явно заданный mode имеет приоритет над local_share.
    """
    settings = {**DEFAULTS, **params}
    mode = settings["mode"].lower()
    # Стартовая проба входит в бюджет первого этапа.
    sa_limit = max_nfe
    if "mode" not in params and "local_share" in settings:
        local_share = settings["local_share"]
        if not 0 <= local_share <= 1:
            raise ValueError("local_share должен быть от 0 до 1")
        sa_limit = max_nfe - int(max_nfe * local_share)
        mode = "sa" if sa_limit else "pl"
    if mode not in ("hybrid", "sa", "pl"):
        raise ValueError("mode должен быть hybrid, sa или pl")

    line_nfe = settings["line_nfe"]
    reliability = settings["reliability"]
    if not isinstance(line_nfe, (int, np.integer)) or line_nfe < 3 or reliability <= 1:
        raise ValueError("Для PL нужны line_nfe >= 3 и reliability > 1")

    temp_start = settings["temp_start"]
    temp_end = settings["temp_end"]
    wide_share = settings["wide_share"]
    radius_end = settings["radius_end"]
    if not (0 < temp_end <= temp_start and 0 <= wide_share < 1 and 0 < radius_end <= 1):
        raise ValueError("Недопустимые параметры охлаждения или радиуса")

    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    B.stage("PL" if mode == "pl" else "SA")
    x = rng.uniform(B.lo, B.hi)
    fx = B.eval(x)
    B.snap("старт", [x])
    diagonal = np.linalg.norm(B.hi - B.lo)
    checkpoint = 1
    while B.left > 0 and diagonal > 0:
        if mode == "sa" and B.nfe >= sa_limit:
            mode = "pl"
            B.stage("PL")
        # Радиус зависит от доли бюджета, потраченной после стартовой пробы.
        progress = (B.nfe - 1) / (max_nfe - 1)
        shrink = max(0.0, (progress - wide_share) / (1 - wide_share))
        radius = diagonal * radius_end ** shrink
        d, left, right = _segment(B, x, rng, radius)
        if mode == "sa":
            y = B.clip(x + rng.uniform(left, right) * d)
            fy = B.eval(y)
        else:
            if mode == "hybrid":
                B.stage("PL")
            y, fy = _piyavskii(B, x, fx, d, left, right, line_nfe, reliability)
            if mode == "hybrid":
                B.stage("SA")

        # В режиме PL ухудшения всегда отклоняются.
        delta = fy - fx
        accept = delta <= 0
        if not accept and mode != "pl":
            temperature = temp_start * (temp_end / temp_start) ** progress
            accept = rng.random() < exp(-delta / temperature)
        if accept:
            x, fx = y, fy
        if checkpoint <= 2 and B.left and B.nfe >= checkpoint * max_nfe / 3:
            B.snap(f"шаг {checkpoint}/3", [x])
            checkpoint += 1

    B.snap("финиш", [x])
    result = B.result()
    result["all_switches"] = B.switches
    # Для читаемости графика отмечаем четыре переключения.
    if len(B.switches) > 5:
        pl_calls = len(B.switches) // 2
        plot_indices = (1, 2 * (pl_calls // 3), 2 * (2 * pl_calls // 3) + 1, -1)
        result["switches"] = [B.switches[i] for i in plot_indices]
    return result
