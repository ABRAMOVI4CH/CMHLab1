"""Run the reproducible experiments and write report.md plus three figures."""

from __future__ import annotations

from collections import Counter
from math import log10
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lab1 import (
    count_fastpow, count_iter, count_naive, count_sp_fastpow,
    count_sp_iter, count_sp_naive, kappa_lab, neighbours, sensitivity, sparse_y,
)

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)


def md_table(headers, rows):
    return "\n".join([
        "| " + " | ".join(map(str, headers)) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ])


def timed(fn, a, b, c):
    start = perf_counter()
    value = fn(a, b, c)
    return value, perf_counter() - start


def fmt(value):
    return f"{value:.6g}"


def sparse_benchmark():
    bs = (10**3, 10**5, 10**7, 10**9, 10**12, 10**15)
    funcs = (count_sp_naive, count_sp_fastpow, count_sp_iter)
    results = {}
    for fn in funcs:
        previous = None
        for b in bs:
                # Do not execute runs projected beyond the assignment's 60 s cap.
            if previous is not None:
                last_b, last_t = previous
                exponent = 1 if fn is not count_sp_fastpow else 0.2
                prediction = last_t * (b / last_b) ** exponent
                if prediction > 60:
                    results[fn.__name__, b] = (None, prediction)
                    continue
            value, elapsed = timed(fn, 2, b, 1)
            if elapsed > 60:
                results[fn.__name__, b] = (None, elapsed)
            else:
                results[fn.__name__, b] = (value, elapsed)
                previous = b, elapsed
    rows = []
    for b in bs:
        cells = []
        for fn in funcs:
            value, elapsed = results[fn.__name__, b]
            cells.append(fmt(elapsed) + " с" if value is not None
                         else f"не выполнять (≈{elapsed:.2g} с)")
        rows.append((f"10^{int(log10(b))}", *cells))
    return rows, results


def main():
    report = ["# Лабораторная работа 1", "",
              "Исходный код: https://github.com/ABRAMOVI4CH/CMHLab1", "",
              "## Постановка задачи", "",
              "Для b≥2 и 0≤a,c<b требуется вычислить число решений по y:", "",
              r"$$ N(a,b,c)=\left|\{y\in\{0,\ldots,b-1\}:a^y\equiv c\ (\mathrm{mod}\ b)\}\right| $$", "",
              "Реализована степенная модель. Это следует из требований "
              "вычислять степень последовательными умножениями, `pow(a, y, b)` и "
              "итеративным умножением. Напечатанное `ay` неоднозначно; буквальная "
              "линейная модель не согласуется с указанными алгоритмами. "
              "Принято 0⁰ = 1. В проверочной таблице есть две ошибки: "
              "для (0, 7, 0) напечатано 1, но результат равен 6 (y = 1,…,6); "
              "для (3, 11, 1) напечатано 1, но результат равен 3 "
              "(y = 0, 5, 10).", "",
              "## Совпадение реализаций", ""]
    points = [(2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1)]
    rows = []
    for p in points:
        values = (count_naive(*p), count_fastpow(*p), count_iter(*p))
        assert len(set(values)) == 1
        rows.append((*p, *values))
    report += [md_table(("a", "b", "c", "naive", "fastpow", "iter"), rows), "",
               "Дополнительно все три функции сверены для всех 2 ≤ b ≤ 30, "
               "0 ≤ a,c < b (выборочный полный перебор в `test_lab1.py`).", "",
               "## Сложность", "",
               md_table(("Реализация", "Полный диапазон", "Разреженный набор (k элементов)"), [
                   ("naive", "Θ(b²)", "O(kb)"),
                   ("fastpow", "O(b log b)", "O(k log b)"),
                   ("iter", "Θ(b)", "Θ(b)"),
               ]), "",
               "У наивной полной реализации ровно b(b−1)/2 модульных "
               "умножений. Итеративная выполняет b умножений (последнее можно "
               "убрать, получив b−1). У двоичного возведения в степень число "
               "умножений пропорционально log₂(y+1) на один y. На полном "
               "диапазоне итеративная реализация асимптотически лучше; на "
               "разреженном она проигрывает при b ≫ k log b.", "",
               "## Время на полном диапазоне", ""]

    full_bs = (100, 300, 1000, 3000, 10000)
    full_funcs = (count_naive, count_fastpow, count_iter)
    times = {fn.__name__: [] for fn in full_funcs}
    full_rows = []
    for b in full_bs:
        measured = [timed(fn, 2, b, 1) for fn in full_funcs]
        assert len({v for v, _ in measured}) == 1
        for fn, (_, elapsed) in zip(full_funcs, measured):
            times[fn.__name__].append(elapsed)
        full_rows.append((b, *(fmt(t) for _, t in measured)))
    report += [md_table(("b", "naive, с", "fastpow, с", "iter, с"), full_rows), ""]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = (("#1765B3", "o", "-"),
              ("#D47B10", "s", "--"),
              ("#2D8A5E", "^", ":"))
    for fn, (color, marker, linestyle) in zip(full_funcs, styles):
        ax.loglog(full_bs, times[fn.__name__], color=color, marker=marker,
                  linestyle=linestyle, label=fn.__name__)
    ax.set(xlabel="b", ylabel="Время, с", title="Полный диапазон")
    ax.grid(True, which="both", alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "full_timing.png", dpi=170)
    plt.close(fig)
    slopes = {name: (log10(series[-1]) - log10(series[0])) / 2
              for name, series in times.items()}
    ratio = times["count_naive"][-1] / times["count_iter"][-1]
    projected = times["count_naive"][-1] * 100
    report += ["![Время на полном диапазоне](figures/full_timing.png)", "",
               "Эмпирические наклоны между b=100 и 10⁴: " + ", ".join(
                   f"{name} ≈ {slope:.2f}" for name, slope in slopes.items()) + ". "
               f"При b=10⁴ наивный вариант медленнее итеративного в {ratio:.1f} раза. "
               f"Экстраполяция для b=10⁵: около {projected:.1f} с "
               "(рост ~100 раз), поэтому этот замер пропущен. "
               "`pow(a, y, b)` выполняется в C и имеет меньшую константу "
               "времени, но его асимптотика не O(1).", "",
               "## Чувствительность и обусловленность", "",
               "Чувствительность и оценка числа обусловленности определяются "
               "следующими формулами. После перехода по модулю берётся "
               "фактическая разность координат. Из шести возможных "
               "возмущений (при b=2 — пяти) выбирается максимум.", "",
               r"$$ S(p,p'-p)=\frac{|N(p')-N(p)|/\max(N(p),1)}{\max_i\{|p'_i-p_i|/\max(|p_i|,1)\}} $$", "",
               r"$$ \kappa_{\mathrm{lab}}(p)=\max_{p'\in U(p)}S(p,p'-p) $$", ""]

    all_points = [(a, b, c) for b in (7, 11, 13, 17) for a in (2, 3, 5)
                  for c in range(b)]
    # One representative c for each requested (a, b) pair keeps the report readable.
    sample_c = [(a, b, 0) for b in (7, 11, 13, 17) for a in (2, 3, 5)]
    sample_ab = [(a, b, 1) for b in (7, 11, 13, 17) for a in (2, 3, 5)]
    report += ["### Возмущение c на +1", "",
               "Перебраны все 144 допустимые тройки из указанных наборов a и b; "
               "в таблице для каждой пары (a,b) показан один случай с c=0.", "",
               md_table(("a", "b", "c", "N", "N после c+1"), [
                   (*p, count_iter(*p), count_iter(p[0], p[1], (p[2]+1) % p[1]))
                   for p in sample_c]), ""]
    jumps = [p for p in all_points if count_iter(*p) !=
             count_iter(p[0], p[1], (p[2]+1) % p[1])]
    report += ["Примеры скачков: " + "; ".join(
        f"{p}: {count_iter(*p)}→{count_iter(p[0],p[1],(p[2]+1)%p[1])}"
        for p in jumps[:3]) + ".", "", "### Возмущения a и b", "",
        "Для тех же 12 пар (a,b) взято c=1. В столбцах приведено "
        "количество решений после соответствующего возмущения.", ""]
    report += [md_table(("a", "b", "c", "N", "a−1", "a+1", "b−1", "b+1"), [
        (*p, count_iter(*p),
         count_iter((p[0]-1)%p[1],p[1],p[2]),
         count_iter((p[0]+1)%p[1],p[1],p[2]),
         count_iter(p[0]%(p[1]-1),p[1]-1,p[2]%(p[1]-1)),
         count_iter(p[0],p[1]+1,p[2])) for p in sample_ab]), ""]
    report += ["Изменение b меняет и модуль, и множество допустимых y, "
               "поэтому может менять сразу несколько свойств последовательности степеней.", ""]
    selected = [(0,7,0),(0,7,1),(2,7,3),(2,7,4),(3,11,1),
                (2,8,2),(2,8,3),(3,9,0),(5,13,1),(2,17,5)]
    kappas = [(p, kappa_lab(p)) for p in selected]
    report += ["### Десять точек", "", md_table(("(a,b,c)", "N", "κ_lab"), [
        (str(p), count_iter(*p), fmt(k)) for p,k in kappas]), ""]
    pmax, kmax = max(kappas, key=lambda x:x[1])
    report += [f"Максимум среди выбранных: {pmax}, κ_lab={fmt(kmax)}. "
               "При N=0 исходная строгая относительная чувствительность "
               "не определена; если N′>0, её трактуют как +∞, а "
               "регуляризованная формула даёт конечное значение.", "",
               "### Переходы от нуля к положительному N", ""]
    zero_jumps = []
    for b in range(2, 18):
        for a in range(b):
            for c in range(b):
                p = (a,b,c)
                if count_iter(*p) == 0:
                    for q in neighbours(*p):
                        if count_iter(*q) > 0:
                            zero_jumps.append((p,q,count_iter(*q),sensitivity(p,q)))
                            break
                if len(zero_jumps) >= 3:
                    break
            if len(zero_jumps) >= 3: break
        if len(zero_jumps) >= 3: break
    report += [md_table(("p", "p′", "N(p)", "N(p′)", "S регуляриз."), [
        (str(p),str(q),0,n,fmt(s)) for p,q,n,s in zero_jumps]), "",
        "Для всех трёх строк строгая относительная чувствительность +∞.", "",
        "### Полный перебор при b≤50", ""]
    hist = Counter()
    changed_by_b = []
    max_point, max_kappa = None, -1.0
    stable = None
    for b in range(2, 51):
        changed = 0
        for a in range(b):
            for c in range(b):
                p = (a,b,c)
                n = count_iter(*p)
                hist[n] += 1
                neighbour_values = [count_iter(*q) for q in neighbours(*p)]
                changed += any(v != n for v in neighbour_values)
                if stable is None and all(v == n for v in neighbour_values) and b > 2:
                    stable = p
                kappa = kappa_lab(p)
                if kappa > max_kappa:
                    max_point, max_kappa = p, kappa
        changed_by_b.append((b, changed/(b*b)))
    report += [f"Всего точек: {sum(hist.values())}; N=0: {hist[0]}; "
               f"N≥2: {sum(v for n,v in hist.items() if n>=2)}. "
               f"Максимум κ_lab: {max_point}, {fmt(max_kappa)}. "
               f"Пример устойчивой точки: {stable}, N={count_iter(*stable)}, "
               "для всех шести возмущений ΔN=0.", ""]
    fig, ax = plt.subplots(figsize=(7,4.5))
    ax.bar(list(sorted(hist)), [hist[n] for n in sorted(hist)],
           color="#527DA6", edgecolor="#24496D", linewidth=0.4)
    ax.set(xlabel="N", ylabel="Число точек", title="Распределение N при b≤50", yscale="log")
    fig.tight_layout()
    fig.savefig(FIGURES / "histogram.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4.5))
    ax.plot(*zip(*changed_by_b), color="#A23F45", linewidth=1.6)
    ax.set(xlabel="b", ylabel="Доля точек с ΔN≠0", ylim=(0,1),
           title="Чувствительность к хотя бы одному возмущению")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "changed_fraction.png", dpi=170)
    plt.close(fig)
    report += ["![Гистограмма](figures/histogram.png)", "",
               "![Доля изменившихся точек](figures/changed_fraction.png)", "",
               "## Разреженная модель, k=500", "",
               "При b<500 множество Y содержит повторения после округления; "
               "реализация хранит его как множество, то есть считает "
               "каждый y один раз.", ""]
    sparse_checks = []
    for b in (500,1000,10000,100000):
        for a,c in ((0,0),(1,1),(2,1)):
            p=(a,b,c)
            values=(count_sp_naive(*p),count_sp_fastpow(*p),count_sp_iter(*p))
            assert len(set(values)) == 1
            sparse_checks.append((*p,values[0]))
    report += ["Проверено совпадение всех трёх функций на "
               f"{len(sparse_checks)} наборах с b≤10⁵, включая a=0,1,2.", "",
               "### Время", ""]
    sparse_rows, sparse_results = sparse_benchmark()
    report += ["Параметры замера: a=2, c=1; однократный запуск `perf_counter`. "
               "Если прогноз или фактическое время превышает 60 с, ячейка "
               "помечена «не выполнять»; прогноз продолжен от последнего "
               "реального замера в пределах лимита.", "",
               md_table(("b", "sp_naive", "sp_fastpow", "sp_iter"), sparse_rows), "",
               "### κ_lab для больших b", ""]
    big_rows = []
    for b in (10**6, 10**9, 10**12):
        p=(2,b,1)
        big_rows.append((f"10^{int(log10(b))}",count_sp_fastpow(*p),
                         fmt(kappa_lab(p,count_sp_fastpow))))
    report += ["Для сравнения взято a=2, c=1; κ_lab вычислено по "
               "всем допустимым ±1 возмущениям через быстрый алгоритм.", "",
               md_table(("b", "N_sp", "κ_lab"),big_rows), "",
               "При b=10¹² и c=1 всегда есть решение y=0, но это не "
               "единственное решение для любого a: при a=1 все 500 "
               f"элементов Y подходят, N_sp={count_sp_fastpow(1,10**12,1)}.", ""]
    report += ["## Вывод", "",
               "Три алгоритма подсчёта дали одинаковые результаты на "
               "контрольных примерах и для всех a и c при 2≤b≤30. "
               "В исходной контрольной таблице обнаружены две ошибки.", "",
               "При полном переборе самым быстрым оказался итеративный "
               f"алгоритм: при b=10⁴ он быстрее наивного примерно в {ratio:.0f} раз. "
               "Для разреженного набора из 500 показателей при больших b "
               "выгоднее быстрое возведение в степень.", "",
               "Число решений может заметно измениться при сдвиге "
               "одного параметра на единицу. При переборе 42 924 точек "
               f"максимальная оценка κ_lab составила {fmt(max_kappa)} "
               f"в точке {max_point}; при N=0 использована "
               "регуляризованная оценка чувствительности.", ""]
    (ROOT / "report.md").write_text("\n".join(report).replace("—", "-"),encoding="utf-8")
    print("Wrote", ROOT / "report.md")


if __name__ == "__main__":
    main()
