"""Общие подписи, парные сравнения и графики для двух ноутбуков 03."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

NAMES = {
    "base": "1. База",
    "real": "2. Реальные",
    "volume_control": "3. Малая синтетика",
    "combined": "4. Обе полные добавки",
    "synthetic": "5. Вся синтетика",
    "full": "6. Все исходные",
    "mixed_small": "7. Малая смесь (доп.)",
}
PRIMARY = list(NAMES)[:6]


def paired(scores, winner):
    """На входе проценты, на выходе разности в процентных пунктах."""
    results = {}
    for a, b in [("volume_control", "real"), ("mixed_small", winner)]:
        d = scores.loc[a] - scores.loc[b]
        assert len(d) == d.count() == 5
        mean, sd = d.mean(), d.std(ddof=1)
        half = 2.776 * sd / np.sqrt(len(d))
        label = f"{NAMES[a][0]} − {NAMES[b][0]}"
        results[label] = [*d, mean, sd, f"[{mean-half:+.2f}, {mean+half:+.2f}]"]
    columns = ["1", "2", "3", "4", "5", "Среднее", "Разброс", "Интервал 95%"]
    return pd.DataFrame.from_dict(results, orient="index", columns=columns).round(4)


def plot_loss(cv, *, text):
    """Только проверочные запуски. Каждая точка опирается на пять разных фолдов."""
    xcol, ycol = ("fraction", "eval_loss") if text else ("step", "valid_loss")
    ticks = [25, 50, 75, 100] if text else list(range(64, 513, 64))
    assert set(cv.fold) == set("12345")
    assert not cv.duplicated(["variant", "fold", xcol]).any()
    grouped = cv.groupby(["variant", xcol])[["train_loss", ycol]]
    assert grouped.count().eq(5).all().all()
    means = grouped.mean()
    fig, grid = plt.subplots(4, 2, figsize=(10.2, 8.2), dpi=155, layout="constrained",
                             sharey=True)
    for ax, (key, title) in zip(grid.flat, NAMES.items()):
        table = means.loc[key].sort_index()
        x = table.index * (100 if text else 1)
        assert list(x) == ticks
        ax.set_title(title, fontsize=13, loc="left", fontweight="bold", pad=5)
        ax.plot(x, table.train_loss, "o-", color="#145894", label="Обучение", ms=4.5, lw=2)
        ax.plot(x, table[ycol], "s--", color="#B94710", label="Валидация", ms=4.5, lw=2)
        ax.set_xticks(ticks)
        ax.set_ylim((0, .35) if text else (1.17, 1.48))
        ax.set_yticks([0, .1, .2, .3] if text else [1.2, 1.3, 1.4])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.tick_params(length=0, pad=4, labelsize=10, labelleft=True)
        ax.grid(axis="y", color="#d5dde5", linewidth=.7)
        ax.spines[:].set_visible(False)
    key = grid[-1, -1]
    key.axis("off")
    key.legend(*grid[0, 0].get_legend_handles_labels(), loc="upper left", frameon=False,
               handlelength=3, fontsize=12)
    key.text(.04, .20, "Точка — среднее по пяти фолдам.", transform=key.transAxes, fontsize=12)
    fig.supxlabel("Доля обучающих текстов, %" if text else "Шаг обучения", fontsize=13)
    fig.supylabel("Средняя потеря", fontsize=13)
    plt.show()
