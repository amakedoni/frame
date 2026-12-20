"""Display the saved road results or the equivalent tables from a repeat run."""
import ast
import json
import os
from pathlib import Path

from IPython.display import Code, Image, display
import numpy as np
import pandas as pd

NAMES = {
    "base": "База",
    "real": "База + реальные",
    "volume_control": "База + малая синтетика",
    "combined": "База + обе полные добавки",
    "synthetic": "База + вся синтетика",
    "full": "Все исходные обучающие",
}
ARMS = tuple(NAMES)


def read_json(path):
    return json.loads(path.read_bytes())


def show_source(module, *names):
    source = Path(__file__).with_name(f"{module}.py").read_text(encoding="utf-8")
    definitions = {
        node.name: ast.get_source_segment(source, node)
        for node in ast.parse(source).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }
    display(Code("\n\n".join(definitions[name] for name in names), language="python"))


def prepare_repeat(root, inputs, runs, expected_data):
    from .research_data import prepare_coursework

    work = runs / "road_research"
    return prepare_coursework(inputs, runs, root, work, expected_data)


def repeat_folds(dataset, settings, work):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(work / "ultralytics"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")

    import torch

    from .research_train import hardware, run_series

    device, gpu_name = hardware()
    torch.set_num_threads(2)
    chosen = run_series(dataset, settings, work / "results", work / "cache", device, gpu_name)
    run_dir = work / "results" / settings.label
    records = {arm: [read_json(run_dir / f"{arm}_{f}.json") for f in range(5)] for arm in ARMS}
    return chosen["selected_by_cv"], records, device, gpu_name


def fold_sizes(folder):
    stats = read_json(folder / "data_audit.json")["folds"]
    table = pd.DataFrame({
        int(fold) + 1: {arm: result["train"] for arm, result in arms.items()}
        for fold, arms in stats.items()
    })
    return table.loc[list(ARMS)].rename(index=NAMES).rename_axis("Обучающих снимков")


def interval(values):
    from scipy.stats import t as student_t

    series = pd.Series(values, dtype=float)
    center, sd = series.mean(), series.std(ddof=1)
    half = student_t.ppf(.975, len(series)-1)*sd/np.sqrt(len(series))
    return center, sd, center-half, center+half


def validation_table(root, folder, winner, cv_records):
    if cv_records is not None:
        metric_rows=[]
        for arm,records in cv_records.items():
            for metric in ('map50','map50_95','precision','recall'):
                values=[r['scores']['validation'][metric] for r in records]
                summary=interval(values)
                metric_rows.append(dict(arm=arm,metric=metric,**dict(zip(('mean','sd','low','high'),summary))))
        statistics=pd.DataFrame(metric_rows)
        delta=interval([a['scores']['validation']['map50_95']-b['scores']['validation']['map50_95']
                        for a,b in zip(cv_records['volume_control'],cv_records['real'])])
    else:
        statistics=pd.read_csv(folder/'cv_summary.csv')
        saved=pd.read_csv(folder/'paired.csv').set_index('comparison').loc['volume_control-real']
        delta=[saved[key] for key in ('mean','sd','low','high')]
    table=statistics[statistics.metric.eq('map50_95')].set_index('arm').reindex(ARMS)

    samples = read_json(root/'results/roads/profile.json')['samples']
    base, real, synthetic, full = (samples[k]['n'] for k in ('base', 'real', 'synthetic', 'full_train'))
    sizes = [base, base+real, base+real, base+real+synthetic, base+synthetic, full]
    additional = statistics.pivot(index='arm',columns='metric',values='mean').reindex(ARMS)
    summary = 100 * additional[['map50', 'map50_95', 'precision', 'recall']]
    summary[['SD, п. п.', '95% ДИ от, %', '95% ДИ до, %']] = 100 * table[['sd', 'low', 'high']]
    summary = summary.rename(columns={'map50':'mAP50, %', 'map50_95':'mAP50–95, %',
                                      'precision':'Precision, %', 'recall':'Recall, %'})
    summary.insert(0,'Снимков до разбиения',sizes)
    summary['Выбор'] = ['выбран' if arm == winner else '' for arm in ARMS]
    summary.columns.name = None
    return summary.rename(index=NAMES).rename_axis('Состав обучения').round(3), delta


def test_table(folder, final_record):
    if final_record is not None:
        tests = pd.DataFrame([dict(country=loc,mode=mode,images=values['images'],
                                  **{k:values[k] for k in ('map50','map50_95','precision','recall')})
                    for loc,modes in final_record['scores'].items() for mode,values in modes.items()])
    else:
        tests = pd.read_csv(folder/'tests.csv')

    metrics=['map50','map50_95','precision','recall']
    report=tests[['country','mode','images',*metrics]].copy()
    report['country']=report.country.map({'USA':'США','Ecuador':'Эквадор'})
    report['mode']=report['mode'].map({'clean':'Чистые','dark':'Темнее','blur':'Размытые'})
    report[metrics]*=100
    return report.rename(columns={'country':'Страна','mode':'Кадры','images':'Снимков','map50':'mAP50, %',
                                   'map50_95':'mAP50–95, %','precision':'Precision, %','recall':'Recall, %'}).round(3)


def cost_table(folder, cv_records):
    if cv_records is not None:
        cost=pd.DataFrame([dict(arm=a,train_s=r['training_seconds'],validation_s=r['validation_seconds'],
                                split_prepare_s=r['split_prepare_seconds'],**r['peaks'])
                           for a,rs in cv_records.items() for r in rs])
    else:
        cost=pd.read_csv(folder/'training_cost.csv')
    costs=cost.groupby('arm').agg(dict(train_s='sum',validation_s='sum',split_prepare_s='sum',
                                     rss_mib='max',vram_mib='max')).reindex(ARMS)
    return costs.rename(index=NAMES,columns=dict(train_s='Обновления, с',validation_s='Валидация, с',
           split_prepare_s='Подготовка, с',rss_mib='RSS, МиБ',vram_mib='VRAM, МиБ')).rename_axis('Состав').round(1)


def curve_rows(records):
    rows = []
    for arm, folds in records.items():
        for record in folds:
            for point in record["curve"]:
                metrics = point["validation"]
                rows.append(dict(arm=arm, step=point["step"], train_loss=point["train_loss"],
                                 valid_loss=point["valid_loss"], map50=metrics["map50"],
                                 map50_95=metrics["map50_95"]))
    return pd.DataFrame(rows)


def show_losses(figures, winner, curves):
    if curves is None:
        display(Image(filename=str(figures / "road_research_loss.png")))
        return

    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 3.8), layout="constrained")
    grouped = curves[curves.arm == winner].groupby("step")
    for key, label, color in (("train_loss", "Обучение", "#24579b"), ("valid_loss", "Валидация", "#b25424")):
        values = grouped[key].agg(["mean", "std"])
        axis.plot(values.index, values["mean"], "o-", label=label, color=color)
        axis.fill_between(values.index, values["mean"] - values["std"],
                          values["mean"] + values["std"], color=color, alpha=0.12)
    axis.set(xlabel="Шаг оптимизатора", ylabel="Функция потерь")
    axis.legend()
    plt.show()


def show_quality(figures, winner, curves):
    if curves is None:
        display(Image(filename=str(figures / "road_research_map.png")))
        return

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, key, label in zip(axes, ("map50", "map50_95"), ("mAP50", "mAP50–95")):
        values = curves[curves.arm == winner].groupby("step")[key].agg(["mean", "std"]) * 100
        axis.plot(values.index, values["mean"], "o-", color="#24579b",
                  label=f"Выбранный опыт ({ARMS.index(winner) + 1})")
        axis.fill_between(values.index, values["mean"] - values["std"],
                          values["mean"] + values["std"], color="#24579b", alpha=0.12)
        if winner != "base":
            baseline = curves[curves.arm == "base"].groupby("step")[key].mean() * 100
            axis.plot(baseline.index, baseline, "--", color="#707983", label="База (1)")
        axis.set(title=label, xlabel="Шаг оптимизатора", ylabel="Качество, %")
        axis.legend(loc="lower right")
    plt.show()
