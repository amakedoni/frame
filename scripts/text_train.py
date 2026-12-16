"""Повторная проверка шести вариантов и отдельного малого смешанного опыта на локальных данных из комплекта защиты."""
import argparse
import json
import random
from time import perf_counter
import psutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def load_data(data):
    def read(name):
        path = data / f"text_{name}.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {name: read(name) for name in ("base", "real", "synthetic", "full", "test")}


def split(texts, fold):
    """Каждый раз откладываем целое видео. fold=None означает отдельный тест."""
    def train_part(name):
        return [r for r in texts[name] if r["fold"] != fold]
    base, syn, full = map(train_part, ("base", "synthetic", "full"))
    real = texts["real"]
    valid = texts["test"] if fold is None else [x for x in texts["base"] if x["fold"] == fold]
    rng = random.Random(42 + (42 if fold is None else fold))
    n = Counter(r["label"] for r in real)
    control = [row for label in sorted(n)
               for row in rng.sample([r for r in syn if r["label"] == label], n[label])]
    variants = dict(base=base, real=base + real, volume_control=base + control,
                    combined=base + real + syn, synthetic=base + syn, full=full,
                    mixed_small=base + real + control)
    held = {r["id"] for r in valid}
    for train in variants.values():
        assert held.isdisjoint(r["id"] for r in train)
    return variants, valid


def fit(train):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
        LinearSVC(C=1, class_weight="balanced", random_state=42, loss="squared_hinge"))
    model.fit([x["text"] for x in train], [x["label"] for x in train])
    return model


def margin_loss(model, rows):
    """Средняя потеря без весов классов и штрафа за размер коэффициентов."""
    assert list(model.classes_) == ["ham", "spam"]
    y = np.array([1 if r["label"] == "spam" else -1 for r in rows])
    score = model.decision_function([r["text"] for r in rows])
    return float(np.mean(np.maximum(0, 1 - y * score) ** 2))


def evaluate(texts):
    for fold in [0, 1, 2, 3, 4, None]:
        variants, valid = split(texts, fold)
        actual = [r["label"] for r in valid]
        for name, rows in variants.items():
            for fraction in ([1.] if fold is None else [.25, .50, .75, 1.]):
                # Для полной выборки сохраняем порядок основного эксперимента.
                train = rows
                if fraction < 1:
                    rng = random.Random(42 + fold)
                    train = []
                    for label in ("ham", "spam"):
                        group = [r for r in rows if r["label"] == label]
                        train.extend(rng.sample(group, max(2, round(fraction * len(group)))))
                start = perf_counter()
                model = fit(train)
                seconds = perf_counter()-start
                pred = model.predict([r["text"] for r in valid])
                tn, fp, fn, tp = confusion_matrix(actual, pred, labels=["ham", "spam"]).ravel()
                yield dict(variant=name, fit_seconds=seconds, rss_mb=psutil.Process().memory_info().rss/2**20, fold="test" if fold is None else str(fold + 1),
                           fraction=fraction, n_train=len(train), n_eval=len(valid),
                           macro_f1=f1_score(actual, pred, average="macro"),
                           train_loss=margin_loss(model, train), eval_loss=margin_loss(model, valid),
                           tn=tn, fp=fp, fn=fn, tp=tp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Путь к папке data/demo с пятью JSONL")
    parser.add_argument("--out", type=Path, default=Path("recomputed/text_curves.csv"))
    args = parser.parse_args()
    frame = pd.DataFrame(evaluate(load_data(args.data)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(frame.query("fraction == 1 and fold != 'test'").groupby("variant").macro_f1.mean())
