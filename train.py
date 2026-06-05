"""
train.py — обучение нейросети Zunor.

Запуск:
    python train.py

Что делает:
  1. Читает примеры из data.csv (text, category, complexity).
  2. Обучает нейросеть определять категорию И сложность одновременно.
  3. Показывает точность.
  4. Сохраняет модель в zunor_model.pt

Чтобы модель умнела — добавляй примеры в data.csv и запускай снова.
Можно также подмешать накопленные диалоги: см. learn.py.
"""

import csv
import glob
import os
import random
import sys

import torch
import torch.nn as nn

from model import ZunorNet, encode_batch

DATA_DIR = "data"
MODEL_FILE = "zunor_model.pt"
EPOCHS = 60
LR = 0.01
SEED = 42


def load_data(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    # Запасной вариант: старый одиночный data.csv, если папки нет.
    if not files and os.path.exists("data.csv"):
        files = ["data.csv"]
    if not files:
        print(f"Нет файлов с данными в папке {folder}/.")
        print("Создай папку data/ и положи в неё файлы категорий "
              "(text,category,complexity).")
        sys.exit(1)

    rows = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                text = (row.get("text") or "").strip()
                cat = (row.get("category") or "").strip()
                comp = (row.get("complexity") or "").strip()
                if text and cat and comp:
                    rows.append((text, cat, comp))
    if len(rows) < 10:
        print("Мало примеров — добавь строк в файлы категорий.")
        sys.exit(1)
    print(f"Прочитано файлов: {len(files)}")
    return rows


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    rows = load_data(DATA_DIR)
    random.shuffle(rows)

    categories = sorted({r[1] for r in rows})
    complexities = ["Низька", "Середня", "Висока"]
    cat2i = {c: i for i, c in enumerate(categories)}
    comp2i = {c: i for i, c in enumerate(complexities)}

    print(f"Примеров: {len(rows)} | категорий: {len(categories)}")
    print("Категории:", ", ".join(categories))

    # Отложим 20% на проверку качества.
    n_test = max(1, len(rows) // 5)
    test_rows, train_rows = rows[:n_test], rows[n_test:]

    def split(batch):
        texts = [r[0] for r in batch]
        y_cat = torch.tensor([cat2i[r[1]] for r in batch])
        y_comp = torch.tensor([comp2i[r[2]] for r in batch])
        flat, offsets = encode_batch(texts)
        return flat, offsets, y_cat, y_comp

    tr_flat, tr_off, tr_cat, tr_comp = split(train_rows)
    te_flat, te_off, te_cat, te_comp = split(test_rows)

    model = ZunorNet(len(categories), len(complexities))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    # Взвешивание классов: редкие категории получают больший вес, чтобы
    # крупные (например, Електрика) не "перетягивали" к себе всё подряд.
    def class_weights(labels, mapping):
        counts = [0] * len(mapping)
        for lab in labels:
            counts[mapping[lab]] += 1
        total = sum(counts)
        n = len(mapping)
        w = [total / (n * c) if c else 1.0 for c in counts]
        return torch.tensor(w, dtype=torch.float)

    cat_w = class_weights([r[1] for r in rows], cat2i)
    comp_w = class_weights([r[2] for r in rows], comp2i)
    loss_cat = nn.CrossEntropyLoss(weight=cat_w)
    loss_comp = nn.CrossEntropyLoss(weight=comp_w)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        out_cat, out_comp = model(tr_flat, tr_off)
        loss = loss_cat(out_cat, tr_cat) + loss_comp(out_comp, tr_comp)
        loss.backward()
        optimizer.step()
        if epoch % 15 == 0 or epoch == 1:
            print(f"  эпоха {epoch:>3}  ошибка {loss.item():.3f}")

    # Проверка
    model.eval()
    with torch.no_grad():
        pc, pcomp = model(te_flat, te_off)
        cat_acc = (pc.argmax(1) == te_cat).float().mean().item()
        comp_acc = (pcomp.argmax(1) == te_comp).float().mean().item()
    print(f"\nТочность на проверке — категория: {cat_acc*100:.0f}%, "
          f"сложность: {comp_acc*100:.0f}%")
    print("(на маленьких данных цифры скачут — главное больше примеров)\n")

    # Финальное обучение на ВСЕХ данных перед сохранением.
    all_flat, all_off, all_cat, all_comp = split(rows)
    for _ in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        oc, ocp = model(all_flat, all_off)
        (loss_cat(oc, all_cat) + loss_comp(ocp, all_comp)).backward()
        optimizer.step()

    torch.save({
        "state_dict": model.state_dict(),
        "categories": categories,
        "complexities": complexities,
    }, MODEL_FILE)
    print(f"Модель сохранена в {MODEL_FILE}")
    print("Дальше:  python assistant.py   (диалог)")
    print("    или:  python serve.py      (API для сайта)")


if __name__ == "__main__":
    main()