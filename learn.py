"""
learn.py — добавляет накопленные диалоги в нужные файлы категорий.

Подтверждённые диалоги ассистент сохраняет в feedback.csv.
Этот скрипт раскладывает их по файлам в папке data/:
  - если категория уже есть — дописывает в её файл;
  - если категория новая — создаёт новый файл data/<имя>.csv.

После запусти:  python train.py

Запуск:
    python learn.py
"""

import csv
import glob
import os

from util import slug

DATA_DIR = "data"
FEEDBACK_FILE = "feedback.csv"


def existing_rows():
    """Все уже сохранённые строки + карта категория -> файл."""
    seen = set()
    cat_to_file = {}
    for path in glob.glob(os.path.join(DATA_DIR, "*.csv")):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                row = ((r.get("text") or "").strip(),
                       (r.get("category") or "").strip(),
                       (r.get("complexity") or "").strip())
                if all(row):
                    seen.add(row)
                    cat_to_file.setdefault(row[1], path)
    return seen, cat_to_file


def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["text", "category", "complexity"])
        w.writerow(row)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(FEEDBACK_FILE):
        print("feedback.csv нет — новых данных нет.")
        return

    seen, cat_to_file = existing_rows()
    added, new_categories = 0, set()

    with open(FEEDBACK_FILE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = ((r.get("text") or "").strip(),
                   (r.get("category") or "").strip(),
                   (r.get("complexity") or "").strip())
            if not all(row) or row in seen:
                continue
            category = row[1]
            path = cat_to_file.get(category)
            if path is None:                       # новая категория
                path = os.path.join(DATA_DIR, slug(category) + ".csv")
                cat_to_file[category] = path
                new_categories.add(category)
            append_row(path, row)
            seen.add(row)
            added += 1

    print(f"Добавлено новых примеров: {added}")
    if new_categories:
        print("Появились новые категории:", ", ".join(sorted(new_categories)))
    print("Теперь запусти:  python train.py")


if __name__ == "__main__":
    main()