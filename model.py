"""
model.py — "мозг" Zunor.

Здесь две вещи:
  1. featurize() — превращает текст в набор числовых признаков
     (слова + сочетания букв). Благодаря буквенным сочетаниям модель
     хорошо понимает разные окончания слов и опечатки в русском языке.
  2. ZunorNet — сама нейросеть. У неё две "головы":
       - определяет КАТЕГОРИЮ проблемы;
       - определяет СЛОЖНОСТЬ проблемы.
     Обе задачи учатся одновременно (так точнее).

Подход называется fastText-style: лёгкий, быстро учится на обычном
процессоре (без видеокарты) и хорошо растёт по качеству, когда примеров
становится больше.
"""

import re
import zlib

import torch
import torch.nn as nn

# Размер "словаря хэшей". Любой признак превращается в число от 0 до N-1.
# Так не нужно хранить огромный словарь, и новые слова не ломают модель.
NUM_BUCKETS = 2 ** 18


def _hash(token: str) -> int:
    """Стабильно превращает строку в число в диапазоне [0, NUM_BUCKETS)."""
    return zlib.crc32(token.encode("utf-8")) % NUM_BUCKETS


def featurize(text: str):
    """Текст -> список номеров признаков (для EmbeddingBag)."""
    text = text.lower().strip()
    words = re.findall(r"[\wа-яёa-z0-9]+", text, flags=re.IGNORECASE)

    features = []

    # 1) Отдельные слова и пары соседних слов (смысл фраз).
    features += [f"w:{w}" for w in words]
    features += [f"ww:{a}_{b}" for a, b in zip(words, words[1:])]

    # 2) Сочетания из 3-5 букв внутри каждого слова (окончания, опечатки).
    for w in words:
        padded = f"<{w}>"
        for n in (3, 4, 5):
            for i in range(len(padded) - n + 1):
                features.append(f"c:{padded[i:i + n]}")

    if not features:
        features = ["<empty>"]

    return [_hash(f) for f in features]


def encode_batch(texts):
    """Готовит данные для EmbeddingBag: плоский список индексов + смещения."""
    flat, offsets = [], []
    pos = 0
    for t in texts:
        ids = featurize(t)
        offsets.append(pos)
        flat.extend(ids)
        pos += len(ids)
    return (torch.tensor(flat, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long))


class ZunorNet(nn.Module):
    """Нейросеть с общим телом и двумя головами: категория и сложность."""

    def __init__(self, num_categories, num_complexity, emb_dim=128, hidden=128):
        super().__init__()
        self.embedding = nn.EmbeddingBag(NUM_BUCKETS, emb_dim, mode="mean")
        self.body = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.head_category = nn.Linear(hidden, num_categories)
        self.head_complexity = nn.Linear(hidden, num_complexity)

    def forward(self, flat_ids, offsets):
        x = self.embedding(flat_ids, offsets)
        x = self.body(x)
        return self.head_category(x), self.head_complexity(x)