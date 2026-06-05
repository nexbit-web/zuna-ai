"""
brain.py — ядро принятия решений Zunor.

Загружает обученную нейросеть и предоставляет:
  - predict(text)         -> категория и сложность с уверенностью
  - analyze(text, slots)  -> разбор + ответ на языке пользователя + заказ

Главные правила:
  • модель понимает и русский, и украинский;
  • ОТВЕЧАЕТ на том языке, на котором пишет человек;
  • ЗАКАЗ (категория и сложность в order_draft) — ВСЕГДА на украинском.
"""

import os
import re
import torch
import torch.nn.functional as F

from model import ZunorNet, encode_batch

MODEL_FILE = "zunor_model.pt"

# Если модель уверена меньше этого порога — лучше переспросить у человека.
CONFIDENCE_THRESHOLD = 0.55

# Слова срочности (RU + UA). Простое усиление поверх нейросети.
URGENT_WORDS = ["срочно", "терміново", "затопил", "затопило", "затопили",
                "потоп", "запах гари", "запах гарі", "гарь", "гарі",
                "искрит", "іскрить", "коротит", "коротить", "дым", "дим",
                "газ", "прорвало", "хлещет", "хлище", "залива",
                "горит", "горить", "авария", "аварія",
                "тече зі стелі", "течет с потолка"]

# Канонические категории — на украинском (так они идут в заказ).
# Перевод на русский нужен ТОЛЬКО для общения, не для заказа.
CATEGORY_RU = {
    "Сантехніка": "Сантехника",
    "Електрика": "Электрика",
    "Клінінг": "Клининг",
    "Побутова техніка": "Бытовая техника",
    "Меблі": "Мебель",
    "Вікна та двері": "Окна и двери",
    "Опалення": "Отопление",
    "Оздоблення та ремонт стін": "Отделка и ремонт стен",
}
COMPLEXITY_RU = {"Низька": "низкая", "Середня": "средняя", "Висока": "высокая"}

# Буквы, однозначно указывающие на язык.
_UA_CHARS = set("іїєґ")
_RU_CHARS = set("ыэъё")
# Слова-маркеры (без букв-подсказок встречаются часто).
_UA_WORDS = {"що", "це", "треба", "потрібно", "так", "ні", "будь", "ласка",
             "вікно", "вікна", "двері", "працює", "тече", "сусіди", "зі",
             "кухні", "ванній", "підлогу", "гріють", "взимку", "зламалася",
             "зламався", "зачиняється", "зачиняються", "світло", "стіні"}
_RU_WORDS = {"что", "это", "нужно", "надо", "да", "нет", "пожалуйста",
             "окно", "окна", "дверь", "работает", "течет", "соседи",
             "кухне", "ванной", "пол", "греют", "зимой", "сломалась",
             "сломался", "закрывается", "свет", "стене"}


def detect_lang(text: str) -> str:
    """Грубо определяет язык фразы: 'ua' или 'ru'. По умолчанию 'ru'."""
    t = text.lower()
    ua = sum(ch in _UA_CHARS for ch in t)
    ru = sum(ch in _RU_CHARS for ch in t)
    for w in re.findall(r"[а-яёіїєґ']+", t):
        if w in _UA_WORDS:
            ua += 2
        if w in _RU_WORDS:
            ru += 2
    if ua > ru:
        return "ua"
    return "ru"


class Brain:
    def __init__(self, model_file=MODEL_FILE):
        if not os.path.exists(model_file):
            raise FileNotFoundError(
                f"Модель {model_file} не найдена. Сначала: python train.py")
        data = torch.load(model_file, map_location="cpu", weights_only=False)
        self.categories = data["categories"]
        self.complexities = data["complexities"]
        self.model = ZunorNet(len(self.categories), len(self.complexities))
        self.model.load_state_dict(data["state_dict"])
        self.model.eval()

    def predict(self, text: str) -> dict:
        flat, offsets = encode_batch([text])
        with torch.no_grad():
            out_cat, out_comp = self.model(flat, offsets)
            p_cat = F.softmax(out_cat, dim=1)[0]
            p_comp = F.softmax(out_comp, dim=1)[0]

        cat_idx = int(p_cat.argmax())
        comp_idx = int(p_comp.argmax())
        top = sorted(
            ((self.categories[i], float(p_cat[i])) for i in range(len(self.categories))),
            key=lambda x: x[1], reverse=True,
        )[:3]

        return {
            "category": self.categories[cat_idx],
            "category_confidence": round(float(p_cat[cat_idx]), 3),
            "complexity": self.complexities[comp_idx],
            "complexity_confidence": round(float(p_comp[comp_idx]), 3),
            "top_categories": [{"category": c, "score": round(s, 3)} for c, s in top],
        }

    def analyze(self, text: str, slots: dict | None = None,
                lang: str | None = None) -> dict:
        """Полный разбор. lang можно задать вручную ('ru'/'ua'),
        иначе язык определяется автоматически по тексту."""
        slots = slots or {}
        lang = lang or detect_lang(text)
        p = self.predict(text)
        low = text.lower()

        urgent = any(w in low for w in URGENT_WORDS)
        complexity = p["complexity"]  # всегда украинский (для заказа)
        if urgent and complexity != "Висока":
            complexity = "Висока"

        needs_clarification = p["category_confidence"] < CONFIDENCE_THRESHOLD
        question = self._clarify(p["top_categories"], lang) if needs_clarification else None
        message = (question if needs_clarification
                   else self._compose_message(p["category"], complexity, urgent, lang))

        # ЗАКАЗ — категория и сложность только на украинском.
        order_draft = {
            "category": p["category"],
            "complexity": complexity,
            "urgent": urgent,
            "description": text,
            "location": slots.get("location"),
            "ready_to_submit": (not needs_clarification),
        }

        return {
            "language": lang,                 # язык общения
            "category": p["category"],        # украинский (для заказа)
            "category_confidence": p["category_confidence"],
            "complexity": complexity,         # украинский (для заказа)
            "complexity_confidence": p["complexity_confidence"],
            "urgent": urgent,
            "needs_clarification": needs_clarification,
            "clarifying_question": question,
            "assistant_message": message,     # на языке пользователя
            "top_categories": p["top_categories"],
            "order_draft": order_draft,
        }

    @staticmethod
    def _clarify(top, lang):
        if lang == "ua":
            variants = ", ".join(c["category"] for c in top[:3])
            return ("Уточніть, будь ласка, у чому саме проблема — "
                    f"це ближче до: {variants}? Опишіть детальніше парою слів.")
        variants = ", ".join(CATEGORY_RU.get(c["category"], c["category"])
                             for c in top[:3])
        return ("Уточните, пожалуйста, в чём именно проблема — "
                f"это ближе к: {variants}? Опишите подробнее парой слов.")

    @staticmethod
    def _compose_message(category, complexity, urgent, lang):
        if lang == "ua":
            urgency = " Схоже на термінову ситуацію — рекомендую не відкладати." if urgent else ""
            return (f"Це належить до категорії «{category}», "
                    f"складність — {complexity.lower()}.{urgency} "
                    f"Можу оформити заявку — підтвердіть або додайте деталі.")
        # Русский ответ: категорию и сложность показываем по-русски,
        # но в сам ЗАКАЗ всё равно уйдут украинские значения.
        cat_ru = CATEGORY_RU.get(category, category)
        comp_ru = COMPLEXITY_RU.get(complexity, complexity.lower())
        urgency = " Похоже на срочную ситуацию — рекомендую не откладывать." if urgent else ""
        return (f"Это относится к категории «{cat_ru}», "
                f"сложность — {comp_ru}.{urgency} "
                f"Могу оформить заявку — подтвердите или добавьте детали.")