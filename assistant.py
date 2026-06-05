"""
assistant.py — диалоговый ассистент Zunor.

Запуск:
    python assistant.py

Понимает русский и украинский. Отвечает на языке пользователя.
Заявку (категория и сложность) формирует всегда на украинском.
Подтверждённые случаи сохраняются в feedback.csv для дальнейшего
обучения (см. learn.py).
"""

import csv
import json
import os

from brain import Brain, detect_lang

FEEDBACK_FILE = "feedback.csv"

# Фразы интерфейса на двух языках.
T = {
    "ru": {
        "location": "Zunor: В каком помещении/где это? (можно пропустить)\nВы: ",
        "draft": "--- Черновик заявки ---",
        "confirm": "\nОформить заявку? (да/нет): ",
        "done": "Zunor: Заявка сформирована. Спасибо! (сохранено для обучения)\n",
        "cancel": "Zunor: Хорошо, заявку не оформляю. Опишите новую проблему.\n",
        "you": "Вы: ",
    },
    "ua": {
        "location": "Zunor: У якому приміщенні/де це? (можна пропустити)\nВи: ",
        "draft": "--- Чернетка заявки ---",
        "confirm": "\nОформити заявку? (так/ні): ",
        "done": "Zunor: Заявку сформовано. Дякую! (збережено для навчання)\n",
        "cancel": "Zunor: Добре, заявку не оформлюю. Опишіть нову проблему.\n",
        "you": "Ви: ",
    },
}
YES = {"да", "д", "так", "т", "yes", "y"}
EXIT = {"выход", "вихід", "exit", "quit", "q"}


def ask(prompt):
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print("\nДо зустрічі! / До встречи!")
        raise SystemExit


def save_feedback(text, category, complexity):
    new = not os.path.exists(FEEDBACK_FILE)
    with open(FEEDBACK_FILE, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["text", "category", "complexity"])
        w.writerow([text, category, complexity])


def main():
    brain = Brain()
    # Приветствие на двух языках — язык подхватится с первого сообщения.
    print("Вітаю! Я помічник Zunor. Опишіть, що сталося.")
    print("Здравствуйте! Я помощник Zunor. Опишите, что случилось.")
    print("(вихід / выход)\n")

    while True:
        text = ask("Ви/Вы: ")
        if text.lower() in EXIT:
            print("До зустрічі! / До встречи!")
            break
        if not text:
            continue

        result = brain.analyze(text)
        lang = result["language"]
        t = T[lang]

        # При неуверенности — уточняем на языке пользователя.
        if result["needs_clarification"]:
            print("Zunor:", result["assistant_message"])
            extra = ask(t["you"])
            if extra:
                text = f"{text}. {extra}"
                result = brain.analyze(text, lang=lang)

        # Спросим помещение на том же языке.
        location = ask(t["location"])
        result = brain.analyze(text, slots={"location": location or None}, lang=lang)

        print("\nZunor:", result["assistant_message"])
        print("\n" + t["draft"])
        print(json.dumps(result["order_draft"], ensure_ascii=False, indent=2))
        print("-" * len(t["draft"]))

        if ask(t["confirm"]).lower() in YES:
            save_feedback(text, result["category"], result["complexity"])
            print(t["done"])
        else:
            print(t["cancel"])


if __name__ == "__main__":
    main()