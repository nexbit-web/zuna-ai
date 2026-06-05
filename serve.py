"""
serve.py — простой HTTP-сервер, чтобы сайт Zunor общался с моделью.

Запуск:
    python serve.py
Сервер поднимется на http://localhost:8000

Как обращаться с сайта (пример запроса):
    POST http://localhost:8000/analyze
    Тело (JSON):  {"text": "течет кран на кухне", "location": "кухня"}

Ответ (JSON): категория, сложность, нужно ли уточнение, текст ответа
и готовый черновик заказа (order_draft) — его сайт превращает в заявку.

Только стандартная библиотека Python, ничего ставить не нужно.
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from brain import Brain

brain = Brain()
HOST, PORT = "0.0.0.0", 8000


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        # Разрешаем запросы с браузера (CORS) — пригодится для сайта.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(200, {"ok": True})

    def do_POST(self):
        if self.path.rstrip("/") != "/analyze":
            return self._send(404, {"error": "используйте /analyze"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            text = (data.get("text") or "").strip()
            if not text:
                return self._send(400, {"error": "поле 'text' обязательно"})
            slots = {"location": data.get("location")}
            lang = data.get("lang")  # необязательно: 'ru' или 'ua'; иначе авто
            self._send(200, brain.analyze(text, slots=slots, lang=lang))
        except Exception as e:
            self._send(500, {"error": str(e)})

    def log_message(self, *args):
        pass  # тише в консоли


if __name__ == "__main__":
    print(f"Zunor API запущен: http://localhost:{PORT}/analyze")
    print("Остановить: Ctrl+C")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
    
    