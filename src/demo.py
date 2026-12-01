"""Local HTTP interface for reviewing OrcaHello detection candidates."""

import argparse
import io
import json
import threading
import traceback
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import soundfile as sf
import torch

from src.detector import DEFAULT_WEIGHTS, OrcaDetector

MAX_BYTES = 24 * 1024**2
ASSETS = Path(__file__).resolve().parent
RATES = {
    8000,
    11025,
    12000,
    16000,
    20000,
    22050,
    24000,
    32000,
    44100,
    48000,
    88200,
    96000,
    176400,
    192000,
}


def wav_duration(data):
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Выберите WAV в формате PCM.")
    if int.from_bytes(data[4:8], "little") + 8 > len(data):
        raise ValueError("Файл WAV обрывается до конца записи.")
    try:
        info = sf.info(io.BytesIO(data))
    except (RuntimeError, ValueError) as exc:
        raise ValueError("Не удалось прочитать заголовок WAV.") from exc
    if info.subtype not in {"PCM_U8", "PCM_16", "PCM_24", "PCM_32"} or info.channels not in (1, 2):
        raise ValueError("Нужен PCM WAV с одним или двумя каналами.")
    if info.samplerate not in RATES:
        raise ValueError("Используйте стандартную частоту дискретизации, например 44,1 или 48 кГц.")
    duration = info.frames / info.samplerate
    if not 3 <= duration <= 60:
        raise ValueError("Длительность записи должна быть от 3 до 60 секунд.")
    return duration


class DemoHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self, code, content, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if code == 429:
            self.send_header("Retry-After", "5")
        self.end_headers()
        self.wfile.write(content)

    def json(self, code, value):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self.reply(code, body, "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/":
            self.reply(200, (ASSETS / "demo.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/example.wav":
            self.reply(200, (ASSETS / "bush-point.wav").read_bytes(), "audio/wav")
        else:
            self.json(404, {"error": "Адрес не найден."})

    def do_POST(self):
        if self.path != "/api/detect":
            self.json(404, {"error": "Адрес не найден."})
            return
        if self.headers.get_content_type() != "audio/wav":
            self.json(415, {"error": "Передайте WAV в теле запроса с типом audio/wav."})
            return
        length = self.headers.get("Content-Length", "")
        if not length.isascii() or not length.isdecimal() or len(length) > 12:
            self.json(411, {"error": "Укажите размер WAV в заголовке Content-Length."})
            return
        size = int(length)
        if size > MAX_BYTES:
            self.json(413, {"error": "Размер файла превышает 24 МиБ."})
            return
        if not self.server.slots.acquire(blocking=False):
            self.json(429, {"error": "Детектор занят. Повторите анализ через несколько секунд."})
            return
        try:
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("Файл передан не полностью.")
            duration = wav_duration(data)
            with self.server.inference:
                events = self.server.detector.detect(io.BytesIO(data))
            self.json(200, {"duration": duration, "events": events})
        except ValueError as exc:
            self.json(422, {"error": str(exc)})
        except (ConnectionError, TimeoutError):
            return
        except Exception:
            traceback.print_exc()
            self.json(500, {"error": "Не удалось обработать запись."})
        finally:
            self.server.slots.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8764)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        detector = OrcaDetector(args.weights)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\nПодготовьте веса командой python -m src.detector download\n")
    with ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler) as server:
        server.detector = detector
        server.slots = threading.BoundedSemaphore(2)
        server.inference = threading.Lock()
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        with suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__ == "__main__":
    main()
