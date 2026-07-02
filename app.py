import os
import sys
import tempfile
import time
import json
from pathlib import Path
from datetime import datetime

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from speech_recognition.inference import SpeechRecognizer

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac"}
DEFAULT_CHECKPOINT = BASE_DIR / "checkpoints" / "asr" / "best_model.pt"
DEFAULT_TOKENIZER = BASE_DIR / "checkpoints" / "asr" / "tokenizer.json"
DEFAULT_HISTORY = BASE_DIR / "data" / "history.jsonl"
DEFAULT_SUMMARY = BASE_DIR / "checkpoints" / "asr" / "train_summary.json"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("ASR_MAX_UPLOAD_MB", "80")) * 1024 * 1024
_recognizer = None
_load_error = None
_history_store = None


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_model_metrics() -> dict:
    if not DEFAULT_SUMMARY.exists():
        return {}
    try:
        with DEFAULT_SUMMARY.open(encoding="utf-8") as f:
            summary = json.load(f)
        metrics = summary.get("metrics", {})
        validation = metrics.get("validation", {})
        return {
            "epoch": summary.get("epoch") or metrics.get("epoch"),
            "avg_error": metrics.get("avg_error"),
            "train_loss": metrics.get("train_loss"),
            "zh_cer": validation.get("zh", {}).get("CER"),
            "en_wer": validation.get("en", {}).get("WER"),
            "language_accuracy": validation.get("language_accuracy"),
        }
    except Exception:
        return {}


class HistoryStore:
    """识别历史存储器：优先使用MySQL，不可用时退回JSONL文件。"""

    def __init__(self):
        self.mode = "jsonl"
        self.error = None
        self._mysql = None
        if os.getenv("ASR_MYSQL_ENABLED", "0").lower() in {"1", "true", "yes"}:
            self._init_mysql()

    def _init_mysql(self):
        """初始化MySQL存储；连接失败时自动退回JSONL模式。"""

        try:
            import pymysql

            host = os.getenv("ASR_MYSQL_HOST", "127.0.0.1")
            port = int(os.getenv("ASR_MYSQL_PORT", "3306"))
            user = os.getenv("ASR_MYSQL_USER", "root")
            password = os.getenv("ASR_MYSQL_PASSWORD", "")
            database = os.getenv("ASR_MYSQL_DATABASE", "asr_system")
            charset = "utf8mb4"
            conn = pymysql.connect(host=host, port=port, user=user, password=password, charset=charset, autocommit=True)
            with conn.cursor() as cursor:
                cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{database}` DEFAULT CHARACTER SET utf8mb4")
                cursor.execute(f"USE `{database}`")
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS recognition_history (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        filename VARCHAR(255),
                        file_type VARCHAR(20),
                        file_size BIGINT,
                        text_result TEXT,
                        language VARCHAR(20),
                        language_name VARCHAR(50),
                        confidence FLOAT,
                        duration FLOAT,
                        latency FLOAT,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                    """
                )
            self._mysql = {"pymysql": pymysql, "conn": conn, "database": database}
            self.mode = "mysql"
            self.error = None
        except Exception as exc:
            self.mode = "jsonl"
            self.error = str(exc)

    def add(self, record: dict) -> dict:
        record = dict(record)
        record.setdefault("created_at", now_text())
        if self.mode == "mysql":
            return self._add_mysql(record)
        return self._add_jsonl(record)

    def _add_mysql(self, record: dict) -> dict:
        conn = self._mysql["conn"]
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO recognition_history
                (filename, file_type, file_size, text_result, language, language_name, confidence, duration, latency, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    record.get("filename"),
                    record.get("file_type"),
                    record.get("file_size"),
                    record.get("text"),
                    record.get("language"),
                    record.get("language_name"),
                    record.get("confidence"),
                    record.get("duration"),
                    record.get("latency"),
                    record.get("created_at"),
                ),
            )
            record["id"] = cursor.lastrowid
        return record

    def _read_jsonl(self) -> list[dict]:
        if not DEFAULT_HISTORY.exists():
            return []
        rows = []
        with DEFAULT_HISTORY.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows

    def _write_jsonl(self, rows: list[dict]) -> None:
        DEFAULT_HISTORY.parent.mkdir(parents=True, exist_ok=True)
        with DEFAULT_HISTORY.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _add_jsonl(self, record: dict) -> dict:
        rows = self._read_jsonl()
        next_id = max([int(row.get("id", 0)) for row in rows] or [0]) + 1
        record["id"] = next_id
        rows.append(record)

        # 本地JSONL只保留最近200条记录，避免演示期间文件持续膨胀。
        self._write_jsonl(rows[-200:])
        return record

    def list(self, limit: int = 10) -> list[dict]:
        """返回最近识别记录，并限制最大查询数量。"""

        limit = max(1, min(limit, 100))
        if self.mode == "mysql":
            conn = self._mysql["conn"]
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT id, filename, file_type, file_size, text_result, language, language_name,
                           confidence, duration, latency, created_at
                    FROM recognition_history
                    ORDER BY id DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
                rows = []
                for row in cursor.fetchall():
                    rows.append(
                        {
                            "id": row[0],
                            "filename": row[1],
                            "file_type": row[2],
                            "file_size": row[3],
                            "text": row[4],
                            "language": row[5],
                            "language_name": row[6],
                            "confidence": row[7],
                            "duration": row[8],
                            "latency": row[9],
                            "created_at": row[10].strftime("%Y-%m-%d %H:%M:%S") if row[10] else "",
                        }
                    )
                return rows
        return list(reversed(self._read_jsonl()))[:limit]

    def clear(self) -> None:
        if self.mode == "mysql":
            with self._mysql["conn"].cursor() as cursor:
                cursor.execute("DELETE FROM recognition_history")
            return
        if DEFAULT_HISTORY.exists():
            DEFAULT_HISTORY.unlink()


def get_history_store() -> HistoryStore:
    global _history_store
    if _history_store is None:
        _history_store = HistoryStore()
    return _history_store


def load_recognizer():
    """延迟加载ASR模型，并缓存实例供所有Web请求复用。"""

    global _recognizer, _load_error
    checkpoint_path = Path(os.getenv("ASR_CHECKPOINT", str(DEFAULT_CHECKPOINT)))
    tokenizer_path = Path(os.getenv("ASR_TOKENIZER", str(DEFAULT_TOKENIZER)))
    if _recognizer is not None:
        return _recognizer
    try:
        _recognizer = SpeechRecognizer(
            checkpoint_path=str(checkpoint_path),
            tokenizer_path=str(tokenizer_path),
        )
        _load_error = None
    except Exception as exc:  # pragma: no cover
        _recognizer = None
        _load_error = str(exc)
    return _recognizer


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    """接收上传音频，执行模型推理，并保存识别结果。"""

    recognizer = load_recognizer()
    if recognizer is None:
        return jsonify({"error": _load_error or "Model is not available"}), 503
    if "audio" not in request.files:
        return jsonify({"error": "Missing audio file"}), 400
    audio_file = request.files["audio"]
    if not audio_file.filename:
        return jsonify({"error": "Empty filename"}), 400
    if not allowed_file(audio_file.filename):
        return jsonify({"error": "Unsupported file type"}), 400

    suffix = Path(secure_filename(audio_file.filename)).suffix.lower()
    filename = secure_filename(audio_file.filename)
    temp_path = None
    try:
        start = time.perf_counter()

        # 上传文件先落到临时路径，便于torchaudio读取和计算音频时长。
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            audio_file.save(tmp.name)
            temp_path = tmp.name
        file_size = os.path.getsize(temp_path)
        result = recognizer.transcribe(temp_path)
        result["latency"] = round(time.perf_counter() - start, 3)
        record = {
            **result,
            "filename": filename,
            "file_type": suffix.replace(".", "").upper(),
            "file_size": file_size,
        }
        saved = get_history_store().add(record)
        result["history_id"] = saved.get("id")
        return jsonify(result)
    except Exception as exc:  # pragma: no cover
        return jsonify({"error": str(exc)}), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.route("/api/status")
def status():
    recognizer = load_recognizer()
    store = get_history_store()
    return jsonify(
        {
            "model_loaded": recognizer is not None,
            "model_error": _load_error,
            "checkpoint": str(Path(os.getenv("ASR_CHECKPOINT", str(DEFAULT_CHECKPOINT)))),
            "tokenizer": str(Path(os.getenv("ASR_TOKENIZER", str(DEFAULT_TOKENIZER)))),
            "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
            "history_mode": store.mode,
            "history_error": store.error,
            "metrics": load_model_metrics(),
        }
    )


@app.route("/api/history")
def history():
    limit = request.args.get("limit", "10")
    try:
        limit_int = int(limit)
    except ValueError:
        limit_int = 10
    return jsonify({"items": get_history_store().list(limit_int)})


@app.route("/api/history", methods=["DELETE"])
def clear_history():
    get_history_store().clear()
    return jsonify({"ok": True})


@app.errorhandler(404)
def not_found(_error):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def server_error(_error):
    return jsonify({"error": "Internal server error"}), 500


load_recognizer()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
