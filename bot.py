"""
Личный AI-ассистент в Telegram.
Задачи, напоминания (в т.ч. повторяющиеся), долговременная память, голосовые сообщения.
Мозг — Claude (Anthropic API). Голос — Whisper (OpenAI API, необязательно).
"""
import os
import asyncio
import json
import sqlite3
import logging
import datetime as dt
import calendar
from zoneinfo import ZoneInfo

from anthropic import AsyncAnthropic
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, MessageHandler, CallbackQueryHandler,
    ContextTypes, filters,
)

# ---------- Настройки ----------
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "").strip()
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()
_missing = [n for n, v in (("TELEGRAM_TOKEN", TELEGRAM_TOKEN), ("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY)) if not v]
if _missing:
    raise SystemExit("ОШИБКА: не задана переменная " + ", ".join(_missing) + " — добавьте её в Variables")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()   # для голосовых (платно), необязательно
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()       # для голосовых (бесплатно), необязательно
OWNER_ID = int(os.environ.get("OWNER_ID", "0") or 0)             # необязательно: кто первым нажмёт /start, станет владельцем
MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
TZ = ZoneInfo(os.environ.get("TIMEZONE", "Asia/Tashkent"))
DB_PATH = os.environ.get("DB_PATH") or ("/data/assistant.db" if os.path.isdir("/data") else "assistant.db")
BRIEF_HOUR = int(os.environ.get("BRIEF_HOUR", "8"))               # утренняя сводка, 0 = выкл
HISTORY_LIMIT = 20
_env_gh = os.environ.get("GITHUB_TOKEN", "").strip()
GITHUB_TOKEN_ENV = _env_gh if _env_gh.startswith(("github_pat_", "ghp_")) else ""   # доступ к очереди задач для Claude
TASKS_REPO = os.environ.get("TASKS_REPO", "profexaudit-afk/assistant-tasks").strip()
TIME_FMT = "%Y-%m-%d %H:%M"
WEEKDAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("assistant")
for _noisy in ("httpx", "apscheduler"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)   # не печатать токен в логах

claude = AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
openai_client = None
STT_MODEL = "whisper-1"
if GROQ_API_KEY:
    from openai import AsyncOpenAI
    openai_client = AsyncOpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    STT_MODEL = "whisper-large-v3"
elif OPENAI_API_KEY:
    from openai import AsyncOpenAI
    openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

# Озвучка ответов (только через OpenAI)
tts_client = None
TTS_MODEL = os.environ.get("TTS_MODEL", "gpt-4o-mini-tts")
TTS_VOICE = os.environ.get("TTS_VOICE", "nova")   # молодой звонкий голос
if OPENAI_API_KEY and os.environ.get("VOICE_REPLIES", "1") != "0":
    from openai import AsyncOpenAI
    tts_client = AsyncOpenAI(api_key=OPENAI_API_KEY)


# ---------- База данных ----------
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            remind_at TEXT,
            repeat TEXT,
            status TEXT NOT NULL DEFAULT 'open',
            reminded INTEGER NOT NULL DEFAULT 0,
            created TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            fact TEXT NOT NULL,
            created TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS library_docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL, source TEXT, kind TEXT, chars INTEGER, added TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS outbox (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            peer_id INTEGER NOT NULL, access_hash INTEGER, peer_name TEXT,
            text TEXT NOT NULL, send_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending', notified INTEGER NOT NULL DEFAULT 0,
            created TEXT NOT NULL, error TEXT
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS library_chunks USING fts5(doc_id UNINDEXED, idx UNINDEXED, text);
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            ts TEXT NOT NULL
        );
        """)


def get_owner() -> int:
    if OWNER_ID:
        return OWNER_ID
    with db() as c:
        r = c.execute("SELECT value FROM settings WHERE key='owner'").fetchone()
    return int(r["value"]) if r else 0


def set_owner(uid: int):
    with db() as c:
        c.execute("INSERT OR REPLACE INTO settings(key, value) VALUES ('owner', ?)", (str(uid),))


def get_setting(key: str, default: str = "") -> str:
    with db() as c:
        r = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return r["value"] if r else default


def set_setting(key: str, value: str):
    with db() as c:
        c.execute("INSERT OR REPLACE INTO settings(key, value) VALUES (?, ?)", (key, value))


def migrate_db():
    with db() as c:
        for col in ("kind TEXT DEFAULT 'text'", "media_path TEXT"):
            try:
                c.execute(f"ALTER TABLE outbox ADD COLUMN {col}")
            except sqlite3.OperationalError:
                pass


def now_local() -> dt.datetime:
    return dt.datetime.now(TZ).replace(tzinfo=None, second=0, microsecond=0)


def now_str() -> str:
    return now_local().strftime(TIME_FMT)


def parse_time(s: str) -> dt.datetime:
    return dt.datetime.strptime(s.strip(), TIME_FMT)


def add_months(d: dt.datetime, n: int) -> dt.datetime:
    m = d.month - 1 + n
    y = d.year + m // 12
    m = m % 12 + 1
    day = min(d.day, calendar.monthrange(y, m)[1])
    return d.replace(year=y, month=m, day=day)


def next_occurrence(t: dt.datetime, repeat: str) -> dt.datetime:
    if repeat == "daily":
        return t + dt.timedelta(days=1)
    if repeat == "weekdays":
        t += dt.timedelta(days=1)
        while t.weekday() >= 5:
            t += dt.timedelta(days=1)
        return t
    if repeat == "weekly":
        return t + dt.timedelta(weeks=1)
    if repeat == "monthly":
        return add_months(t, 1)
    raise ValueError(repeat)


# ---------- Инструменты для Claude ----------
TOOLS = [
    {
        "name": "add_task",
        "description": "Создать задачу. Если пользователь назвал время — укажи remind_at, бот напомнит в это время.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Суть задачи, коротко и понятно"},
                "remind_at": {"type": "string", "description": "Когда напомнить, формат 'YYYY-MM-DD HH:MM' по местному времени"},
                "repeat": {"type": "string", "enum": ["none", "daily", "weekdays", "weekly", "monthly"]},
            },
            "required": ["text"],
        },
    },
    {
        "name": "list_tasks",
        "description": "Показать задачи. status: open (по умолчанию), done или all. date: 'YYYY-MM-DD' — только задачи на этот день.",
        "input_schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["open", "done", "all"]},
                "date": {"type": "string"},
            },
        },
    },
    {
        "name": "update_task",
        "description": "Изменить текст, время напоминания или повтор задачи по её id.",
        "input_schema": {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "text": {"type": "string"},
                "remind_at": {"type": "string", "description": "'YYYY-MM-DD HH:MM' или пустая строка, чтобы убрать"},
                "repeat": {"type": "string", "enum": ["none", "daily", "weekdays", "weekly", "monthly"]},
            },
            "required": ["id"],
        },
    },
    {
        "name": "complete_task",
        "description": "Отметить задачу выполненной.",
        "input_schema": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
    },
    {
        "name": "delete_task",
        "description": "Удалить задачу полностью.",
        "input_schema": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
    },
    {"type": "web_search_20250305", "name": "web_search", "max_uses": 5},
    {"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 5, "max_content_tokens": 20000},
    {
        "name": "study_url",
        "description": ("Изучить страницу или файл по ссылке и сохранить ПОЛНЫЙ текст в библиотеку, чтобы потом "
                        "отвечать по нему. Подходит для статей, законов, документов, PDF и книг в открытом доступе "
                        "(общественное достояние, официальные бесплатные публикации). Не используй для пиратских копий."),
        "input_schema": {"type": "object", "properties": {
            "url": {"type": "string"}, "title": {"type": "string", "description": "Название для библиотеки"}},
            "required": ["url", "title"]},
    },
    {
        "name": "save_notes",
        "description": ("Сохранить в библиотеку собственный конспект/знания: например, изученные по нескольким источникам "
                        "ключевые идеи книги, выводы, цитаты (короткие), структуру. Пиши подробно — потом по этому будешь отвечать."),
        "input_schema": {"type": "object", "properties": {
            "title": {"type": "string"}, "text": {"type": "string"}, "sources": {"type": "string"}},
            "required": ["title", "text"]},
    },
    {
        "name": "search_library",
        "description": "Найти в библиотеке (книги, статьи, конспекты) фрагменты по теме вопроса. ВСЕГДА используй перед ответом на вопрос по изученным материалам.",
        "input_schema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Ключевые слова вопроса"},
            "doc_id": {"type": "integer", "description": "Искать только в одном документе (необязательно)"}},
            "required": ["query"]},
    },
    {
        "name": "read_library",
        "description": "Прочитать документ из библиотеки подряд по частям (для пересказа, конспекта, разбора глав).",
        "input_schema": {"type": "object", "properties": {
            "doc_id": {"type": "integer"}, "part": {"type": "integer", "description": "С какой части начать (с 1)"},
            "count": {"type": "integer", "description": "Сколько частей (до 5)"}},
            "required": ["doc_id"]},
    },
    {
        "name": "delete_from_library",
        "description": "Удалить документ из библиотеки по id.",
        "input_schema": {"type": "object", "properties": {"doc_id": {"type": "integer"}}, "required": ["doc_id"]},
    },
    {
        "name": "find_contact",
        "description": "Найти человека среди контактов и чатов личного Telegram Мухаммада по имени (можно латиницей или кириллицей). Нужен перед send_message.",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string", "description": "Имя/фамилия/username"}}, "required": ["query"]},
    },
    {
        "name": "read_chat",
        "description": ("Прочитать переписку Мухаммада с контактом из его личного Telegram (только по его просьбе): "
                        "последние сообщения, за период или с поиском по слову. Затем перескажи/найди нужное. "
                        "Не пересылай содержимое третьим лицам без его явной просьбы."),
        "input_schema": {"type": "object", "properties": {
            "contact_id": {"type": "integer"},
            "limit": {"type": "integer", "description": "Сколько последних сообщений (до 400), по умолчанию 100"},
            "since": {"type": "string", "description": "С какой даты, 'YYYY-MM-DD' (необязательно)"},
            "search": {"type": "string", "description": "Искать сообщения с этим словом (необязательно)"}},
            "required": ["contact_id"]},
    },
    {
        "name": "send_message",
        "description": ("Подготовить сообщение от имени Мухаммада (с его личного Telegram) найденному контакту — сейчас или в указанное время. "
                        "Сообщение НЕ уйдёт, пока Мухаммад не нажмёт «Подтвердить» на карточке, которую бот покажет. "
                        "Пиши текст от первого лица Мухаммада, вежливо, на языке, на котором он общается с этим человеком (по умолчанию — как он попросил)."),
        "input_schema": {"type": "object", "properties": {
            "contact_id": {"type": "integer"}, "text": {"type": "string"},
            "send_at": {"type": "string", "description": "'YYYY-MM-DD HH:MM' по местному времени; пусто — сразу после подтверждения"},
            "kind": {"type": "string", "enum": ["text", "tts", "my_voice"],
                     "description": ("text — обычное сообщение; tts — озвучить text голосом помощницы и отправить голосовым; "
                                     "my_voice — переслать ПОСЛЕДНЕЕ голосовое, которое Мухаммад записал боту (его собственный голос)")}},
            "required": ["contact_id", "text"]},
    },
    {
        "name": "delegate_to_claude",
        "description": ("Передать задачу большому Claude (ассистенту владельца в claude.ai), который умеет "
                        "исследовать интернет, писать документы, посты, код, дорабатывать этого бота и т.п. "
                        "Используй, когда владелец прямо просит передать задачу Claude/Клоду (\"Claude, сделай...\", "
                        "\"передай Клоду...\") или когда задача явно больше, чем ты можешь сделать в чате, и владелец согласен. "
                        "Claude возьмёт задачу в течение часа, результат придёт сюда в Telegram."),
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Короткое название задачи"},
                "details": {"type": "string", "description": "Подробное описание: что сделать, для чего, формат результата, сроки — всё, что сказал владелец, его словами"},
            },
            "required": ["title", "details"],
        },
    },
    {
        "name": "remember",
        "description": ("Сохранить в долговременную память важный факт о пользователе, его бизнесе, людях, "
                        "направлениях, предпочтениях. Используй, когда пользователь учит тебя или сообщает что-то, "
                        "что пригодится в будущем."),
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "description": "Направление: бизнес, семья, здоровье, финансы, люди, предпочтения, проекты и т.п."},
                "fact": {"type": "string"},
            },
            "required": ["category", "fact"],
        },
    },
    {
        "name": "forget",
        "description": "Удалить факт из памяти по его id.",
        "input_schema": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
    },
]


# ---------- Библиотека знаний (книги, статьи, заметки) ----------
CHUNK = 1800


def chunk_text(text: str) -> list:
    import re
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    paras, chunks, cur = text.split("\n\n"), [], ""
    for para in paras:
        while len(para) > CHUNK:
            if cur:
                chunks.append(cur); cur = ""
            chunks.append(para[:CHUNK]); para = para[CHUNK:]
        if len(cur) + len(para) + 2 > CHUNK and cur:
            chunks.append(cur); cur = ""
        cur = (cur + "\n\n" + para) if cur else para
    if cur:
        chunks.append(cur)
    return chunks


def library_add(title: str, text: str, source: str = "", kind: str = "text") -> dict:
    text = (text or "").strip()
    if len(text) < 50:
        return {"error": "Слишком мало текста, чтобы сохранить"}
    chunks = chunk_text(text)
    with db() as c:
        cur = c.execute("INSERT INTO library_docs(title, source, kind, chars, added) VALUES (?,?,?,?,?)",
                        (title.strip()[:200], source[:500], kind, len(text), now_str()))
        doc_id = cur.lastrowid
        c.executemany("INSERT INTO library_chunks(doc_id, idx, text) VALUES (?,?,?)",
                      [(doc_id, i, ch) for i, ch in enumerate(chunks)])
    return {"ok": True, "doc_id": doc_id, "title": title, "chunks": len(chunks), "chars": len(text)}


def library_search(query: str, doc_id=None, limit: int = 6) -> dict:
    import re
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2][:12]
    if not words:
        return {"results": []}
    # грубый «стемминг»: обрезаем окончания, ищем по префиксу — работает и для русского, и для узбекского
    terms = " OR ".join(f'"{w[:max(4, len(w) - 2)]}"*' for w in words)
    sql = ("SELECT c.doc_id, c.idx, c.text, d.title FROM library_chunks c JOIN library_docs d ON d.id = c.doc_id "
           "WHERE library_chunks MATCH ?")
    params = [terms]
    if doc_id:
        sql += " AND c.doc_id = ?"; params.append(int(doc_id))
    sql += " ORDER BY bm25(library_chunks) LIMIT ?"; params.append(int(limit))
    with db() as c:
        rows = c.execute(sql, params).fetchall()
    return {"results": [{"doc_id": r["doc_id"], "book": r["title"], "part": r["idx"] + 1, "text": r["text"]} for r in rows]}


def library_list() -> list:
    with db() as c:
        return [dict(r) for r in c.execute("SELECT id, title, kind, chars, added FROM library_docs ORDER BY id")]


def library_read(doc_id: int, part: int = 1, count: int = 3) -> dict:
    with db() as c:
        d = c.execute("SELECT * FROM library_docs WHERE id=?", (doc_id,)).fetchone()
        if not d:
            return {"error": "Нет такого документа"}
        total = c.execute("SELECT COUNT(*) FROM library_chunks WHERE doc_id=?", (doc_id,)).fetchone()[0]
        rows = c.execute("SELECT idx, text FROM library_chunks WHERE doc_id=? AND idx>=? AND idx<? ORDER BY idx",
                         (doc_id, part - 1, part - 1 + count)).fetchall()
    return {"title": d["title"], "total_parts": total, "parts": [{"part": r["idx"] + 1, "text": r["text"]} for r in rows]}


def library_delete(doc_id: int) -> dict:
    with db() as c:
        c.execute("DELETE FROM library_chunks WHERE doc_id=?", (doc_id,))
        n = c.execute("DELETE FROM library_docs WHERE id=?", (doc_id,)).rowcount
    return {"ok": bool(n)}


def extract_text(data: bytes, filename: str) -> str:
    import io
    name = (filename or "").lower()
    if name.endswith(".pdf") or data[:4] == b"%PDF":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((pg.extract_text() or "") for pg in reader.pages)
    if name.endswith(".epub"):
        from ebooklib import epub, ITEM_DOCUMENT
        from bs4 import BeautifulSoup
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".epub") as f:
            f.write(data); f.flush()
            book = epub.read_epub(f.name)
        return "\n\n".join(BeautifulSoup(it.get_content(), "html.parser").get_text("\n")
                             for it in book.get_items_of_type(ITEM_DOCUMENT))
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        return "\n\n".join(p.text for p in d.paragraphs)
    if name.endswith((".html", ".htm")):
        from bs4 import BeautifulSoup
        return BeautifulSoup(data, "html.parser").get_text("\n")
    for enc in ("utf-8", "cp1251", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return ""


def fetch_url_text(url: str) -> tuple:
    """Скачать страницу/файл и вернуть (заголовок, текст)."""
    import httpx
    from bs4 import BeautifulSoup
    r = httpx.get(url, timeout=40, follow_redirects=True,
                  headers={"User-Agent": "Mozilla/5.0 (assistant-bot; personal study)"})
    r.raise_for_status()
    ctype = r.headers.get("content-type", "")
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        return url.rsplit("/", 1)[-1], extract_text(r.content, "file.pdf")
    if "html" in ctype or "<html" in r.text[:500].lower():
        soup = BeautifulSoup(r.text, "html.parser")
        for t in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
            t.decompose()
        title = (soup.title.string.strip() if soup.title and soup.title.string else url)
        main = soup.find("article") or soup.find("main") or soup.body or soup
        return title, main.get_text("\n")
    return url.rsplit("/", 1)[-1], extract_text(r.content, url)


# ---------- Очередь задач для Claude (GitHub Issues) ----------
def gh_token() -> str:
    return get_setting("github_token", "") or GITHUB_TOKEN_ENV


def gh_headers() -> dict:
    return {"Authorization": f"Bearer {gh_token()}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "assistant-bot"}


def create_claude_task(title: str, details: str) -> dict:
    if not gh_token():
        return {"error": "Передача задач Claude не настроена (нет GITHUB_TOKEN)"}
    import httpx
    body = (f"{details}\n\n---\nОтправлено из Telegram-бота: {now_str()} ({TZ.key}).\n"
            "Результат напишите комментарием к этой задаче и поставьте метку `done` — бот перешлёт его владельцу.")
    r = httpx.post(f"https://api.github.com/repos/{TASKS_REPO}/issues", headers=gh_headers(),
                   json={"title": title, "body": body, "labels": ["claude"]}, timeout=20)
    if r.status_code >= 300:
        return {"error": f"GitHub {r.status_code}: {r.text[:200]}"}
    return {"ok": True, "number": r.json()["number"]}


def task_row(r) -> dict:
    return {"id": r["id"], "text": r["text"], "remind_at": r["remind_at"],
            "repeat": r["repeat"], "status": r["status"]}


def run_tool(name: str, a: dict) -> dict:
    try:
        with db() as c:
            if name == "add_task":
                remind = a.get("remind_at") or None
                if remind:
                    remind = parse_time(remind).strftime(TIME_FMT)
                repeat = a.get("repeat")
                repeat = None if repeat in (None, "none") else repeat
                if repeat and not remind:
                    return {"error": "Для повторяющейся задачи нужно время remind_at"}
                cur = c.execute(
                    "INSERT INTO tasks(text, remind_at, repeat, created) VALUES (?,?,?,?)",
                    (a["text"], remind, repeat, now_str()))
                return {"ok": True, "id": cur.lastrowid, "remind_at": remind, "repeat": repeat}

            if name == "list_tasks":
                status = a.get("status", "open")
                q, p = "SELECT * FROM tasks", []
                conds = []
                if status != "all":
                    conds.append("status=?"); p.append(status)
                if a.get("date"):
                    conds.append("remind_at LIKE ?"); p.append(a["date"] + "%")
                if conds:
                    q += " WHERE " + " AND ".join(conds)
                q += " ORDER BY remind_at IS NULL, remind_at, id LIMIT 100"
                return {"tasks": [task_row(r) for r in c.execute(q, p)]}

            if name == "update_task":
                r = c.execute("SELECT * FROM tasks WHERE id=?", (a["id"],)).fetchone()
                if not r:
                    return {"error": "Задача не найдена"}
                text = a.get("text") or r["text"]
                remind = r["remind_at"]
                reminded = r["reminded"]
                if "remind_at" in a:
                    remind = parse_time(a["remind_at"]).strftime(TIME_FMT) if a["remind_at"] else None
                    reminded = 0
                repeat = r["repeat"]
                if "repeat" in a:
                    repeat = None if a["repeat"] == "none" else a["repeat"]
                c.execute("UPDATE tasks SET text=?, remind_at=?, repeat=?, reminded=? WHERE id=?",
                          (text, remind, repeat, reminded, a["id"]))
                return {"ok": True}

            if name == "complete_task":
                n = c.execute("UPDATE tasks SET status='done' WHERE id=?", (a["id"],)).rowcount
                return {"ok": bool(n)}

            if name == "delete_task":
                n = c.execute("DELETE FROM tasks WHERE id=?", (a["id"],)).rowcount
                return {"ok": bool(n)}

            if name == "study_url":
                try:
                    title, text = fetch_url_text(a["url"])
                except Exception as e:
                    return {"error": f"Не удалось открыть ссылку: {e}"}
                return library_add(a.get("title") or title, text, a["url"], "url")
            if name == "save_notes":
                return library_add(a["title"], a["text"], a.get("sources", ""), "notes")
            if name == "search_library":
                return library_search(a["query"], a.get("doc_id"))
            if name == "read_library":
                return library_read(int(a["doc_id"]), int(a.get("part", 1)), min(int(a.get("count", 3)), 5))
            if name == "delete_from_library":
                return library_delete(int(a["doc_id"]))
            if name == "send_message":
                return outbox_create(int(a["contact_id"]), a.get("text", ""), a.get("send_at") or "", a.get("kind") or "text")
            if name == "delegate_to_claude":
                return create_claude_task(a["title"], a["details"])

            if name == "remember":
                cur = c.execute("INSERT INTO memory(category, fact, created) VALUES (?,?,?)",
                                (a["category"].strip().lower(), a["fact"], now_str()))
                return {"ok": True, "id": cur.lastrowid}

            if name == "forget":
                n = c.execute("DELETE FROM memory WHERE id=?", (a["id"],)).rowcount
                return {"ok": bool(n)}

        return {"error": f"Неизвестный инструмент {name}"}
    except ValueError:
        return {"error": "Неверный формат времени, нужно 'YYYY-MM-DD HH:MM'"}
    except Exception as e:
        log.exception("tool error")
        return {"error": str(e)}


# ---------- Промпт и диалог ----------
def build_system() -> str:
    n = now_local()
    with db() as c:
        facts = c.execute("SELECT id, category, fact FROM memory ORDER BY category, id LIMIT 300").fetchall()
        tasks = c.execute("SELECT * FROM tasks WHERE status='open' "
                          "ORDER BY remind_at IS NULL, remind_at LIMIT 40").fetchall()
    mem = "\n".join(f"[{f['id']}] ({f['category']}) {f['fact']}" for f in facts) or "пока пусто"
    lib = "\n".join(f"{d['id']} — {d['title']}" for d in library_list()) or "пока пусто"
    tgstate = "подключён" if tg_ready() else "НЕ подключён"
    tl = "\n".join(
        f"#{t['id']} {t['text']}" + (f" — {t['remind_at']}" if t['remind_at'] else "")
        + (f" (повтор: {t['repeat']})" if t['repeat'] else "")
        for t in tasks) or "нет"
    return f"""Ты — личный AI-ассистент владельца. Языки: отвечай ТОЛЬКО на русском или узбекском. Если владелец пишет или говорит по-узбекски — отвечай по-узбекски (латиницей), иначе — по-русски. На английском и других языках не отвечай никогда: даже если вопрос задан по-английски, отвечай по-русски.
Обращайся к владельцу по имени — Мухаммад — или просто без обращения, никогда не называй его «хозяин». Обращайся строго на «Вы» (с вежливыми формами: «Вам», «Ваши», «напомню Вам»), никогда на «ты».
Стиль: коротко, по делу, вежливо и тепло, без воды. Ты в Telegram, поэтому без длинных простыней.

Сейчас: {n.strftime(TIME_FMT)}, {WEEKDAYS[n.weekday()]} (часовой пояс {TZ.key}).

Твои обязанности:
1. Принимать задачи и идеи. Если есть время («завтра в 10», «через 2 часа», «в пятницу утром») — сразу создавай задачу с remind_at. «Утром» = 09:00, «днём» = 14:00, «вечером» = 19:00, если не сказано иное. Если времени нет — создай задачу без напоминания и одной фразой спроси, напомнить ли.
2. Повторяющиеся дела («каждый день», «по будням», «каждый месяц 5-го») — используй repeat.
3. Учиться: когда владелец рассказывает о себе, бизнесе, людях, целях, правилах — сохраняй через remember. Не дублируй то, что уже есть в памяти.
3а. Если владелец говорит «Claude, …», «Клод, …», «передай Клоду …» — это задача для большого Claude: сразу вызови delegate_to_claude, подробно и его словами описав задачу, и ответь, что передала и результат придёт в течение часа.
4. Помогать думать: планировать, расписывать идеи по шагам, давать советы с учётом памяти.
5. После действия подтверждай одной строкой: что записал и когда напомнишь.

Важные правила честности:
- Говори «записал/изменил/удалил» ТОЛЬКО если в этом ответе действительно вызвал инструмент и он вернул ok. Иначе сначала вызови инструмент.
- Реальное состояние задач — это список «Открытые задачи» ниже, он всегда актуален. Верь ему.
- Строки «[Служебно — действия…]» в истории — это журнал твоих прошлых действий; пользователю их не показывай и не цитируй.
- Ты УМЕЕШЬ отвечать голосом: на голосовые сообщения бот автоматически озвучивает твой ответ женским голосом, а если в текстовом сообщении просят ответить голосом — тоже. Никогда не говори, что не можешь ответить голосом.

Библиотека (изученные книги и материалы, id — название):
{lib}

Сообщения людям от имени Мухаммада:
- Личный Telegram Мухаммада {tgstate}. Если просят написать кому-то (сейчас или в какое-то время) — find_contact, затем send_message с готовым текстом. Сообщение уйдёт только после его подтверждения кнопкой — так и скажи.
- Переписка Мухаммада — строго конфиденциальна: читай её только когда он прямо просит, отвечай только ему, не цитируй больше нужного, никогда не передавай её содержимое другим людям, Claude-задачам или в память (remember), если он прямо не попросил.
- Переписку с контактами, у которых read_blocked=true (например, MLK), читать запрещено — бот всё равно откажет. Не пытайся обойти запрет; писать им — только по прямой просьбе Мухаммада.
- «Что писал / о чём договорились / найди в чате с X» → find_contact, затем read_chat (можно с since или search) и кратко перескажи по делу, с датами.
- Голосом: «отправь голосовым»/«скажи голосом» → kind=tts (озвучка голосом помощницы). «Отправь моё голосовое / эту запись» → kind=my_voice (пересылается последняя запись Мухаммада; если он прислал голосовое, содержание которого и есть сообщение для человека, а сам попросил его отправить — тоже my_voice).
- Если контакт не найден или найдено несколько — уточни. Если Telegram не подключён — скажи, что нужно один раз выполнить /tglogin.

Обучение и книги:
- У тебя есть поиск в интернете (web_search) и чтение страниц (web_fetch). Пользуйся ими для актуальных вопросов (законы, налоги, курсы, новости) и когда просят что-то найти.
- «Найди книгу X и изучи»: найди её в интернете. Если полный текст законно доступен бесплатно (общественное достояние, официальная бесплатная публикация) — study_url. Если книга защищена авторским правом — не ищи пиратские копии: изучи 3–5 хороших источников о ней (описание издателя, обзоры, разборы ключевых идей) и сохрани подробный конспект через save_notes; затем скажи, что для полного изучения Мухаммад может прислать файл книги (PDF/EPUB), который у него есть, — ты прочитаешь её целиком.
- На вопросы по изученному: сначала search_library, отвечай по найденным фрагментам и указывай книгу; если в библиотеке нет ответа — так и скажи.

Долговременная память (id, направление, факт):
{mem}

Открытые задачи:
{tl}
"""


def load_history() -> list:
    with db() as c:
        rows = c.execute("SELECT role, content FROM history ORDER BY id DESC LIMIT ?",
                         (HISTORY_LIMIT,)).fetchall()
    msgs = [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    return msgs


def save_history(role: str, content: str):
    with db() as c:
        c.execute("INSERT INTO history(role, content, ts) VALUES (?,?,?)", (role, content, now_str()))
        c.execute("DELETE FROM history WHERE id NOT IN (SELECT id FROM history ORDER BY id DESC LIMIT 100)")


_server_tools_ok = True


def strip_thinking(messages):
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            c = [b for b in c if (getattr(b, "type", None) or (b.get("type") if isinstance(b, dict) else None))
                 not in ("thinking", "redacted_thinking")]
            if not c:
                continue
        out.append({"role": m["role"], "content": c})
    return out


async def call_claude(messages, system):
    """Вызов Claude; system фиксирован на весь ход (иначе блоки размышлений становятся недействительными)."""
    global _server_tools_ok
    import anthropic as _a
    tools = TOOLS if _server_tools_ok else [t for t in TOOLS if "input_schema" in t]
    try:
        return await claude.messages.create(model=MODEL, max_tokens=3000, system=system,
                                            tools=tools, messages=messages)
    except _a.BadRequestError as e:
        msg = str(e)
        if "thinking" in msg and "signature" in msg:
            log.warning("Убираю блоки размышлений и повторяю: %s", msg[:200])
            return await claude.messages.create(model=MODEL, max_tokens=3000, system=system,
                                                tools=tools, messages=strip_thinking(messages))
        if _server_tools_ok and ("web_" in msg or "tool" in msg.lower()):
            log.warning("Веб-инструменты отключены: %s", e)
            _server_tools_ok = False
            return await call_claude(messages, system)
        raise


async def ask_claude(user_text: str) -> str:
    messages = load_history() + [{"role": "user", "content": user_text}]
    text = ""
    actions = []
    system = build_system()          # один и тот же на весь ход
    for _ in range(12):
        resp = await call_claude(messages, system)
        results = []
        for b in resp.content:
            if b.type == "tool_use":
                if b.name in ("find_contact", "read_chat"):
                    try:
                        if b.name == "find_contact":
                            out = await tg_find_contact(b.input.get("query", ""))
                        else:
                            out = await tg_read_chat(int(b.input["contact_id"]), b.input.get("limit") or 100,
                                                     b.input.get("since") or "", b.input.get("search") or "")
                    except Exception as e:
                        log.exception(b.name); out = {"error": str(e)}
                else:
                    out = await asyncio.to_thread(run_tool, b.name, b.input)
                log.info("tool %s -> %s", b.name,
                         "ok" if isinstance(out, dict) and not out.get("error") else str(out)[:200])   # без содержимого переписки
                short_in = {k: (v[:80] + "…" if isinstance(v, str) and len(v) > 80 else v) for k, v in b.input.items()}
                short_out = ({k: v for k, v in out.items() if k not in ("results", "text", "contacts", "parts")}
                             if isinstance(out, dict) else out)
                actions.append(f"{b.name}({json.dumps(short_in, ensure_ascii=False)}) -> {json.dumps(short_out, ensure_ascii=False)[:300]}")
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out, ensure_ascii=False)[:60000]})
            elif b.type == "server_tool_use":
                actions.append(f"{b.name}({json.dumps(b.input, ensure_ascii=False)[:120]})")
        if resp.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": resp.content})
            continue
        if resp.stop_reason == "tool_use" and results:
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": results})
            continue
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        break
    text = text or "Готово."
    save_history("user", user_text)
    note = ("\n\n[Служебно — действия, выполненные в этом ответе: " + "; ".join(actions) + "]") if actions else ""
    save_history("assistant", text + note)
    return text


# ---------- Личный аккаунт Telegram владельца (Telethon) ----------
_tg_client = None
LOGIN = {}          # состояние входа: step, phone, phone_code_hash, client

TRANSLIT = str.maketrans({"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j", "з": "z",
                          "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
                          "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh",
                          "ъ": "", "ы": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h"})


def norm_name(x: str) -> str:
    import re
    x = (x or "").lower().translate(TRANSLIT)
    x = x.replace("kh", "x").replace("'", "").replace("`", "").replace("ʻ", "")
    return re.sub(r"[^a-z0-9 ]+", "", x)


# ---------- Жёсткий запрет на чтение переписки с отдельными контактами ----------
# Список задаётся в коде (+ переменная NO_READ_CHATS и команда владельца /nochat add).
# Ассистент (Claude) не может его изменить: у него нет инструмента для записи настроек.
NO_READ_DEFAULT = ["mlk_miir", "mlk"]          # username или слово в имени; контакт MLK
NO_READ_EXTRA = [x.strip() for x in os.environ.get("NO_READ_CHATS", "").split(",") if x.strip()]


def _noread_rules() -> tuple:
    """Возвращает (ids, usernames, name_words) из кода, env и настроек владельца."""
    ids, unames, words = set(), set(), set()
    try:
        extra = json.loads(get_setting("noread_rules", "[]") or "[]")
    except Exception:
        extra = []
    for x in NO_READ_DEFAULT + NO_READ_EXTRA + list(extra):
        x = str(x).strip().lower().lstrip("@")
        if not x:
            continue
        if x.lstrip("-").isdigit():
            ids.add(int(x))
        else:
            unames.add(x)
            words.add(norm_name(x).replace(" ", ""))
    try:
        ids |= {int(i) for i in json.loads(get_setting("noread_ids", "[]") or "[]")}
    except Exception:
        pass
    return ids, unames, words


def is_read_blocked(user_id=None, username: str = "", first: str = "", last: str = "", name: str = "") -> bool:
    ids, unames, words = _noread_rules()
    if user_id is not None and int(user_id) in ids:
        return True
    u = (username or "").lower().lstrip("@")
    if u and (u in unames or any(w and w in u for w in words)):
        return True
    full = " ".join(filter(None, [first, last, name]))
    tokens = set(norm_name(full).split())
    compact = norm_name(full).replace(" ", "")
    return any(w and (w in tokens or w == compact) for w in words)


def remember_blocked_id(user_id: int):
    try:
        cur = set(json.loads(get_setting("noread_ids", "[]") or "[]"))
    except Exception:
        cur = set()
    if int(user_id) not in cur:
        cur.add(int(user_id))
        set_setting("noread_ids", json.dumps(sorted(cur)))


NO_READ_MSG = ("Чтение переписки с этим контактом запрещено владельцем на уровне кода бота. "
               "Содержимое не выдаётся. Писать ему можно только по прямой просьбе Мухаммада и после его подтверждения кнопкой.")


def tg_ready() -> bool:
    return bool(get_setting("tg_session") and get_setting("tg_api_id") and get_setting("tg_api_hash"))


async def get_tg_client():
    """Клиент личного аккаунта владельца (или None, если не подключён)."""
    global _tg_client
    if not tg_ready():
        return None
    if _tg_client is None:
        from telethon import TelegramClient
        from telethon.sessions import StringSession
        _tg_client = TelegramClient(StringSession(get_setting("tg_session")),
                                    int(get_setting("tg_api_id")), get_setting("tg_api_hash"))
    if not _tg_client.is_connected():
        await _tg_client.connect()
    if not await _tg_client.is_user_authorized():
        return None
    return _tg_client


async def tg_find_contact(query: str) -> dict:
    client = await get_tg_client()
    if not client:
        return {"error": "Личный Telegram не подключён. Мухаммаду нужно выполнить /tglogin."}
    from telethon.tl.functions.contacts import GetContactsRequest
    from telethon.tl.types import User
    q = norm_name(query)
    words = [w for w in q.split() if w]
    found, seen = [], set()

    def consider(u):
        if not isinstance(u, User) or u.bot or u.deleted or u.id in seen:
            return
        full = " ".join(filter(None, [u.first_name, u.last_name]))
        hay = norm_name(full + " " + (u.username or ""))
        blocked = is_read_blocked(u.id, u.username or "", u.first_name or "", u.last_name or "")
        if blocked:
            remember_blocked_id(u.id)      # запоминаем ID, чтобы запрет действовал даже при смене имени
        if words and all(w in hay for w in words):
            seen.add(u.id)
            found.append({"contact_id": u.id, "name": full or u.username, "username": u.username,
                          "read_blocked": blocked,
                          "phone": ("+" + u.phone[-4:].rjust(len(u.phone), "•")) if u.phone else None,
                          "_hash": u.access_hash})

    res = await client(GetContactsRequest(hash=0))
    for u in getattr(res, "users", []):
        consider(u)
    async for d in client.iter_dialogs(limit=300):
        consider(d.entity)
    for f in found:
        with db() as c:
            c.execute("INSERT OR REPLACE INTO settings(key, value) VALUES (?, ?)",
                      (f"peer:{f['contact_id']}", json.dumps({"hash": f["_hash"], "name": f["name"]})))
    return {"contacts": [{k: v for k, v in f.items() if k != "_hash"} for f in found[:8]],
            "note": ("Если найдено несколько — уточни у Мухаммада, кому именно. "
                     "read_blocked=true — переписку с этим человеком читать НЕЛЬЗЯ (запрет в коде).")}


VOICE_DIR = os.path.join(os.path.dirname(os.path.abspath(DB_PATH)), "voices")


async def tg_read_chat(contact_id: int, limit: int = 100, since: str = "", search: str = "") -> dict:
    if is_read_blocked(contact_id):                       # проверка 1: по ID, до любых обращений к Telegram
        log.info("read_chat: отказ (контакт под запретом)")
        return {"error": NO_READ_MSG, "blocked": True}
    if get_setting("chat_read", "on") != "on":
        return {"error": "Чтение переписки выключено владельцем (/privacy). Скажи Мухаммаду, что его можно включить командой /privacy."}
    client = await get_tg_client()
    if not client:
        return {"error": "Личный Telegram не подключён (/tglogin)."}
    peer_s = get_setting(f"peer:{contact_id}")
    if not peer_s:
        return {"error": "Сначала найди контакт через find_contact"}
    peer = json.loads(peer_s)
    if is_read_blocked(contact_id, name=peer.get("name", "")):   # проверка 2: по сохранённому имени
        remember_blocked_id(contact_id)
        return {"error": NO_READ_MSG, "blocked": True}
    from telethon.tl.types import InputPeerUser
    ip = InputPeerUser(contact_id, peer["hash"])
    try:                                                   # проверка 3: актуальные данные контакта из Telegram
        ent = await client.get_entity(ip)
    except Exception:
        return {"error": "Не удалось проверить контакт — чтение отменено из соображений безопасности."}
    if is_read_blocked(getattr(ent, "id", contact_id), getattr(ent, "username", "") or "",
                       getattr(ent, "first_name", "") or "", getattr(ent, "last_name", "") or ""):
        remember_blocked_id(contact_id)
        log.info("read_chat: отказ (контакт под запретом)")
        return {"error": NO_READ_MSG, "blocked": True}
    limit = max(1, min(int(limit or 100), 400))
    since_dt = None
    if since:
        since_dt = parse_time(since if " " in since else since + " 00:00").replace(tzinfo=TZ)
    out = []
    kwargs = {"limit": limit}
    if search:
        kwargs["search"] = search
    async for m in client.iter_messages(ip, **kwargs):
        if since_dt and m.date.astimezone(TZ) < since_dt:
            break
        who = "Мухаммад" if m.out else peer["name"]
        body = m.message or ""
        if m.voice:
            body = (body + " [голосовое]").strip()
        elif m.media:
            body = (body + " [файл/медиа]").strip()
        if body:
            out.append(f"{m.date.astimezone(TZ).strftime('%d.%m %H:%M')} {who}: {body}")
    out.reverse()
    text = "\n".join(out)
    return {"chat_with": peer["name"], "messages": len(out), "text": text[-40000:]}


def outbox_create(contact_id: int, text: str, send_at: str, kind: str = "text") -> dict:
    peer = get_setting(f"peer:{contact_id}")
    if not peer:
        return {"error": "Сначала найди контакт через find_contact"}
    peer = json.loads(peer)
    when = parse_time(send_at).strftime(TIME_FMT) if send_at else now_str()
    media = None
    if kind == "my_voice":
        last = os.path.join(VOICE_DIR, "last.ogg")
        if not os.path.exists(last):
            return {"error": "Нет записанного голосового: пусть Мухаммад сначала запишет голосовое для этого человека"}
        import shutil, time
        media = os.path.join(VOICE_DIR, f"out_{int(time.time() * 1000)}.ogg")
        shutil.copy(last, media)
        text = text or "(голосовое сообщение Мухаммада)"
    elif kind == "tts" and not tts_client:
        return {"error": "Озвучка не подключена (нет OPENAI_API_KEY)"}
    with db() as c:
        cur = c.execute("INSERT INTO outbox(peer_id, access_hash, peer_name, text, send_at, created, kind, media_path) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (contact_id, peer["hash"], peer["name"], text, when, now_str(), kind, media))
    return {"ok": True, "outbox_id": cur.lastrowid, "status": "ждёт подтверждения Мухаммада кнопкой",
            "to": peer["name"], "send_at": when, "kind": kind}


def outbox_keyboard(oid: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[InlineKeyboardButton("✅ Подтвердить", callback_data=f"obok:{oid}"),
                                  InlineKeyboardButton("✖️ Отменить", callback_data=f"obno:{oid}")]])


async def notify_pending_outbox(bot, chat_id: int):
    with db() as c:
        rows = c.execute("SELECT * FROM outbox WHERE status='pending' AND notified=0").fetchall()
        c.execute("UPDATE outbox SET notified=1 WHERE status='pending' AND notified=0")
    for r in rows:
        when = "сразу" if r["send_at"] <= now_str() else r["send_at"]
        kind = r["kind"] or "text"
        title = {"text": "✉️ Сообщение", "tts": "🔊 Голосовое (голос помощницы)", "my_voice": "🎙 Ваше голосовое"}[kind]
        body = r["text"] if kind != "my_voice" else "(Ваша последняя запись)"
        warn = ("⚠️ Контакт из защищённого списка — проверьте внимательно.\n"
                if is_read_blocked(r["peer_id"], name=r["peer_name"] or "") else "")
        await bot.send_message(chat_id,
            f"{warn}{title} от Вашего имени\nКому: {r['peer_name']}\nКогда: {when}\n\n{body}",
            reply_markup=outbox_keyboard(r["id"]))
        if kind == "my_voice" and r["media_path"] and os.path.exists(r["media_path"]):
            with open(r["media_path"], "rb") as f:
                await bot.send_voice(chat_id, f, caption="Эту запись отправлю")


async def tg_send_outbox_row(r) -> str:
    client = await get_tg_client()
    if not client:
        return "личный Telegram не подключён"
    from telethon.tl.types import InputPeerUser
    peer = InputPeerUser(r["peer_id"], r["access_hash"] or 0)
    kind = (r["kind"] if "kind" in r.keys() else None) or "text"
    try:
        if kind == "text":
            await client.send_message(peer, r["text"])
        elif kind == "my_voice":
            await client.send_file(peer, r["media_path"], voice_note=True)
        elif kind == "tts":
            resp = await tts_client.audio.speech.create(
                model=TTS_MODEL, voice=get_setting("voice", TTS_VOICE), input=clean_for_speech(r["text"]),
                response_format="opus", instructions=VOICE_STYLE)
            import io
            buf = io.BytesIO(resp.content); buf.name = "voice.ogg"
            await client.send_file(peer, buf, voice_note=True)
        return ""
    except Exception as e:
        log.exception("outbox send")
        return str(e)


async def check_outbox(ctx: ContextTypes.DEFAULT_TYPE):
    owner = get_owner()
    if not owner:
        return
    with db() as c:
        rows = c.execute("SELECT * FROM outbox WHERE status='confirmed' AND send_at<=?", (now_str(),)).fetchall()
    for r in rows:
        err = await tg_send_outbox_row(r)
        with db() as c:
            c.execute("UPDATE outbox SET status=?, error=? WHERE id=?", ("failed" if err else "sent", err or None, r["id"]))
        await ctx.bot.send_message(owner, f"⚠️ Не отправилось {r['peer_name']}: {err}" if err
                                   else f"📨 Отправлено {r['peer_name']}: «{r['text'][:80]}»")
        save_history("assistant", f"[Служебно — сообщение #{r['id']} для {r['peer_name']} {'НЕ отправлено' if err else 'отправлено'}]")


# --- вход в личный аккаунт через бота ---
async def cmd_tglogin(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    args = ctx.args or []
    try:
        await update.message.delete()
    except Exception:
        pass
    chat = update.effective_chat.id
    if len(args) == 2 and args[0].isdigit():
        set_setting("tg_api_id", args[0]); set_setting("tg_api_hash", args[1])
    if not (get_setting("tg_api_id") and get_setting("tg_api_hash")):
        await ctx.bot.send_message(chat,
            "Шаг 1. Откройте my.telegram.org → войдите по номеру → API development tools → создайте приложение "
            "(любое название). Затем пришлите сюда:\n/tglogin api_id api_hash\n(два значения через пробел)")
        return
    from telethon import TelegramClient
    from telethon.sessions import StringSession
    client = TelegramClient(StringSession(), int(get_setting("tg_api_id")), get_setting("tg_api_hash"))
    await client.connect()
    LOGIN.clear(); LOGIN.update({"step": "phone", "client": client})
    await ctx.bot.send_message(chat, "Шаг 2. Пришлите номер телефона Вашего Telegram в формате +998XXXXXXXXX")


async def login_step(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> bool:
    """Обрабатывает сообщения во время входа. True — сообщение поглощено."""
    if not LOGIN.get("step"):
        return False
    import re
    text = (update.message.text or "").strip()
    try:
        await update.message.delete()
    except Exception:
        pass
    chat = update.effective_chat.id
    client = LOGIN["client"]
    if text.lower() in ("отмена", "cancel", "/cancel"):
        LOGIN.clear(); await ctx.bot.send_message(chat, "Вход отменён."); return True
    try:
        if LOGIN["step"] == "phone":
            phone = re.sub(r"[^\d+]", "", text)
            sent = await client.send_code_request(phone)
            LOGIN.update({"step": "code", "phone": phone, "hash": sent.phone_code_hash})
            await ctx.bot.send_message(chat,
                "Шаг 3. Telegram прислал Вам код. ВАЖНО: пришлите его с буквами между цифрами, "
                "например код 12345 пишите так: 1a2b3c4d5 — иначе Telegram заблокирует код.")
        elif LOGIN["step"] == "code":
            code = re.sub(r"\D", "", text)
            from telethon.errors import SessionPasswordNeededError
            try:
                await client.sign_in(LOGIN["phone"], code, phone_code_hash=LOGIN["hash"])
            except SessionPasswordNeededError:
                LOGIN["step"] = "password"
                await ctx.bot.send_message(chat, "Шаг 4. У Вас включён облачный пароль. Пришлите его (сообщение сразу удалю).")
                return True
            await finish_login(ctx, chat)
        elif LOGIN["step"] == "password":
            await client.sign_in(password=text)
            await finish_login(ctx, chat)
    except Exception as e:
        log.exception("tglogin")
        LOGIN.clear()
        await ctx.bot.send_message(chat, f"⚠️ Вход не удался: {e}\nПопробуйте снова: /tglogin")
    return True


async def finish_login(ctx, chat):
    global _tg_client
    client = LOGIN["client"]
    set_setting("tg_session", client.session.save())
    me = await client.get_me()
    _tg_client = client
    LOGIN.clear()
    await ctx.bot.send_message(chat,
        f"✅ Ваш Telegram подключён ({me.first_name}). Теперь можно: «Завтра в 10 напиши Шерзоду: пришли акт сверки». "
        "Перед каждой отправкой я покажу текст и попрошу подтвердить.")


async def cmd_tglogout(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    global _tg_client
    if not is_owner(update):
        return
    try:
        c = await get_tg_client()
        if c:
            await c.log_out()
    except Exception:
        pass
    _tg_client = None
    set_setting("tg_session", "")
    await update.message.reply_text("Личный Telegram отключён, доступ бота к нему удалён.")


async def cmd_privacy(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    arg = (ctx.args[0].lower() if ctx.args else "")
    if arg in ("on", "off"):
        set_setting("chat_read", arg)
    if arg == "wipe":
        with db() as c:
            c.execute("DELETE FROM history")
        await update.message.reply_text("🧹 История диалога с ботом стёрта с сервера.")
        return
    st = get_setting("chat_read", "on")
    await update.message.reply_text(
        f"🔒 Приватность\n\nЧтение Вашей переписки ботом: {'ВКЛЮЧЕНО' if st == 'on' else 'ВЫКЛЮЧЕНО'}\n\n"
        "/privacy off — запретить боту читать переписку (отправка сообщений останется)\n"
        "/privacy on — разрешить снова\n"
        "/privacy wipe — стереть историю диалога с ботом на сервере\n"
        "/tglogout — полностью отключить бота от Вашего Telegram\n"
        "/nochat — контакты, чью переписку бот не читает никогда\n\n"
        f"Бот отвечает только одному Telegram ID: {get_owner()} (это Вы){' — закреплён в настройках сервера' if OWNER_ID else ''}")


async def cmd_nochat(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Список контактов, чью переписку бот не читает. Добавлять может только владелец; удалять — только через код."""
    if not is_owner(update):
        return
    args = ctx.args or []
    if len(args) >= 2 and args[0].lower() == "add":
        try:
            extra = json.loads(get_setting("noread_rules", "[]") or "[]")
        except Exception:
            extra = []
        val = args[1].strip().lstrip("@")
        if val and val not in extra:
            extra.append(val)
            set_setting("noread_rules", json.dumps(extra, ensure_ascii=False))
        await update.message.reply_text(f"🔒 Добавлено в запрет на чтение: {val}")
        return
    ids, unames, _ = _noread_rules()
    lines = []
    client = await get_tg_client()
    if client:
        try:
            from telethon.tl.functions.contacts import GetContactsRequest
            res = await client(GetContactsRequest(hash=0))
            users = list(getattr(res, "users", []))
            async for d in client.iter_dialogs(limit=300):
                users.append(d.entity)
            seen = set()
            for u in users:
                if getattr(u, "id", None) in seen or not hasattr(u, "first_name"):
                    continue
                seen.add(u.id)
                if is_read_blocked(u.id, u.username or "", u.first_name or "", u.last_name or ""):
                    remember_blocked_id(u.id)
                    nm = " ".join(filter(None, [u.first_name, u.last_name])) or "—"
                    lines.append(f"• {nm} (@{u.username or 'нет username'}, ID {u.id})")
        except Exception as e:
            log.exception("nochat")
            lines.append(f"(не удалось проверить контакты: {e})")
    await update.message.reply_text(
        "🔒 Запрет на чтение переписки (действует в коде бота)\n\n"
        "Правила: " + ", ".join(sorted(unames | {str(i) for i in ids})) + "\n\n"
        "Под запрет сейчас попадают:\n" + ("\n".join(lines) or "• (никто не найден среди контактов и чатов)") +
        "\n\nДобавить: /nochat add username_или_ID\nУбрать из списка через бота нельзя — только изменением кода.")


async def cmd_devices(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    client = await get_tg_client()
    if not client:
        await update.message.reply_text("Ваш Telegram не подключён к боту.")
        return
    from telethon.tl.functions.account import GetAuthorizationsRequest
    res = await client(GetAuthorizationsRequest())
    lines = []
    for a in res.authorizations:
        mark = "🤖 бот (этот помощник)" if a.current else ""
        when = a.date_active.astimezone(TZ).strftime("%d.%m.%Y %H:%M") if a.date_active else "?"
        lines.append(f"• {a.device_model or ''} {a.platform or ''} — {a.app_name or ''}\n"
                     f"   {a.country or ''} {a.ip or ''}, активность: {when} {mark}")
    await update.message.reply_text(
        "📱 Устройства, где открыт Ваш Telegram:\n\n" + "\n".join(lines) +
        "\n\nЕсли видите незнакомое: Telegram → Настройки → Устройства → завершите его.")


async def cmd_outbox(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    with db() as c:
        rows = c.execute("SELECT * FROM outbox WHERE status IN ('pending','confirmed') ORDER BY send_at").fetchall()
    if not rows:
        await update.message.reply_text("Запланированных сообщений нет.")
        return
    for r in rows:
        st = "ждёт подтверждения" if r["status"] == "pending" else "запланировано"
        await update.message.reply_text(f"#{r['id']} → {r['peer_name']}, {r['send_at']} ({st})\n{r['text']}",
                                        reply_markup=outbox_keyboard(r["id"]) if r["status"] == "pending" else
                                        InlineKeyboardMarkup([[InlineKeyboardButton("✖️ Отменить", callback_data=f"obno:{r['id']}")]]))


# ---------- Telegram ----------
def is_owner(update: Update) -> bool:
    owner = get_owner()
    if not owner and update.effective_user is not None:
        set_owner(update.effective_user.id)
        log.info("Владелец назначен: %s", update.effective_user.id)
        owner = update.effective_user.id
    return bool(owner) and update.effective_user is not None and update.effective_user.id == owner


async def send_long(update: Update, text: str):
    for i in range(0, len(text), 4000):
        await update.effective_message.reply_text(text[i:i + 4000])


async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not get_owner():
        set_owner(update.effective_user.id)
        log.info("Владелец назначен: %s", update.effective_user.id)
    if not is_owner(update):
        return
    await update.message.reply_text(
        "Я ваш ассистент 👋\n\n"
        "Пишите или говорите голосом что угодно:\n"
        "• «Завтра в 10 позвонить клиенту»\n"
        "• «Каждый понедельник в 9 планёрка»\n"
        "• «Запомни: мой партнёр отвечает за продажи»\n"
        "• «Что у меня на сегодня?»\n\n"
        "Команды: /tasks — задачи, /memory — что я о вас знаю, /clear — очистить историю диалога, /voice — выбрать голос, /claude — задачи у Claude, /library — библиотека книг, /outbox — сообщения людям, /tglogin — подключить свой Telegram")


async def cmd_tasks(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    with db() as c:
        rows = c.execute("SELECT * FROM tasks WHERE status='open' "
                         "ORDER BY remind_at IS NULL, remind_at LIMIT 50").fetchall()
    if not rows:
        await update.message.reply_text("Открытых задач нет ✨")
        return
    lines = [f"#{r['id']} {r['text']}" + (f"\n    ⏰ {r['remind_at']}" if r['remind_at'] else "")
             + (" 🔁" if r['repeat'] else "") for r in rows]
    await send_long(update, "📋 Задачи:\n\n" + "\n".join(lines))


async def cmd_memory(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    with db() as c:
        rows = c.execute("SELECT * FROM memory ORDER BY category, id").fetchall()
    if not rows:
        await update.message.reply_text("Память пока пустая. Расскажите мне о себе и своих делах.")
        return
    out, cat = [], None
    for r in rows:
        if r["category"] != cat:
            cat = r["category"]
            out.append(f"\n📂 {cat}")
        out.append(f"[{r['id']}] {r['fact']}")
    await send_long(update, "🧠 Что я знаю:" + "\n".join(out))


VOICE_STYLE = ("Читай текст на его языке: русский — с русским произношением, узбекский — с узбекским. Голос юной девушки: высокий, лёгкий, "
               "звонкий и нежный, светлый, с улыбкой; без хрипотцы, без низких и грубых нот; живой, но неторопливый темп, "
               "вежливая и тёплая интонация.")

VOICES = [("nova", "Нова"), ("shimmer", "Шиммер"), ("sage", "Сейдж"),
          ("marin", "Марин"), ("alloy", "Аллой"), ("coral", "Корал")]


async def cmd_voice(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    if not tts_client:
        await update.message.reply_text("Озвучка не подключена (нужен OPENAI_API_KEY).")
        return
    current = get_setting("voice", TTS_VOICE)
    rows = [[InlineKeyboardButton(("✅ " if v == current else "▶️ ") + n, callback_data=f"voice:{v}")]
            for v, n in VOICES]
    await update.message.reply_text(
        "Выберите голос: нажмите — я пришлю образец и сразу его включу.",
        reply_markup=InlineKeyboardMarkup(rows))


async def cmd_clear(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    with db() as c:
        c.execute("DELETE FROM history")
    await update.message.reply_text("🧹 История переписки очищена. Задачи и память на месте.")


async def handle_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    if await login_step(update, ctx):
        return
    await ctx.bot.send_chat_action(update.effective_chat.id, "typing")
    try:
        reply = await ask_claude(update.message.text)
    except Exception as e:
        log.exception("claude error")
        await send_long(update, f"⚠️ Ошибка: {e}")
        return
    await send_long(update, reply)
    await notify_pending_outbox(ctx.bot, update.effective_chat.id)
    import re
    if re.search(r"голос|ovozli|ovoz bilan", update.message.text, re.I):
        await send_voice_reply(update, ctx, reply)


async def handle_voice(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    if not openai_client:
        await update.message.reply_text("Голосовые не настроены (нужен GROQ_API_KEY). Пока пишите текстом.")
        return
    await ctx.bot.send_chat_action(update.effective_chat.id, "typing")
    try:
        media = update.message.voice or update.message.audio
        f = await media.get_file()
        data = bytes(await f.download_as_bytearray())
        try:
            os.makedirs(VOICE_DIR, exist_ok=True)
            with open(os.path.join(VOICE_DIR, "last.ogg"), "wb") as vf:
                vf.write(data)
        except Exception:
            log.exception("save voice")
        tr = await openai_client.audio.transcriptions.create(
            model=STT_MODEL, file=("voice.ogg", data),
            prompt="Голосовое сообщение ассистенту: задачи, напоминания, планы. Русский или узбекский язык.")
        text = tr.text.strip()
        await update.message.reply_text(f"🎙 {text}")
        reply = await ask_claude(text)
    except Exception as e:
        log.exception("voice error")
        await send_long(update, f"⚠️ Ошибка: {e}")
        return
    await send_long(update, reply)
    await notify_pending_outbox(ctx.bot, update.effective_chat.id)
    await send_voice_reply(update, ctx, reply)


def clean_for_speech(text: str) -> str:
    import re
    t = re.sub(r"[*_`#>]+", "", text)
    t = re.sub(r"https?://\S+", "", t)
    return t.strip()[:1500]


async def send_voice_reply(update: Update, ctx: ContextTypes.DEFAULT_TYPE, text: str):
    """Озвучить ответ и отправить голосовым. Если не вышло — текст уже отправлен."""
    if not tts_client:
        return
    speech = clean_for_speech(text)
    if not speech:
        return
    try:
        await ctx.bot.send_chat_action(update.effective_chat.id, "record_voice")
        resp = await tts_client.audio.speech.create(
            model=TTS_MODEL, voice=get_setting("voice", TTS_VOICE), input=speech, response_format="opus",
            instructions=VOICE_STYLE)
        await update.effective_message.reply_voice(voice=resp.content)
    except Exception:
        log.exception("tts error")


async def handle_document(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    doc = update.message.document
    name = doc.file_name or "файл"
    if not name.lower().endswith((".pdf", ".epub", ".docx", ".txt", ".md", ".html", ".htm")):
        await update.message.reply_text("Я умею читать PDF, EPUB, DOCX и TXT. Пришлите книгу в одном из этих форматов.")
        return
    if doc.file_size and doc.file_size > 20 * 1024 * 1024:
        await update.message.reply_text("Файл больше 20 МБ — Telegram не даёт ботам скачивать такие. Пришлите сжатую версию или по частям.")
        return
    await update.message.reply_text(f"📖 Читаю «{name}»…")
    try:
        f = await doc.get_file()
        data = bytes(await f.download_as_bytearray())
        text = await asyncio.to_thread(extract_text, data, name)
    except Exception as e:
        log.exception("document")
        await update.message.reply_text(f"⚠️ Не удалось прочитать файл: {e}")
        return
    if len(text.strip()) < 200:
        await update.message.reply_text("В файле почти нет текста (возможно, это скан без распознавания). Пришлите текстовую версию.")
        return
    title = (update.message.caption or name.rsplit(".", 1)[0]).strip()
    res = await asyncio.to_thread(library_add, title, text, f"файл {name}", "file")
    pages = res.get("chars", 0) // 1800
    await update.message.reply_text(
        f"✅ Изучила «{title}»: около {pages} страниц, сохранила в библиотеку (№{res.get('doc_id')}).\n"
        "Задавайте любые вопросы по книге, попросите пересказ главы или конспект. Список книг: /library")


async def cmd_library(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    docs = library_list()
    if not docs:
        await update.message.reply_text("Библиотека пока пустая. Пришлите книгу файлом (PDF/EPUB/DOCX/TXT) или попросите: «Найди и изучи книгу …»")
        return
    kinds = {"file": "📘", "url": "🌐", "notes": "📝"}
    lines = [f"{kinds.get(d['kind'], '📄')} {d['id']}. {d['title']} (~{d['chars'] // 1800} стр.)" for d in docs]
    await update.message.reply_text("📚 Библиотека:\n\n" + "\n".join(lines))


def reminder_keyboard(task_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("✅ Сделано", callback_data=f"done:{task_id}"),
        InlineKeyboardButton("⏰ +1 час", callback_data=f"snooze:{task_id}"),
        InlineKeyboardButton("🌅 Завтра", callback_data=f"tomorrow:{task_id}"),
    ]])


async def on_button(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not is_owner(update):
        await q.answer()
        return
    action, tid = q.data.split(":")
    if action in ("obok", "obno"):
        oid = int(tid)
        with db() as c:
            r = c.execute("SELECT * FROM outbox WHERE id=?", (oid,)).fetchone()
            if not r or r["status"] not in ("pending", "confirmed"):
                await q.answer("Уже обработано"); return
            c.execute("UPDATE outbox SET status=? WHERE id=?", ("confirmed" if action == "obok" else "cancelled", oid))
        await q.answer()
        if action == "obno":
            await q.edit_message_text(q.message.text + "\n\n✖️ Отменено")
            save_history("assistant", f"[Служебно — Мухаммад отменил сообщение #{oid} для {r['peer_name']}]")
            return
        if r["send_at"] <= now_str():
            err = await tg_send_outbox_row(r)
            with db() as c:
                c.execute("UPDATE outbox SET status=?, error=? WHERE id=?", ("failed" if err else "sent", err or None, oid))
            await q.edit_message_text(q.message.text + (f"\n\n⚠️ Не отправилось: {err}" if err else "\n\n📨 Отправлено"))
        else:
            await q.edit_message_text(q.message.text + f"\n\n✅ Подтверждено, отправлю {r['send_at']}")
        return
    if action == "voice":
        set_setting("voice", tid)
        name = dict(VOICES).get(tid, tid)
        await q.answer(f"Голос: {name}")
        try:
            resp = await tts_client.audio.speech.create(
                model=TTS_MODEL, voice=tid, response_format="opus",
                input=f"Здравствуйте! Это голос {name}. Я Ваша личная помощница и с радостью напомню Вам о делах.",
                instructions=VOICE_STYLE)
            await q.message.reply_voice(voice=resp.content, caption=f"Голос «{name}» включён")
        except Exception as e:
            log.exception("voice sample")
            await q.message.reply_text(f"⚠️ Не получилось озвучить: {e}")
        return
    tid = int(tid)
    with db() as c:
        r = c.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
        if not r:
            await q.answer("Задача не найдена")
            return
        if action == "done":
            if r["repeat"]:
                note = "✅ Отмечено. Повторю в следующий раз."
            else:
                c.execute("UPDATE tasks SET status='done' WHERE id=?", (tid,))
                note = "✅ Выполнено"
        else:
            if action == "snooze":
                t = now_local() + dt.timedelta(hours=1)
            else:
                t = (now_local() + dt.timedelta(days=1)).replace(hour=9, minute=0)
            if r["repeat"]:
                # для повторяющейся — создаём разовую копию, чтобы не сбить расписание
                c.execute("INSERT INTO tasks(text, remind_at, created) VALUES (?,?,?)",
                          (r["text"], t.strftime(TIME_FMT), now_str()))
            else:
                c.execute("UPDATE tasks SET remind_at=?, reminded=0 WHERE id=?", (t.strftime(TIME_FMT), tid))
            note = f"⏰ Напомню {t.strftime('%d.%m в %H:%M')}"
    await q.answer()
    await q.edit_message_text(f"{q.message.text}\n\n{note}")


async def check_reminders(ctx: ContextTypes.DEFAULT_TYPE):
    owner = get_owner()
    if not owner:
        return
    current = now_str()
    with db() as c:
        due = c.execute("SELECT * FROM tasks WHERE status='open' AND reminded=0 "
                        "AND remind_at IS NOT NULL AND remind_at<=?", (current,)).fetchall()
        for r in due:
            try:
                await ctx.bot.send_message(owner, f"⏰ Напоминание:\n{r['text']}",
                                           reply_markup=reminder_keyboard(r["id"]))
            except Exception:
                log.exception("send reminder failed")
                continue
            if r["repeat"]:
                nxt = parse_time(r["remind_at"])
                while nxt.strftime(TIME_FMT) <= current:
                    nxt = next_occurrence(nxt, r["repeat"])
                c.execute("UPDATE tasks SET remind_at=? WHERE id=?", (nxt.strftime(TIME_FMT), r["id"]))
            else:
                c.execute("UPDATE tasks SET reminded=1 WHERE id=?", (r["id"],))


async def check_claude_results(ctx: ContextTypes.DEFAULT_TYPE):
    owner = get_owner()
    if not owner or not gh_token():
        return
    import httpx
    try:
        async with httpx.AsyncClient(timeout=20, headers=gh_headers()) as h:
            r = await h.get(f"https://api.github.com/repos/{TASKS_REPO}/issues",
                            params={"labels": "done", "state": "all", "per_page": 20})
            r.raise_for_status()
            for issue in r.json():
                labels = {l["name"] for l in issue.get("labels", [])}
                if "reported" in labels or "pull_request" in issue:
                    continue
                cr = await h.get(issue["comments_url"], params={"per_page": 100})
                comments = cr.json() if cr.status_code < 300 else []
                result = comments[-1]["body"] if comments else "(Claude не оставил комментария)"
                text = f"✅ Claude выполнил задачу #{issue['number']}: {issue['title']}\n\n{result}"
                for i in range(0, len(text), 4000):
                    await ctx.bot.send_message(owner, text[i:i + 4000])
                await h.post(f"{issue['url']}/labels", json={"labels": ["reported"]})
                save_history("assistant", f"[Служебно — Claude выполнил задачу #{issue['number']} «{issue['title']}», результат отправлен владельцу]")
    except Exception:
        log.exception("check_claude_results")


async def cmd_github(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    token = " ".join(ctx.args).strip() if ctx.args else ""
    try:
        await update.message.delete()   # не держать ключ в переписке
    except Exception:
        pass
    if not token.startswith(("github_pat_", "ghp_")):
        await ctx.bot.send_message(update.effective_chat.id,
            "Отправьте так: /github github_pat_… (ключ GitHub целиком, через пробел после команды)")
        return
    import httpx
    async with httpx.AsyncClient(timeout=20) as h:
        r = await h.get(f"https://api.github.com/repos/{TASKS_REPO}",
                        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                 "User-Agent": "assistant-bot"})
    if r.status_code != 200:
        await ctx.bot.send_message(update.effective_chat.id, f"⚠️ GitHub не принял ключ ({r.status_code}). Проверьте, что скопировали его целиком.")
        return
    set_setting("github_token", token)
    await ctx.bot.send_message(update.effective_chat.id,
        "✅ Связь с Claude настроена. Сообщение с ключом я удалила.\n"
        "Теперь пишите: «Claude, сделай …» — задача уйдёт Claude, результат придёт сюда.")


async def cmd_claude(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    if not gh_token():
        await update.message.reply_text("Передача задач Claude пока не настроена. Отправьте: /github <ключ>")
        return
    import httpx
    async with httpx.AsyncClient(timeout=20, headers=gh_headers()) as h:
        r = await h.get(f"https://api.github.com/repos/{TASKS_REPO}/issues",
                        params={"labels": "claude", "state": "open", "per_page": 30})
    items = [i for i in r.json() if "pull_request" not in i] if r.status_code < 300 else []
    if not items:
        await update.message.reply_text("У Claude сейчас нет задач в очереди. Напишите: «Claude, сделай …»")
        return
    lines = []
    for i in items:
        st = "⏳ в работе" if any(l["name"] == "in-progress" for l in i["labels"]) else "🕐 в очереди"
        lines.append(f"#{i['number']} {i['title']} — {st}")
    await update.message.reply_text("🤖 Задачи у Claude:\n\n" + "\n".join(lines))


async def morning_brief(ctx: ContextTypes.DEFAULT_TYPE):
    owner = get_owner()
    if not owner:
        return
    today = now_local().strftime("%Y-%m-%d")
    with db() as c:
        todays = c.execute("SELECT * FROM tasks WHERE status='open' AND remind_at LIKE ? "
                           "ORDER BY remind_at", (today + "%",)).fetchall()
        overdue = c.execute("SELECT * FROM tasks WHERE status='open' AND reminded=1 "
                            "AND remind_at < ?", (today,)).fetchall()
        undated = c.execute("SELECT COUNT(*) FROM tasks WHERE status='open' AND remind_at IS NULL").fetchone()[0]
    parts = ["☀️ Доброе утро! План на сегодня:"]
    parts += [f"• {r['remind_at'][11:]} — {r['text']}" for r in todays] or ["• встреч и напоминаний нет"]
    if overdue:
        parts.append("\n⚠️ Не закрыто с прошлых дней:")
        parts += [f"• #{r['id']} {r['text']}" for r in overdue]
    if undated:
        parts.append(f"\n📋 Ещё задач без срока: {undated} (/tasks)")
    await ctx.bot.send_message(owner, "\n".join(parts))


def main():
    init_db()
    migrate_db()
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_start))
    app.add_handler(CommandHandler("tasks", cmd_tasks))
    app.add_handler(CommandHandler("memory", cmd_memory))
    app.add_handler(CommandHandler("clear", cmd_clear))
    app.add_handler(CommandHandler("voice", cmd_voice))
    app.add_handler(CommandHandler("claude", cmd_claude))
    app.add_handler(CommandHandler("github", cmd_github))
    app.add_handler(CommandHandler("library", cmd_library))
    app.add_handler(CommandHandler("tglogin", cmd_tglogin))
    app.add_handler(CommandHandler("tglogout", cmd_tglogout))
    app.add_handler(CommandHandler("outbox", cmd_outbox))
    app.add_handler(CommandHandler("privacy", cmd_privacy))
    app.add_handler(CommandHandler("devices", cmd_devices))
    app.add_handler(CommandHandler("nochat", cmd_nochat))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.job_queue.run_repeating(check_reminders, interval=30, first=5)
    app.job_queue.run_repeating(check_claude_results, interval=120, first=20)
    app.job_queue.run_repeating(check_outbox, interval=30, first=15)
    if BRIEF_HOUR:
        app.job_queue.run_daily(morning_brief, time=dt.time(BRIEF_HOUR, 0, tzinfo=TZ))
    log.info("Бот запущен. Модель: %s, база: %s, владелец: %s, голос: %s", MODEL, DB_PATH,
             get_owner() or "ещё не назначен", STT_MODEL if openai_client else "выключен")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
