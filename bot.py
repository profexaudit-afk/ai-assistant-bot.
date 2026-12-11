"""
Личный AI-ассистент в Telegram.
Задачи, напоминания (в т.ч. повторяющиеся), долговременная память, голосовые сообщения.
Мозг — Claude (Anthropic API). Голос — Whisper (OpenAI API, необязательно).
"""
import os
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
        c.execute("DELETE FROM history WHERE id NOT IN (SELECT id FROM history ORDER BY id DESC LIMIT 200)")


async def ask_claude(user_text: str) -> str:
    messages = load_history() + [{"role": "user", "content": user_text}]
    text = ""
    actions = []
    for _ in range(8):
        resp = await claude.messages.create(
            model=MODEL, max_tokens=1500, system=build_system(),
            tools=TOOLS, messages=messages)
        blocks = []
        results = []
        for b in resp.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
                out = run_tool(b.name, b.input)
                log.info("tool %s %s -> %s", b.name, b.input, out)
                actions.append(f"{b.name}({json.dumps(b.input, ensure_ascii=False)}) -> {json.dumps(out, ensure_ascii=False)}")
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out, ensure_ascii=False)})
        if resp.stop_reason == "tool_use" and results:
            messages.append({"role": "assistant", "content": blocks})
            messages.append({"role": "user", "content": results})
            continue
        text = "".join(b["text"] for b in blocks if b["type"] == "text").strip()
        break
    text = text or "Готово."
    save_history("user", user_text)
    note = ("\n\n[Служебно — действия, выполненные в этом ответе: " + "; ".join(actions) + "]") if actions else ""
    save_history("assistant", text + note)
    return text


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
        "Команды: /tasks — задачи, /memory — что я о вас знаю, /clear — очистить историю диалога, /voice — выбрать голос, /claude — задачи у Claude")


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
    await ctx.bot.send_chat_action(update.effective_chat.id, "typing")
    try:
        reply = await ask_claude(update.message.text)
    except Exception as e:
        log.exception("claude error")
        await send_long(update, f"⚠️ Ошибка: {e}")
        return
    await send_long(update, reply)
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
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_start))
    app.add_handler(CommandHandler("tasks", cmd_tasks))
    app.add_handler(CommandHandler("memory", cmd_memory))
    app.add_handler(CommandHandler("clear", cmd_clear))
    app.add_handler(CommandHandler("voice", cmd_voice))
    app.add_handler(CommandHandler("claude", cmd_claude))
    app.add_handler(CommandHandler("github", cmd_github))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.job_queue.run_repeating(check_reminders, interval=30, first=5)
    app.job_queue.run_repeating(check_claude_results, interval=120, first=20)
    if BRIEF_HOUR:
        app.job_queue.run_daily(morning_brief, time=dt.time(BRIEF_HOUR, 0, tzinfo=TZ))
    log.info("Бот запущен. Модель: %s, база: %s, владелец: %s, голос: %s", MODEL, DB_PATH,
             get_owner() or "ещё не назначен", STT_MODEL if openai_client else "выключен")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
