"""Telegram-бот с подтверждением плана и отправкой учебного PDF."""

import asyncio
import logging
import os
import secrets
import tempfile
from contextlib import closing
from pathlib import Path

import httpx
from aiogram import Bot, Dispatcher, F, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import SimpleEventIsolation
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message
from aiogram.utils.token import TokenValidationError
from dotenv import load_dotenv
from qdrant_client.http.exceptions import ApiException

from config import PROJECT_ROOT, ConfigError, GenerationSettings, SearchSettings, required
from etl_airtable import ETLError, load_dataset, normalize_difficulty
from generator import GenerationError, GenerationPlan, TextModel, WorksheetGenerator
from pdf_builder import PDFError, build_pdf
from rag_engine import APIEmbedder, RagEngine, SearchError, label_key, open_qdrant

LOG = logging.getLogger("telegram_bot")
HELP = (
    "👋 Привет! Я помогу собрать тренировочный вариант по математике.\n"
    "📝 Напиши тему, уровень и количество заданий. Например:\n"
    "«Сделай 3 задания на логарифмические уравнения 1 уровня».\n\n"
    "📄 Я покажу план. После подтверждения пришлю PDF с заданиями и ответами.\n"
    "/status — состояние базы и индекса\n"
    "/cancel — сбросить текущий план"
)


class PlanState(StatesGroup):
    confirm = State()
    revise = State()


class Application:
    def __init__(self, search: SearchSettings, generation: GenerationSettings, compiler: str):
        self.search = search
        self.generation = generation
        self.compiler = compiler
        # Один вызов за раз к локальному Qdrant. Сеть и компиляция выполняются отдельно.
        self.qdrant_lock = asyncio.Lock()

    def parse(self, text: str, previous: GenerationPlan | None) -> GenerationPlan:
        with httpx.Client(timeout=self.generation.timeout) as http:
            generator = WorksheetGenerator(TextModel(self.generation, http))
            plan = generator.plan(text, previous)
        names = [name for name in (plan.topic, plan.subtopic) if name]
        if not names:
            raise GenerationError("Укажи тему или подтему заданий.")
        tasks = load_dataset(self.search.data_dir / "dataset.json").values()
        requested = {label_key(name) for name in names}
        matching = [task for task in tasks
                    if requested <= {label_key(v) for v in task.topic_values + task.subtopic_values}]
        scope = " / ".join(names)
        if not matching:
            raise GenerationError(f"В базе пока нет заданий по теме «{scope}». Попробуй другую тему.")
        available = {normalize_difficulty(v) for task in matching for v in task.difficulty_values if v.strip()}
        available_keys = {label_key(value) for value in available}
        missing = [group.difficulty for group in plan.groups if label_key(group.difficulty) not in available_keys]
        if missing:
            levels = ", ".join(sorted(available)) or "уровни не указаны"
            raise GenerationError(
                f"По теме «{scope}» нет образцов для запрошенных уровней ({', '.join(missing)}). "
                f"Доступные уровни: {levels}."
            )
        return plan

    def examples(self, plan: GenerationPlan):
        with (
            httpx.Client(timeout=self.search.timeout) as http,
            closing(open_qdrant(self.search)) as qdrant,
        ):
            engine = RagEngine(qdrant, self.search.collection, APIEmbedder(self.search, http))
            return WorksheetGenerator.retrieve(plan, engine)

    def generate(self, plan: GenerationPlan, examples):
        with httpx.Client(timeout=self.generation.timeout) as http:
            return WorksheetGenerator(TextModel(self.generation, http)).generate(plan, examples)

    def render(self, worksheet, path: Path) -> Path:
        with httpx.Client(timeout=self.generation.timeout) as http:
            return build_pdf(
                worksheet, path, model=TextModel(self.generation, http), compiler=self.compiler
            )

    def status(self) -> str:
        dataset = self.search.data_dir / "dataset.json"
        records = len(load_dataset(dataset)) if dataset.is_file() else None
        with closing(open_qdrant(self.search)) as qdrant:
            collection = self.search.collection
            indexed = qdrant.count(collection, exact=True).count if qdrant.collection_exists(collection) else 0
        dataset_status = "файл ещё не создан" if records is None else f"{records} заданий"
        return f"📊 Датасет — {dataset_status}.\nЭталонов в поисковом индексе — {indexed}."


def buttons(nonce: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="✅ Подтвердить", callback_data=f"run:{nonce}"),
        InlineKeyboardButton(text="✏️ Редактировать", callback_data=f"revise:{nonce}"),
    ]])


async def update_message(message: Message, text: str) -> None:
    try:
        await message.edit_text(text)
    except TelegramBadRequest:
        LOG.info("Статусное сообщение больше нельзя изменить.")


def error_text(exc: Exception) -> str:
    if isinstance(exc, ApiException):
        return "⚠️ Не удалось подключиться к индексу Qdrant. Проверь его настройки."
    if isinstance(exc, (GenerationError, SearchError, PDFError, ETLError)):
        return f"⚠️ {str(exc)[:500]}"
    if isinstance(exc, TelegramAPIError):
        return "⚠️ Telegram не принял файл. Попробуй повторить отправку."
    LOG.error("Ошибка обработки запроса: %s", type(exc).__name__)
    return "⚠️ Не удалось закончить запрос. Попробуй ещё раз."


def make_router(app: Application) -> Router:
    router = Router()

    @router.message(CommandStart())
    @router.message(Command("help"))
    async def help_command(message: Message) -> None:
        await message.answer(HELP)

    @router.message(Command("status"))
    async def status_command(message: Message) -> None:
        try:
            async with app.qdrant_lock:
                description = await asyncio.to_thread(app.status)
            await message.answer(description)
        except (ApiException, ETLError, OSError, RuntimeError, ValueError) as exc:
            await message.answer(error_text(exc))

    @router.message(Command("cancel"))
    async def cancel_command(message: Message, state: FSMContext) -> None:
        await state.clear()
        await message.answer("🧹 План сброшен. Можешь прислать новый запрос.")

    @router.callback_query(F.data.startswith("revise:"))
    async def revise_callback(query: CallbackQuery, state: FSMContext) -> None:
        data = await state.get_data()
        if (
            await state.get_state() != PlanState.confirm.state
            or query.data != f"revise:{data.get('nonce')}"
            or not isinstance(query.message, Message)
        ):
            await query.answer("⌛ Этот план уже устарел.")
            return
        await query.answer()
        await state.set_state(PlanState.revise)
        await update_message(query.message, "✏️ Напиши, что изменить. Например: «Сделай всего три задачи 2 уровня».")

    @router.callback_query(F.data.startswith("run:"))
    async def generate_callback(query: CallbackQuery, state: FSMContext) -> None:
        data = await state.get_data()
        if (
            await state.get_state() != PlanState.confirm.state
            or query.data != f"run:{data.get('nonce')}"
            or not isinstance(query.message, Message)
        ):
            await query.answer("⌛ Этот план уже устарел.")
            return
        await query.answer()
        plan = GenerationPlan.model_validate(data["plan"])
        await state.clear()
        message = query.message
        await update_message(message, "🔎 Ищу эталоны в базе знаний…")
        try:
            async with app.qdrant_lock:
                examples = await asyncio.to_thread(app.examples, plan)
            await update_message(message, "🧮 Генерирую задания и проверяю ответы…")
            worksheet = await asyncio.to_thread(app.generate, plan, examples)
            await update_message(message, "📄 Собираю PDF-файл…")
            with tempfile.TemporaryDirectory(prefix="ce-ct-") as temp:
                output = await asyncio.to_thread(app.render, worksheet, Path(temp) / "variant.pdf")
                await message.answer_document(
                    FSInputFile(output, filename="Тренировочный вариант.pdf"),
                    caption=f"📎 Готово. В варианте {plan.total} заданий с ответами.",
                )
            await update_message(message, "✅ Вариант отправлен.")
        except (ApiException, ETLError, OSError, RuntimeError, ValueError, TelegramAPIError) as exc:
            await update_message(message, error_text(exc))

    @router.message(F.text)
    async def read_request(message: Message, state: FSMContext) -> None:
        if not message.text or message.text.startswith("/"):
            await message.answer("💬 Напиши запрос текстом или введи /help.")
            return
        progress = await message.answer("📝 Разбираю запрос…")
        try:
            data = await state.get_data()
            previous = (
                GenerationPlan.model_validate(data["plan"])
                if await state.get_state() == PlanState.revise.state else None
            )
            plan = await asyncio.to_thread(app.parse, message.text, previous)
        except (ETLError, RuntimeError, ValueError) as exc:
            await update_message(progress, error_text(exc))
            return
        nonce = secrets.token_hex(6)
        await state.set_state(PlanState.confirm)
        await state.set_data({"plan": plan.model_dump(mode="json"), "nonce": nonce})
        await progress.edit_text(f"📋 {plan.describe()}", reply_markup=buttons(nonce))

    return router


def make_dispatcher(app: Application) -> Dispatcher:
    dispatcher = Dispatcher(events_isolation=SimpleEventIsolation())
    dispatcher.include_router(make_router(app))
    return dispatcher


async def run() -> None:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    token = required("TELEGRAM_BOT_TOKEN")
    app = Application(
        SearchSettings.from_env(), GenerationSettings.from_env(),
        os.getenv("XELATEX_BIN", "").strip() or "xelatex",
    )
    try:
        bot = Bot(token)
    except TokenValidationError:
        raise ConfigError("Проверь формат TELEGRAM_BOT_TOKEN в .env.") from None
    async with bot:
        await make_dispatcher(app).start_polling(bot, close_bot_session=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        asyncio.run(run())
    except ConfigError as error:
        raise SystemExit(str(error)) from None
