import asyncio
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from aiogram import Bot
from aiogram.methods import EditMessageText, SendDocument, SendMessage
from aiogram.types import Message, Update
from pydantic import ValidationError
from qdrant_client import QdrantClient

from bot import make_dispatcher
from etl_airtable import DatasetRecord, load_dataset, save_dataset
from generator import (
    CheckedAnswers,
    DifficultyGroup,
    GeneratedGroup,
    GeneratedTask,
    GenerationError,
    GenerationPlan,
    Worksheet,
    WorksheetGenerator,
    answers_match,
)
from indexer import index_dataset
from pdf_builder import FragmentProblem, render_worksheet
from rag_engine import RagEngine


TOPIC = "Логарифмы"
SUBTOPIC = "Логарифмические уравнения"
LEVEL = "3 уровень"


def plan(count=1, level=LEVEL):
    return GenerationPlan(
        subtopic=SUBTOPIC,
        groups=[DifficultyGroup(difficulty=level, count=count)],
        task_format="numeric",
    )


def task(condition=r"Решите уравнение \(\log_2(x-1)=3\).", answer="9"):
    return GeneratedTask(
        task_format="numeric",
        condition_latex=condition,
        choices_latex=[],
        answer=answer,
        requires_diagram=False,
    )


def record(number, level=LEVEL, subtopic=SUBTOPIC):
    return DatasetRecord(
        id=f"rec{number}",
        topic=TOPIC,
        subtopic=subtopic,
        difficulty=level,
        topic_values=[TOPIC],
        subtopic_values=[subtopic],
        difficulty_values=[level],
        condition_latex=f"Условие источника {number}",
        choices_latex=[],
        has_diagram=False,
        diagram_description="",
        answer="9",
        image_path=f"images/{number}.png",
        image_sha256="a" * 64,
        ocr_key="b" * 64,
    )


class FixedEmbedder:
    identity = "test-embeddings"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FixedModel:
    def __init__(self):
        self.batches = []
        self.checked_tasks = []

    def ask(self, instruction, payload, schema, check=None):
        if schema is CheckedAnswers:
            self.checked_tasks.extend(payload["tasks"])
            return CheckedAnswers(answers=["9"] * len(payload["tasks"]))
        if schema is not GeneratedGroup:
            raise AssertionError(f"Unexpected response schema: {schema}")
        self.batches.append(payload)
        batch = len(self.batches)
        result = GeneratedGroup(tasks=[
            task(f"Контрольное задание {batch}.{number}")
            for number in range(payload["count"])
        ])
        check(result)
        return result


class DatasetTests(unittest.TestCase):
    def test_round_trip_preserves_condition_answer_and_labels(self):
        from tempfile import TemporaryDirectory

        source = record(1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.json"
            save_dataset(path, {source.id: source})
            self.assertEqual(load_dataset(path), {source.id: source})


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(closing(QdrantClient(":memory:")))
        self.embedder = FixedEmbedder()
        self.records = [record(i) for i in range(11)] + [
            record(11, level="2 уровень"),
            record(12, subtopic="Свойства логарифмов"),
        ]
        self.dataset = {item.id: item for item in self.records}
        index_dataset(self.client, "test_tasks", self.embedder, self.dataset)
        self.engine = RagEngine(self.client, "test_tasks", self.embedder)

    def test_filters_topic_and_level_and_keeps_all_eleven_examples(self):
        groups = WorksheetGenerator.retrieve(plan(), self.engine)
        self.assertEqual({hit.task.id for hit in groups[0]}, {f"rec{i}" for i in range(11)})
        self.assertEqual(len(groups[0]), 11)

    def test_unavailable_level_stops_retrieval(self):
        with self.assertRaisesRegex(GenerationError, "В индексе нет образцов"):
            WorksheetGenerator.retrieve(plan(level="5 уровень"), self.engine)

    def test_unchanged_dataset_is_not_reindexed(self):
        self.assertEqual(index_dataset(
            self.client, "test_tasks", self.embedder, self.dataset,
        ), (0, 0, len(self.dataset)))

    def test_ten_tasks_use_all_examples_in_each_batch(self):
        request = plan(count=10)
        source = WorksheetGenerator.retrieve(request, self.engine)
        model = FixedModel()
        result = WorksheetGenerator(model).generate(request, source)
        self.assertEqual(len(result.tasks), 10)
        self.assertEqual([batch["count"] for batch in model.batches], [5, 5])
        self.assertEqual([len(batch["examples"]) for batch in model.batches], [11, 11])
        self.assertEqual([len(batch["previous_conditions"]) for batch in model.batches], [0, 5])
        self.assertEqual(len(model.checked_tasks), 10)
        self.assertTrue(all(set(item) == {"condition_latex", "choices_latex"}
                            for item in model.checked_tasks))


class OutputTests(unittest.TestCase):
    def test_open_answer_must_be_an_integer(self):
        self.assertTrue(answers_match(task(answer="−7"), "-7"))
        self.assertFalse(answers_match(task(answer="9"), "8"))
        for invalid in ("2.0", "2,5", "1/2"):
            with self.subTest(answer=invalid), self.assertRaises(ValidationError):
                task(answer=invalid)

    def test_template_places_answer_after_page_break(self):
        tex = render_worksheet(Worksheet(SUBTOPIC, plan(), [task()]))
        self.assertLess(tex.index(r"\log_2"), tex.index(r"\clearpage"))
        self.assertIn("Ответы", tex.split(r"\clearpage", 1)[1])
        self.assertIn(r"\item 9", tex.split(r"\clearpage", 1)[1])

    def test_invalid_formula_is_reported_as_condition_error(self):
        worksheet = Worksheet(SUBTOPIC, plan(), [task("Решите уравнение $x=9$.")])
        with self.assertRaises(FragmentProblem) as failure:
            render_worksheet(worksheet)
        self.assertEqual(failure.exception.field.name, "condition_latex")


class BotApplication:
    def __init__(self):
        self.qdrant_lock = asyncio.Lock()
        self.confirmed = []

    def parse(self, text, previous):
        return plan(count=3 if previous is not None else 2)

    def examples(self, request):
        self.confirmed.append(request)
        return []

    def generate(self, request, examples):
        return Worksheet(SUBTOPIC, request, [task()] * request.total)

    def render(self, worksheet, output):
        output.write_bytes(b"test document")
        return output


class BotTests(unittest.IsolatedAsyncioTestCase):
    async def test_revision_invalidates_previous_button_and_sends_document(self):
        app = BotApplication()
        dispatcher = make_dispatcher(app)
        calls = []
        user = {"id": 42, "is_bot": False, "first_name": "Test"}
        message = {
            "message_id": 1,
            "date": 1700000000,
            "chat": {"id": 42, "type": "private"},
            "from": user,
        }

        async def telegram(bot, method, timeout=None):
            calls.append(method)
            if isinstance(method, SendMessage):
                return Message.model_validate({**message, "text": method.text}, context={"bot": bot})
            if isinstance(method, SendDocument):
                self.assertEqual(Path(method.document.path).read_bytes(), b"test document")
            return True

        async with Bot("123456:offline-test") as bot:
            async def submit(update_id, **event):
                await dispatcher.feed_update(bot, Update.model_validate({"update_id": update_id, **event}))

            async def callback(update_id, data):
                await submit(update_id, callback_query={
                    "id": str(update_id), "from": user, "chat_instance": "test",
                    "data": data, "message": {**message, "text": "План"},
                })

            def latest_buttons():
                return next(call.reply_markup.inline_keyboard[0] for call in reversed(calls)
                            if isinstance(call, EditMessageText) and call.reply_markup)

            with patch.object(bot.session, "make_request", side_effect=telegram):
                await submit(1, message={**message, "text": "Дай два задания"})
                old_confirm, revise = latest_buttons()
                await callback(2, revise.callback_data)
                await submit(3, message={**message, "text": "Сделай три"})
                new_confirm, _ = latest_buttons()
                await callback(4, old_confirm.callback_data)
                self.assertEqual(app.confirmed, [])
                await callback(5, new_confirm.callback_data)

        self.assertEqual([request.total for request in app.confirmed], [3])
        self.assertEqual(sum(isinstance(call, SendDocument) for call in calls), 1)
