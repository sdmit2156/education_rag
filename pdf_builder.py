"""Рендеринг учебного листа и точечное исправление ошибок LaTeX."""

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import Field

from config import PROJECT_ROOT
from etl_airtable import ETLError
from generator import GeneratedTask, GenerationError, StrictModel, TextModel, Worksheet

# Содержимое от модели ограничено математическими и оформительскими командами.
COMMANDS = set("""
frac dfrac tfrac sqrt log ln lg exp sin cos tan tg cot ctg arcsin arccos arctan
le leq ge geq neq ne approx sim equiv propto lt gt in notin subset subseteq
cup cap emptyset varnothing mathbb mathcal mathrm mathbf mathit text textrm
textbf emph underline overline operatorname left right middle vert Vert lvert rvert
lVert rVert langle rangle lceil rceil lfloor rfloor big Big bigg Bigg
bigl bigr Bigl Bigr cdot times div pm mp ast circ angle triangle perp
parallel nparallel partial infty sum prod int lim limits nolimits binom
tbinom dbinom mod pmod bmod quad qquad dots ldots cdots vdots ddots
to mapsto implies iff Rightarrow Leftarrow Leftrightarrow longrightarrow
Longrightarrow Longleftarrow Longleftrightarrow rightarrow leftarrow leftrightarrow
boxed therefore because neqq geqslant leqslant
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa
lambda mu nu xi pi varpi rho sigma varsigma tau upsilon phi varphi chi psi omega
Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega vec hat bar tilde
widehat widetilde overset underset min max gcd det not setminus neg land lor
displaystyle textstyle scriptstyle substack colon begin end par
""".split())
ENVIRONMENTS = {"aligned", "cases", "matrix", "pmatrix", "bmatrix", "vmatrix", "smallmatrix"}
ESCAPES = set(r"\()[]{}#,;:!% &_|")
TOKEN = re.compile(r"\\([A-Za-z@]+|[^\n])|.", flags=re.DOTALL)
FIELD_MARK = re.compile(r"^CECTFIELD (\d+) (condition_latex|choice\d+)$", re.M)
COMPILE_ERROR = re.compile(r"(?:^|\n)(?:\./)?variant\.tex:\d+:\s*([^\r\n]+)|(?:^|\n)!\s*([^\r\n]+)")
TEX_ESCAPE = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "&": r"\&", "%": r"\%",
    "$": r"\$", "#": r"\#", "_": r"\_", "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
}


class PDFError(RuntimeError):
    """Учебный PDF не удалось собрать."""


@dataclass(frozen=True)
class FieldRef:
    index: int
    name: str


class FragmentProblem(PDFError):
    def __init__(self, error: str, field: FieldRef):
        self.field = field
        super().__init__(error)


class RepairedFragment(StrictModel):
    latex: str = Field(min_length=1, max_length=3200)


def check_fragment(latex: str) -> None:
    """Разрешить только фрагмент текста и математики, пригодный для вставки в шаблон."""
    stack = []
    for token in TOKEN.finditer(latex):
        command = token.group(1)
        if command:
            if command not in COMMANDS and command not in ESCAPES:
                raise PDFError(f"Недопустимая команда LaTeX: {token.group()[:64]}.")
            if command in {"begin", "end"}:
                name = re.match(r"\{([A-Za-z]+)\}", latex[token.end():])
                if not name or name.group(1) not in ENVIRONMENTS:
                    raise PDFError("Фрагмент содержит неподдерживаемое математическое окружение.")
                if command == "begin":
                    stack.append(name.group(1))
                elif not stack or stack.pop() != name.group(1):
                    raise PDFError("Математическое окружение закрыто неправильно.")
        elif token.group() in {"%", "#", "$", "\\"} or (
            ord(token.group()) < 32 and token.group() not in {"\t", "\n", "\r"}
        ):
            raise PDFError("Используй экранирование спецсимволов и \\( ... \\) для формул.")
    if stack or "^^" in latex:
        raise PDFError("Фрагмент содержит незакрытое окружение или недопустимое оформление.")


def plain_latex(value: str) -> str:
    return "".join(TEX_ESCAPE.get(char, char) for char in " ".join(value.split()))


def field_value(task: GeneratedTask, name: str) -> str:
    if name.startswith("choice"):
        return task.choices_latex[int(name.removeprefix("choice"))]
    return getattr(task, name)


def field_refs(index: int, task: GeneratedTask) -> list[FieldRef]:
    return [
        FieldRef(index, "condition_latex"),
        *(FieldRef(index, f"choice{number}") for number in range(len(task.choices_latex))),
    ]


def render_worksheet(worksheet: Worksheet) -> str:
    for index, task in enumerate(worksheet.tasks):
        for field in field_refs(index, task):
            try:
                check_fragment(field_value(task, field.name))
            except PDFError as exc:
                raise FragmentProblem(str(exc), field) from None

    env = Environment(
        loader=FileSystemLoader(PROJECT_ROOT / "templates"),
        undefined=StrictUndefined,
        variable_start_string="<<",
        variable_end_string=">>",
        block_start_string="<%",
        block_end_string="%>",
        comment_start_string="<#",
        comment_end_string="#>",
        trim_blocks=True,
        lstrip_blocks=True,
    )
    levels = [
        group.difficulty for group in worksheet.plan.groups for _ in range(group.count)
    ]
    return env.get_template("variant.tex").render(
        title=plain_latex(worksheet.title),
        total=len(worksheet.tasks),
        entries=list(zip((plain_latex(level) for level in levels), worksheet.tasks, strict=True)),
    )


def compiler_problem(log: str, tasks: list[GeneratedTask]) -> PDFError:
    error = COMPILE_ERROR.search(log)
    if not error:
        return PDFError("XeLaTeX завершился с ошибкой. Проверь установку LaTeX и шрифтов.")
    description = (error.group(1) or error.group(2)).strip()[:280]
    markers = list(FIELD_MARK.finditer(log, 0, error.start()))
    if markers:
        index, name = markers[-1].groups()
        ref = FieldRef(int(index), name)
        if ref.index < len(tasks) and ref in field_refs(ref.index, tasks[ref.index]):
            return FragmentProblem(description, ref)
    return PDFError(f"Ошибка компиляции шаблона: {description}")


def compile_tex(tex: str, tasks: list[GeneratedTask], directory: Path, compiler: str, timeout: int) -> Path:
    source = directory / "variant.tex"
    pdf = directory / "variant.pdf"
    log = directory / "variant.log"
    pdf.unlink(missing_ok=True)
    log.unlink(missing_ok=True)
    source.write_text(tex, encoding="utf-8")
    env = os.environ.copy()
    env.update(openin_any="p", openout_any="p", XDG_CACHE_HOME=str(directory / "cache"))
    # Ключи API компилятору не требуются.
    for name in ("AIRTABLE_TOKEN", "VLM_API_KEY", "EMBEDDING_API_KEY", "LLM_API_KEY",
                 "QDRANT_API_KEY", "TELEGRAM_BOT_TOKEN"):
        env.pop(name, None)
    try:
        result = subprocess.run(
            [compiler, "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
             "-file-line-error", source.name],
            cwd=directory, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        raise PDFError("XeLaTeX не успел собрать PDF за отведённое время.") from None
    except FileNotFoundError:
        raise PDFError("Не найден XeLaTeX. Установи TeX Live или запусти проект через Docker.") from None
    if result.returncode or not pdf.is_file():
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else result.stdout.decode(
            "utf-8", errors="replace"
        )
        raise compiler_problem(text, tasks)
    return pdf


def repair_field(worksheet: Worksheet, problem: FragmentProblem, model: TextModel) -> Worksheet:
    field = problem.field
    task = worksheet.tasks[field.index]

    def check(result: RepairedFragment) -> None:
        try:
            check_fragment(result.latex)
        except PDFError as exc:
            raise GenerationError(str(exc)) from None

    try:
        fixed = model.ask(
            r"Исправь только синтаксис одного фрагмента LaTeX. Сохрани смысл, числа и формулы. "
            r"В формулах используй \( ... \) и \[ ... \]. Не добавляй преамбулу и код документа. "
            r'Верни JSON с единственным полем "latex".',
            {"latex": field_value(task, field.name), "error": str(problem)[:280],
             "allowed_commands": sorted(COMMANDS), "allowed_environments": sorted(ENVIRONMENTS)},
            RepairedFragment,
            check,
        )
    except (ETLError, GenerationError) as exc:
        raise PDFError(f"Не удалось исправить LaTeX: {exc}") from None

    data = task.model_dump()
    if field.name.startswith("choice"):
        data["choices_latex"][int(field.name.removeprefix("choice"))] = fixed.latex
    else:
        data[field.name] = fixed.latex
    tasks = list(worksheet.tasks)
    try:
        tasks[field.index] = GeneratedTask.model_validate(data)
    except ValueError:
        raise PDFError("Исправленный фрагмент нарушает формат задания.") from None
    return replace(worksheet, tasks=tasks)


def build_pdf(
    worksheet: Worksheet,
    output: Path,
    *,
    model: TextModel | None = None,
    compiler: str = "xelatex",
    timeout: int = 45,
) -> Path:
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pdf-", dir=output.parent) as temp:
        directory = Path(temp)
        repairs: dict[FieldRef, int] = {}
        while True:
            try:
                tex = render_worksheet(worksheet)
                pdf = compile_tex(tex, worksheet.tasks, directory, compiler, timeout)
                os.replace(pdf, output)
                return output
            except FragmentProblem as problem:
                if model is None or repairs.get(problem.field, 0) >= 2:
                    raise PDFError(f"Ошибка LaTeX в задании {problem.field.index + 1}: {problem}") from None
                repairs[problem.field] = repairs.get(problem.field, 0) + 1
                worksheet = repair_field(worksheet, problem, model)
