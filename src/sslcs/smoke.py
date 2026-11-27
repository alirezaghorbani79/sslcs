"""End-to-end check of every model backend; writes a JSON report to ``runs/smoke/``.

    python -m sslcs.smoke                      # everything
    python -m sslcs.smoke --only executor embedder
    python -m sslcs.smoke --executor-model qwen3:8b --executor-model hf.co/...xLAM...

Teacher checks call Claude Code: they need a CLAUDE_CODE_OAUTH_TOKEN or a Claude Code login (see
teacher.sh).
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, Field, JsonValue

from sslcs.application.teacher import Teacher, TeacherOutputError
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.skill import Skill
from sslcs.ports.embedder import Embedder
from sslcs.ports.llm import ChatModel, ChatOptions, Message, TeacherRequest, ToolSpec
from sslcs.wiring import build_embedder, build_executor, build_teacher, executor_options

type Component = Literal["executor", "embedder", "teacher"]
COMPONENTS: Final[tuple[Component, ...]] = ("executor", "embedder", "teacher")

XLAM: Final = "hf.co/Salesforce/Llama-xLAM-2-8b-fc-r-gguf:Q5_K_M"


class CheckResult(Frozen):
    component: Component
    name: str
    ok: bool
    seconds: float
    detail: str
    data: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


class SmokeReport(Frozen):
    started_at: datetime
    settings: dict[str, JsonValue]
    results: tuple[CheckResult, ...]
    teacher_usage: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results)


type Check = Callable[[], tuple[bool, str, dict[str, JsonValue]]]


def run_check(component: Component, name: str, check: Check) -> CheckResult:
    started = time.perf_counter()
    try:
        ok, detail, data = check()
    except Exception as exc:  # a smoke test reports every failure instead of stopping
        ok, detail, data = False, f"{type(exc).__name__}: {exc}", {}
    return CheckResult(
        component=component,
        name=name,
        ok=ok,
        seconds=round(time.perf_counter() - started, 2),
        detail=detail,
        data=data,
    )


GET_ORDER: Final = ToolSpec(
    name="get_order",
    description="Fetch an order by its id.",
    parameters={
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
    },
)


def executor_tool_call(chat: ChatModel, options: ChatOptions) -> Check:
    def check() -> tuple[bool, str, dict[str, JsonValue]]:
        response = chat.chat(
            [
                Message.system("You are a customer-support agent. Use tools when needed."),
                Message.user("Where is my order A-1234?"),
            ],
            tools=[GET_ORDER],
            options=options,
        )
        calls = [(c.name, c.arguments) for c in response.tool_calls]
        ok = calls == [("get_order", {"order_id": "A-1234"})]
        data: dict[str, JsonValue] = {
            "tool_calls": [c.raw_arguments for c in response.tool_calls],
            "output_tokens": response.usage.output_tokens,
        }
        return ok, f"tool calls: {calls or response.content[:120]!r}", data

    return check


def executor_json(chat: ChatModel, options: ChatOptions) -> Check:
    schema: dict[str, JsonValue] = {
        "type": "object",
        "properties": {"order_id": {"type": ["string", "null"]}},
        "required": ["order_id"],
        "additionalProperties": False,
    }

    def check() -> tuple[bool, str, dict[str, JsonValue]]:
        response = chat.chat(
            [Message.user("Extract the order id from: 'my order A-1234 never arrived'")],
            response_schema=schema,
            options=options,
        )
        parsed: JsonValue = json.loads(response.content)
        ok = parsed == {"order_id": "A-1234"}
        return ok, f"output: {response.content[:120]!r}", {"output": parsed}

    return check


def embedder_ranking(embedder: Embedder) -> Check:
    documents = [
        "Refund an eligible order and confirm the refund to the customer.",
        "Reset the customer's password and send a login link.",
        "Track the delivery status of a shipped order.",
    ]

    def check() -> tuple[bool, str, dict[str, JsonValue]]:
        docs = embedder.embed_documents(documents)
        query = embedder.embed_queries(["I want my money back for the broken blender"])
        scores = (docs @ query[0]).tolist()
        best = max(range(len(scores)), key=lambda i: scores[i])
        data: dict[str, JsonValue] = {"scores": [round(s, 4) for s in scores]}
        return best == 0, f"dim={embedder.dimension}, scores={data['scores']}", data

    return check


class _Capital(BaseModel):
    country: str
    capital: str


def teacher_basic(teacher: Teacher) -> Check:
    def check() -> tuple[bool, str, dict[str, JsonValue]]:
        request = TeacherRequest(
            task="smoke_basic", system="Answer precisely.", prompt="What is the capital of France?"
        )
        answer = teacher.generate(request, _Capital)
        ok = answer.value.capital.strip().lower() == "paris"
        detail = f"{answer.value.model_dump()} via {answer.model} (cached={answer.cached})"
        return ok, detail, {"cost_usd": answer.usage.cost_usd, "model": answer.model}

    return check


SKILL_SYSTEM: Final = """\
You write customer-support skills in the SSL-CS format: a scheduling layer (when the skill \
applies), a structural layer (scenes of typed steps connected by guarded transitions) and a \
policy layer (risk, side effects, invariants, escalation rules). Conditions are strings such as \
'$order.total > 500' or 'exists($email)'. Every step except ESCALATE needs at least one \
transition; the last transition of a step should be unconditional (omit 'when'). Steps may only \
jump to steps in the same scene, or to YIELD_SUCCESS / YIELD_FAIL; scenes exit via on_success / \
on_fail to another scene or END_SUCCESS / END_FAIL. Every variable a step or condition reads \
must be a declared entity, the builtin 'ticket', or an output of some step. Invariant 'guards' \
and side effects name tools (the 'tool' field of a step), never step ids."""

SKILL_PROMPT: Final = """\
Write the skill 'reset_password' (version 1, provenance origin 'induced') for tickets like \
"I forgot my password and can't log in". It must verify the account email (lookup tool \
'find_customer_by_email'), send a reset link (tool 'send_password_reset', not irreversible), \
confirm to the customer, and escalate to the 'security' queue if the customer says the account \
was hacked."""


def teacher_skill(teacher: Teacher) -> Check:
    def check() -> tuple[bool, str, dict[str, JsonValue]]:
        request = TeacherRequest(task="smoke_skill", system=SKILL_SYSTEM, prompt=SKILL_PROMPT)
        try:
            skill = teacher.generate(request, Skill).value
        except TeacherOutputError as exc:
            errors: list[JsonValue] = list(exc.errors)
            listing = "\n         ".join(f"- {e}" for e in exc.errors)
            return (
                False,
                f"invalid skill ({len(errors)} issues):\n         {listing}",
                {"errors": errors},
            )
        warnings: list[JsonValue] = [str(w) for w in skill.warnings()]
        detail = f"valid skill with {len(skill.steps())} steps, {len(warnings)} warnings"
        return True, detail, {"skill": skill.model_dump(mode="json"), "warnings": warnings}

    return check


def _executor_checks(settings: Settings, models: Sequence[str]) -> list[CheckResult]:
    options = executor_options(settings)
    results: list[CheckResult] = []
    for model in models:
        chat = build_executor(settings, model)
        results.append(
            run_check("executor", f"{model}: tool call", executor_tool_call(chat, options))
        )
        results.append(run_check("executor", f"{model}: json output", executor_json(chat, options)))
    return results


def _embedder_check(settings: Settings) -> Check:
    """Build the embedder inside the check, so a failed model download is reported, not raised."""

    def check() -> tuple[bool, str, dict[str, JsonValue]]:
        return embedder_ranking(build_embedder(settings))()

    return check


def run(
    settings: Settings, components: Sequence[Component], executor_models: Sequence[str]
) -> SmokeReport:
    started_at = datetime.now(UTC)
    results: list[CheckResult] = []
    teacher_usage: dict[str, JsonValue] = {}
    if "executor" in components:
        results += _executor_checks(settings, executor_models)
    if "embedder" in components:
        results.append(run_check("embedder", settings.embed_model, _embedder_check(settings)))
    if "teacher" in components:
        teacher = build_teacher(settings)
        results.append(run_check("teacher", "basic structured answer", teacher_basic(teacher)))
        results.append(run_check("teacher", "generate an SSL-CS skill", teacher_skill(teacher)))
        teacher_usage = {k: v.model_dump(mode="json") for k, v in teacher.meter.summary().items()}
    return SmokeReport(
        started_at=started_at,
        settings=settings.model_dump(mode="json"),
        results=tuple(results),
        teacher_usage=teacher_usage,
    )


def write_report(report: SmokeReport, runs_dir: Path) -> Path:
    stamp = report.started_at.strftime("%Y%m%d-%H%M%S")
    path = runs_dir / "smoke" / f"{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (runs_dir / "smoke" / "latest.json").write_text(report.model_dump_json(indent=2), "utf-8")
    return path


def format_report(report: SmokeReport) -> str:
    lines: list[str] = []
    for r in report.results:
        mark = "PASS" if r.ok else "FAIL"
        lines.append(f"[{mark}] {r.component:<8} {r.name}  ({r.seconds:.1f}s)")
        lines.append(f"         {r.detail}")
    passed = sum(r.ok for r in report.results)
    lines.append(f"\n{passed}/{len(report.results)} checks passed")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.smoke", description=__doc__)
    parser.add_argument("--only", nargs="+", choices=COMPONENTS, default=list(COMPONENTS))
    parser.add_argument(
        "--executor-model",
        action="append",
        dest="executor_models",
        help="repeatable; default: the configured executor model and xLAM-2-8B",
    )
    args = parser.parse_args(argv)
    settings = Settings()
    components: list[Component] = list(args.only)
    models: list[str] = args.executor_models or [settings.executor_model, XLAM]
    report = run(settings, components, models)
    path = write_report(report, settings.runs_dir)
    print(format_report(report))
    print(f"report: {path}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
