"""Run an agent on τ³-bench tasks and score it.

    python -m sslcs.tau_run --library runs/tau/retail-policy-split --split train --tasks 10

The skill agents use the library's skills, the v2 router and the local executor model (thinking
off). The simulated customer is a local model by default; ``--user-model claude-*`` runs it
through Claude Code. ``--evaluation env`` scores the final database state only; ``--evaluation
all`` adds τ³-bench's full evaluation.

Results: ``runs/tau-eval/<name>/``: ``results.json`` (τ³-bench's record of every conversation),
``score.json`` and ``summary.md`` (model failures count as failed trials, see
``eval.tau_scoring``), and ``agent_errors.json`` (exceptions inside the agent, if any).
"""

import argparse
import importlib
import json
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, Literal

from sslcs.adapters.bench import tau
from sslcs.adapters.bench.tau_agent import AGENT_NAME, RETAIL_HANDOFF, register
from sslcs.adapters.bench.tau_ssl_agent import (
    GUIDED_AGENT,
    EmptyReply,
    Enforcement,
    Sink,
    SkillEvent,
)
from sslcs.adapters.bench.tau_ssl_agent import register as register_guided
from sslcs.adapters.bench.tau_user import CUSTOMER_USER, ClaudeCustomer
from sslcs.adapters.bench.tau_user import register as register_customer
from sslcs.adapters.llm.claude_code import ClaudeCodeTeacher
from sslcs.adapters.skill_yaml import read_skill
from sslcs.application.calibration import Calibration, calibrate_threshold
from sslcs.application.induction.steps import PARENT
from sslcs.application.routing_setup import make_router
from sslcs.application.runtime.actor import StepActor
from sslcs.application.runtime.confirmation import ConfirmationJudge
from sslcs.application.runtime.conversation import AgentError, ConversationAgent
from sslcs.application.runtime.executor import GraphExecutor
from sslcs.application.runtime.guide import SkillGuide
from sslcs.config import PROJECT_ROOT, Settings
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.render import to_prompt
from sslcs.domain.skill import Skill
from sslcs.domain.tools import ToolCatalog
from sslcs.eval.tau_scoring import TauScore, TrialScore, score_results
from sslcs.induce import InductionReport
from sslcs.ports.embedder import Embedder
from sslcs.routing_setups import V2, V2_EMBED
from sslcs.wiring import build_executor, build_reranker, build_route_embedder, executor_options

type Evaluation = Literal["env", "all"]

LOCAL_USER: Final = "openai/qwen3:8b"
CHECKPOINT: Final = "checkpoint.json"
"""τ-bench's own per-trial checkpoint inside a run directory (resume skips what it holds)."""


type AgentKind = Literal["llm", "ssl", "ssl-no-logical", "skills"]
GUIDED_KINDS: Final = ("ssl", "ssl-no-logical")


class TauRunConfig(Frozen):
    name: str
    benchmark: str = "tau2-bench 1.0.1"
    domain: str
    agent: AgentKind = "skills"
    """``llm``: τ-bench's own tool-calling agent on the local model with the full policy (the
    zero-shot baseline); ``ssl``: the same agent with the routed SSL skills in its context (the
    SSL-CS runtime); ``ssl-no-logical``: the same without the skills' logical layer
    (ablation); ``skills``: the code-driven graph executor (position tracked by code)."""
    library: str
    split: Literal["train", "test"] = "train"
    tasks: int
    offset: int = 0
    """Tasks skipped at the start of the split (development runs on tasks not yet inspected)."""
    trials: int
    max_steps: int
    evaluation: Evaluation
    user_llm: str
    executor_model: str
    routing_setup: str = V2.name
    route_threshold: float = V2.route_threshold
    threshold_source: str = "setup"
    """``setup``, ``calibrated: ...`` (held-out train requests) or ``given``."""
    enforce: bool = False
    """True: tools the skills mark as needing confirmation run only after the customer agreed to
    exactly that action (the logical layer enforced in code)."""
    policy: bool = True
    """False: the store's written policy is withheld from the agent (knowledge only from the
    tickets the skills were induced from)."""
    code_version: str = ""
    """``git describe`` of the code that ran (a resumed run must use the same code)."""


def exemplars(library: Path, domain: tau.TauDomain) -> dict[TicketId, str]:
    """Texts of everything the skills may cite as evidence: train tickets and split requests."""
    texts = {t.ticket.ticket_id: t.ticket.text for t in domain.train}
    report = InductionReport.model_validate_json((library / "induction.json").read_text("utf-8"))
    texts.update({r.ticket_id: r.text for r in report.requests})
    return texts


class Library(Frozen):
    """A saved library with what routing needs: the texts its evidence ids refer to."""

    skills: tuple[Skill, ...]
    """Active skills."""
    catalog: ToolCatalog
    texts: dict[TicketId, str]
    parents: dict[TicketId, TicketId]
    """Split request -> the ticket it came from."""


def load_library(library: Path, domain: tau.TauDomain) -> Library:
    skills = [read_skill(p) for p in sorted((library / "skills").glob("*.yaml"))]
    catalog = ToolCatalog.model_validate_json((library / "catalog.json").read_text("utf-8"))
    report = InductionReport.model_validate_json((library / "induction.json").read_text("utf-8"))
    parents = {
        r.ticket_id: TicketId(r.metadata[PARENT]) for r in report.requests if PARENT in r.metadata
    }
    return Library(
        skills=tuple(s for s in skills if s.is_active),
        catalog=catalog,
        texts=exemplars(library, domain),
        parents=parents,
    )


def calibrate(library: Library, embedder: Embedder) -> Calibration:
    """The routing threshold at which 95 % of the library's held-out train requests route."""
    cited = {e for s in library.skills for e in s.provenance.evidence}
    requests = {i: t for i, t in library.texts.items() if i in cited}
    return calibrate_threshold(
        library.skills, requests, library.parents, embedder, top_k=V2.router.top_k
    )


def build_conversation(
    library: Library, settings: Settings, embedder: Embedder, route_threshold: float
) -> ConversationAgent:
    skills = list(library.skills)
    router = make_router(
        V2, skills, embedder, exemplars=library.texts, reranker=build_reranker(settings)
    )
    actor = StepActor(build_executor(settings), executor_options(settings))
    return ConversationAgent(
        skills,
        router,
        GraphExecutor(actor, None, library.catalog),
        route_threshold=route_threshold,
        handoff=RETAIL_HANDOFF,
        read_requests=actor.requests,
    )


def enforcement_of(library: Library, settings: Settings) -> Enforcement:
    """The library's confirmation rules, checked by the local model as judge."""
    tools = frozenset(
        e.tool for s in library.skills for e in s.policy.side_effects if e.requires_confirmation
    )
    judge = ConfirmationJudge(build_executor(settings), executor_options(settings))
    return Enforcement(tools=tools, judge=judge)


def build_guide(library: Library, embedder: Embedder, *, logical: bool) -> SkillGuide:
    """The skill guide: the catalog is ranked with the embedding stage of router v2 (the model
    itself chooses which skill to open, so no re-ranking and no threshold)."""
    skills = list(library.skills)
    router = make_router(V2_EMBED, skills, embedder, exemplars=library.texts)
    return SkillGuide(skills, router, render=lambda skill: to_prompt(skill, logical=logical))


CLAUDE_PREFIX: Final = "claude-code:"


def is_claude(user_llm: str) -> bool:
    """True if the customer is played by Claude (through the teacher backend), not Ollama."""
    return user_llm.startswith(CLAUDE_PREFIX)


def customer_llm(user_model: str) -> str:
    """``--user-model`` as recorded in the run config: ``claude-*`` models run through Claude
    Code, any other name is a local Ollama model."""
    if user_model.startswith("claude"):
        return CLAUDE_PREFIX + user_model
    return f"openai/{user_model}"


def user_llm_args(settings: Settings, user_llm: str = LOCAL_USER) -> dict[str, Any]:
    """A local model as simulated customer, through Ollama's OpenAI-compatible API. gpt-oss
    cannot switch its reasoning off; it gets the lowest level instead."""
    return {
        "temperature": 0.0,
        "api_base": settings.executor_base_url,
        "api_key": settings.executor_api_key or "ollama",
        "reasoning_effort": "low" if "gpt-oss" in user_llm else "none",
        "allowed_openai_params": ["reasoning_effort"],
    }


def executor_llm_args(settings: Settings) -> dict[str, Any]:
    """The local executor model for τ-bench's own agent, with the skill executor's settings."""
    return {
        "temperature": 0.0,
        "api_base": settings.executor_base_url,
        "api_key": settings.executor_api_key or "ollama",
        "reasoning_effort": settings.executor_reasoning_effort or "none",
        "allowed_openai_params": ["reasoning_effort"],
    }


def run_tau(
    config: TauRunConfig,
    domain_name: str,
    settings: Settings,
    checkpoint: Path | None = None,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Run the tasks through τ³-bench and return its results as JSON data.

    With ``checkpoint``, each finished trial is saved there and a later call skips it.
    ``concurrency`` is not part of the run config: conversations are independent."""
    environment: Any = importlib.import_module("tau2.domains.retail.environment")
    evaluator: Any = importlib.import_module("tau2.evaluator.evaluator")
    runner: Any = importlib.import_module("tau2.run")
    if domain_name != "retail":
        raise ValueError(f"only retail is wired up so far, not {domain_name!r}")
    tasks = environment.get_tasks(config.split)[config.offset : config.offset + config.tasks]
    evaluation = (
        evaluator.EvaluationType.ENV if config.evaluation == "env" else evaluator.EvaluationType.ALL
    )
    plain_llm = config.agent != "skills"  # τ-bench's own agent, or the guided agent built on it
    if config.agent == "skills":
        agent = AGENT_NAME
    elif config.agent == "llm" and config.policy and not config.enforce:
        agent = "llm_agent"  # unchanged τ-bench
    else:
        agent = GUIDED_AGENT
    results = runner.run_tasks(
        domain=domain_name,
        tasks=tasks,
        agent=agent,
        llm_agent=f"openai/{config.executor_model}" if plain_llm else None,
        llm_args_agent=executor_llm_args(settings) if plain_llm else None,
        save_to=str(checkpoint) if checkpoint is not None else None,
        auto_resume=checkpoint is not None,
        user=CUSTOMER_USER if is_claude(config.user_llm) else "user_simulator",
        llm_user=config.user_llm,
        llm_args_user={}
        if is_claude(config.user_llm)
        else user_llm_args(settings, config.user_llm),
        num_trials=config.trials,
        max_steps=config.max_steps,
        evaluation_type=evaluation,
        max_concurrency=concurrency,
        console_display=False,
        log_level="ERROR",
    )
    data: dict[str, Any] = results.model_dump(mode="json")
    return data


def summary(
    config: TauRunConfig, score: TauScore, trials: Sequence[TrialScore], errors: int
) -> str:
    pass_hat = ", ".join(f"pass^{k} = {v:.3f}" for k, v in score.pass_hat.items()) or "no trials"
    lines = [
        f"# τ-bench run `{config.name}`",
        "",
        "- policy "
        + ("given to the agent" if config.policy else "**withheld** (knowledge only from skills)")
        + ("; confirmation **enforced** from the skills' rules" if config.enforce else ""),
        f"- {config.benchmark}, domain {config.domain}, split {config.split}: {len(score.tasks)} "
        f"tasks (from #{config.offset}) x {config.trials} trials; evaluation `{config.evaluation}`",
        (
            f"- agent `{config.agent}`; library `{config.library}`; router "
            f"`{config.routing_setup}` (threshold "
            f"{config.route_threshold:.3f}, {config.threshold_source}); executor "
            f"`{config.executor_model}`; simulated customer `{config.user_llm}`"
            if config.agent != "llm"
            else f"- baseline: τ-bench's own agent (no skills) on "
            f"`{config.executor_model}`; simulated customer `{config.user_llm}`"
        ),
        f"- **{pass_hat}**",
        f"- model/agent failures counted as failed trials: {score.failures}; "
        f"exceptions inside our agent: {errors}; trials lost to connection problems "
        f"(rerun): {score.missing}",
        "",
        "| task | trial | result | reward | termination |",
        "|---|---|---|---|---|",
    ]
    for t in trials:
        result = "pass" if t.success else ("fail" if t.kind == "scored" else t.kind)
        reward = "-" if t.reward is None else t.reward
        lines.append(f"| {t.task_id} | {t.trial} | {result} | {reward} | {t.termination} |")
    return "\n".join(lines) + "\n"


CODE_VERSION_FILE: Final = PROJECT_ROOT / "CODE_VERSION"
"""Version of a copy of the code made without git metadata (written when the copy is made)."""


def code_version() -> str:
    """``git describe --always --dirty`` of this checkout; outside a repository, the version
    recorded in ``CODE_VERSION`` when the code was copied, else "unknown"."""
    try:
        done = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        if CODE_VERSION_FILE.exists():
            return CODE_VERSION_FILE.read_text("utf-8").strip() or "unknown"
        return "unknown"
    return done.stdout.strip() or "unknown"


class ResumeMismatchError(RuntimeError):
    """A run directory holds a run started with another configuration (or other code)."""


def start_or_resume(directory: Path, config: TauRunConfig) -> bool:
    """Record ``config`` for a new run; for an existing one, check it is the same run. Returns
    True if finished trials are already saved (they will be skipped)."""
    saved = directory / "config.json"
    if saved.exists():
        before = TauRunConfig.model_validate_json(saved.read_text("utf-8"))
        if before != config:
            changed = sorted(
                k for k, v in config.model_dump().items() if before.model_dump().get(k) != v
            )
            raise ResumeMismatchError(
                f"run {config.name!r} was started with a different configuration "
                f"({', '.join(changed)}); continue it with the same settings and code, or use "
                "a new --name"
            )
    directory.mkdir(parents=True, exist_ok=True)
    saved.write_text(config.model_dump_json(indent=2), "utf-8")
    return (directory / CHECKPOINT).exists()


def customer_cost(results: dict[str, Any]) -> float:
    """What the simulated customer cost over every saved trial (resumed sessions included)."""
    total = 0.0
    simulations: list[dict[str, Any]] = results.get("simulations") or []
    for simulation in simulations:
        messages: list[dict[str, Any]] = simulation.get("messages") or []
        total += sum(float(m.get("cost") or 0.0) for m in messages if m.get("role") == "user")
    return total


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sslcs.tau_run", description=__doc__)
    parser.add_argument("--library", type=Path, default=None, help="needed unless --agent llm")
    parser.add_argument(
        "--agent",
        choices=["llm", "ssl", "ssl-no-logical", "skills"],
        default="ssl",
        help="llm: τ-bench's own agent (baseline); ssl: the same with the routed SSL skills in "
        "its context; ssl-no-logical: without the logical layer; skills: the graph executor",
    )
    parser.add_argument(
        "--enforce",
        action="store_true",
        help="run account-changing tools the skills mark as needing confirmation only after the "
        "customer agreed to exactly that action",
    )
    parser.add_argument(
        "--no-policy",
        action="store_true",
        help="withhold the store's written policy (knowledge only from the skills)",
    )
    parser.add_argument("--domain", default="retail")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--tasks", type=int, default=3, help="N tasks of the split")
    parser.add_argument("--offset", type=int, default=0, help="skip the first M tasks")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--evaluation", choices=["env", "all"], default="env")
    parser.add_argument("--name", default=None, help="run again with the same name to resume")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="conversations in parallel (faster; set OLLAMA_NUM_PARALLEL for the model to keep up)",
    )
    parser.add_argument(
        "--user-model",
        default=LOCAL_USER.removeprefix("openai/"),
        help="model that plays the customer (not part of the system under test): a local "
        "Ollama model, or claude-* through Claude Code",
    )
    parser.add_argument(
        "--route-threshold",
        default="auto",
        help="'auto': calibrate on the library's held-out train requests (default), or a number",
    )
    return parser


def _library_agent(
    config: TauRunConfig,
    library: Path,
    route_threshold: str,
    *,
    errors: list[AgentError],
    events: Sink[SkillEvent],
    empties: Sink[EmptyReply],
) -> TauRunConfig:
    """Load the library and register the agent that uses it: the guided agent (skill catalog,
    skills opened by the model) or the graph executor (route threshold calibrated)."""
    settings = Settings()
    loaded = load_library(library, tau.load_domain(config.domain))
    enforcement = enforcement_of(loaded, settings) if config.enforce else None
    if config.agent == "llm":  # τ-bench's agent with the skills' confirmation rules enforced
        register_guided(
            None, policy=config.policy, events=events, empties=empties, enforce=enforcement
        )
        return config
    if config.agent in GUIDED_KINDS:
        embedder = build_route_embedder(V2_EMBED)
        logical = config.agent == "ssl"
        register_guided(
            lambda: build_guide(loaded, embedder, logical=logical),
            policy=config.policy,
            events=events,
            empties=empties,
            enforce=enforcement,
        )
        return config.model_copy(
            update={"routing_setup": V2_EMBED.name, "threshold_source": "not used (catalog)"}
        )
    embedder = build_route_embedder(V2)
    if route_threshold == "auto":
        calibration = calibrate(loaded, embedder)
        threshold = calibration.threshold
        source = (
            f"calibrated: {calibration.routed_share:.0%} of {calibration.requests} held-out "
            "train requests route"
        )
    else:
        threshold, source = float(route_threshold), "given"
    register(lambda: build_conversation(loaded, settings, embedder, threshold), AGENT_NAME, errors)
    return config.model_copy(update={"route_threshold": threshold, "threshold_source": source})


def _claude_customer(config: TauRunConfig, settings: Settings) -> bool:
    """Register the Claude customer if the run uses one."""
    if not is_claude(config.user_llm):
        return False
    backend = ClaudeCodeTeacher(
        settings.teacher_script,
        model=config.user_llm.removeprefix(CLAUDE_PREFIX),
        timeout_s=settings.teacher_timeout_s,
    )
    register_customer(ClaudeCustomer(backend))
    return True


class JsonlLog[T: Frozen]:
    """Records appended to a JSON-lines file as they happen (thread-safe)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def append(self, item: T, /) -> None:
        line = item.model_dump_json() + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(line)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    settings = Settings()
    agent: AgentKind = args.agent
    library: Path | None = args.library
    if (agent != "llm" or args.enforce) and library is None:
        parser.error(f"--agent {agent}{' --enforce' if args.enforce else ''} needs --library")
    label = library.name if library is not None and agent != "llm" else "llm-agent"
    name = args.name or f"{label}-{args.split}-n{args.tasks}-k{args.trials}"
    config = TauRunConfig(
        name=name,
        domain=args.domain,
        agent=agent,
        library=str(library) if library is not None and agent != "llm" else "",
        split=args.split,
        tasks=args.tasks,
        offset=args.offset,
        trials=args.trials,
        max_steps=args.max_steps,
        evaluation=args.evaluation,
        user_llm=customer_llm(args.user_model),
        executor_model=settings.executor_model,
        code_version=code_version(),
        policy=not args.no_policy,
        enforce=args.enforce,
    )
    errors: list[AgentError] = []
    directory = settings.runs_dir / "tau-eval" / name
    # analysis logs, written line by line (kept when a run is stopped; resumed runs add to them)
    events: JsonlLog[SkillEvent] = JsonlLog(directory / "skill_events.jsonl")
    empties: JsonlLog[EmptyReply] = JsonlLog(directory / "empty_replies.jsonl")
    if library is not None and (agent != "llm" or config.enforce):
        config = _library_agent(
            config, library, args.route_threshold, errors=errors, events=events, empties=empties
        )
    elif not config.policy:  # τ-bench's agent without the policy
        register_guided(None, policy=False, empties=empties)
    try:
        resumed = start_or_resume(directory, config)
    except ResumeMismatchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if resumed:
        print(f"resuming {name}: finished trials are kept and skipped", flush=True)
    claude = _claude_customer(config, settings)
    results = run_tau(config, args.domain, settings, directory / CHECKPOINT, args.concurrency)
    trials, score = score_results(results)
    (directory / "results.json").write_text(json.dumps(results, indent=1), "utf-8")
    (directory / "score.json").write_text(score.model_dump_json(indent=2), "utf-8")
    (directory / "agent_errors.json").write_text(  # exceptions of this session only
        json.dumps([e.model_dump() for e in errors], indent=2), "utf-8"
    )
    text = summary(config, score, trials, len(errors))
    if claude:
        text += f"- simulated customer: ${customer_cost(results):.2f} over all saved trials\n"
    (directory / "summary.md").write_text(text, "utf-8")
    print(text)
    print(f"saved to {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
