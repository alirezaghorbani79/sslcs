"""The τ-bench runner, with τ-bench's run replaced by saved results and models by fakes."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sslcs import tau_induce, tau_run
from sslcs.adapters.bench.tau import TauDomain
from sslcs.application.rerank import Reranker
from sslcs.application.routing_setup import RoutingSetup
from sslcs.application.runtime.conversation import AgentError, ConversationAgent
from sslcs.application.runtime.guide import SkillGuide
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.routing_setups import V2
from tests.application.induction.world import VOCABULARY, WorldTeacher
from tests.fakes import FakeChat, FunctionTeacherBackend, KeywordEmbedder
from tests.test_tau_induce import DOMAIN

KEYWORD_V2 = V2.model_copy(update={"embed_model": "keyword"})
KEYWORD_V2_EMBED = KEYWORD_V2.model_copy(update={"name": "v2-embed", "rerank": None})


class FirstChoice:
    calls = 0

    def choose(self, text: str, summaries: object) -> int | None:
        return 0


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A real library on disk, induced from the toy domain by the τ-bench induction command."""
    world = WorldTeacher()

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(FunctionTeacherBackend(world))

    def fake_embedder(settings: Settings | RoutingSetup) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    def fake_domain(name: str) -> TauDomain:
        return DOMAIN

    monkeypatch.setattr(tau_induce.tau, "load_domain", fake_domain)
    monkeypatch.setattr(tau_induce, "build_teacher", fake_teacher)
    monkeypatch.setattr(tau_induce, "build_embedder", fake_embedder)
    monkeypatch.setattr(tau_run, "V2", KEYWORD_V2)
    monkeypatch.setattr(tau_run, "V2_EMBED", KEYWORD_V2_EMBED)
    monkeypatch.setattr(tau_run, "build_route_embedder", fake_embedder)

    def fake_reranker(settings: Settings) -> Reranker:
        return FirstChoice()

    def fake_executor(settings: Settings) -> FakeChat:
        return FakeChat([])

    monkeypatch.setattr(tau_run, "build_reranker", fake_reranker)
    monkeypatch.setattr(tau_run, "build_executor", fake_executor)
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path / "runs"))
    assert tau_induce.main(["--domain", "toy", "--name", "lib"]) == 0
    return tmp_path / "runs" / "tau" / "lib"


def test_exemplars_cover_train_tickets_and_split_requests(library: Path) -> None:
    texts = {str(k): v for k, v in tau_run.exemplars(library, DOMAIN).items()}
    assert texts["w000"] == "please cancel my order ; reset my password"  # the original ticket
    assert texts["w000#r1"] == "please cancel my order"  # its split requests
    assert texts["w000#r2"] == "reset my password"
    assert texts["w002"] == "where is my refund"


def test_load_library_and_build_the_agent(library: Path) -> None:
    loaded = tau_run.load_library(library, DOMAIN)
    assert sorted(s.skill_id for s in loaded.skills) == [
        "cancel_order",
        "reset_password",
        "track_refund",
    ]
    assert loaded.parents == {"w000#r1": "w000", "w000#r2": "w000"}
    embedder = KeywordEmbedder(VOCABULARY)
    agent = tau_run.build_conversation(loaded, Settings(), embedder, route_threshold=0.5)
    assert isinstance(agent, ConversationAgent)
    assert agent.start("t").history == []


def test_calibration_uses_only_requests_the_skills_cite(library: Path) -> None:
    loaded = tau_run.load_library(library, DOMAIN)
    calibration = tau_run.calibrate(loaded, KeywordEmbedder(VOCABULARY))
    cited = {e for s in loaded.skills for e in s.provenance.evidence}
    assert calibration.requests == len(cited)  # not the compound ticket w000 itself
    assert "w000" not in cited
    assert 0 < calibration.threshold <= 1


def test_local_customer_settings() -> None:
    args = tau_run.user_llm_args(Settings())
    assert args["reasoning_effort"] == "none"
    assert args["allowed_openai_params"] == ["reasoning_effort"]
    assert args["temperature"] == 0.0
    assert str(args["api_base"]).endswith("/v1")
    assert tau_run.user_llm_args(Settings(), "openai/gpt-oss-20b")["reasoning_effort"] == "low"


def _results() -> dict[str, Any]:
    return {
        "simulations": [
            {
                "task_id": "5",
                "trial": 0,
                "termination_reason": "user_stop",
                "reward_info": {"reward": 1.0},
                "info": {},
            },
            {
                "task_id": "6",
                "trial": 0,
                "termination_reason": "infrastructure_error",
                "reward_info": None,
                "info": {"error": "AssistantMessage must have either content or tool_calls"},
            },
        ]
    }


def test_main_runs_scores_and_saves(
    library: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    registered: list[tuple[Callable[[], ConversationAgent], str, list[AgentError]]] = []

    def fake_register(
        build: Callable[[], ConversationAgent], name: str, errors: list[AgentError]
    ) -> None:
        registered.append((build, name, errors))
        errors.append(AgentError(conversation_id="tau-1", error="KeyError: 'x'", traceback="tb"))

    seen: list[tau_run.TauRunConfig] = []

    def fake_run(
        config: tau_run.TauRunConfig,
        domain: str,
        settings: Settings,
        checkpoint: Path | None = None,
        concurrency: int = 1,
    ) -> dict[str, Any]:
        seen.append(config)
        return _results()

    def fake_domain(name: str) -> TauDomain:
        return DOMAIN

    monkeypatch.setattr(tau_run.tau, "load_domain", fake_domain)
    monkeypatch.setattr(tau_run, "register", fake_register)
    monkeypatch.setattr(tau_run, "run_tau", fake_run)
    argv = ["--library", str(library), "--agent", "skills", "--tasks", "2", "--trials", "1"]
    argv += ["--name", "dev"]
    argv += ["--split", "test", "--offset", "3"]
    assert tau_run.main(argv) == 0
    ((build, name, _),) = registered
    assert name == tau_run.AGENT_NAME
    assert isinstance(build(), ConversationAgent)  # the registered builder makes this agent
    (config,) = seen
    assert config.offset == 3
    assert config.threshold_source.startswith("calibrated: 95% of ")
    assert config.route_threshold > 0
    assert (config.split, config.tasks, config.trials, config.evaluation, config.user_llm) == (
        "test",
        2,
        1,
        "env",
        tau_run.LOCAL_USER,
    )
    run = tmp_path / "runs" / "tau-eval" / "dev"
    assert json.loads((run / "results.json").read_text()) == _results()
    score = json.loads((run / "score.json").read_text())
    assert score["pass_hat"] == {"1": 0.5}
    assert score["failures"] == 1  # the empty model reply counts as a failed trial
    errors = json.loads((run / "agent_errors.json").read_text())
    assert errors[0]["error"] == "KeyError: 'x'"
    text = (run / "summary.md").read_text()
    assert "**pass^1 = 0.500**" in text
    assert "| 5 | 0 | pass | 1.0 | user_stop |" in text
    assert "| 6 | 0 | failure | 0.0 | infrastructure_error |" in text
    assert "exceptions inside our agent: 1" in text
    assert f"threshold {config.route_threshold:.3f}, calibrated" in text
    seen.clear()
    assert tau_run.main([*argv, "--route-threshold", "0.42", "--name", "given"]) == 0
    assert (seen[0].route_threshold, seen[0].threshold_source) == (0.42, "given")
    assert "saved to" in capsys.readouterr().out


def test_only_retail_is_wired_up() -> None:
    config = tau_run.TauRunConfig(
        name="x",
        domain="airline",
        library="l",
        tasks=1,
        trials=1,
        max_steps=10,
        evaluation="env",
        user_llm="u",
        executor_model="m",
    )
    with pytest.raises(ValueError, match="only retail"):
        tau_run.run_tau(config, "airline", Settings())


def test_summary_without_trials() -> None:
    from sslcs.eval.tau_scoring import summarize  # noqa: PLC0415

    config = tau_run.TauRunConfig(
        name="x",
        domain="retail",
        library="l",
        tasks=0,
        trials=1,
        max_steps=10,
        evaluation="all",
        user_llm="u",
        executor_model="m",
    )
    assert "**no trials**" in tau_run.summary(config, summarize([]), [], 0)


def test_customer_model_names() -> None:
    assert tau_run.customer_llm("qwen3:8b") == "openai/qwen3:8b"
    assert tau_run.customer_llm("claude-haiku-4-5") == "claude-code:claude-haiku-4-5"
    assert tau_run.is_claude("claude-code:claude-haiku-4-5")
    assert not tau_run.is_claude("openai/gpt-oss-20b")


def test_main_with_a_claude_customer_registers_it_and_reports_its_cost(
    library: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    customers: list[tau_run.ClaudeCustomer] = []

    def fake_register_customer(customer: tau_run.ClaudeCustomer) -> None:
        customers.append(customer)

    def fake_run(
        config: tau_run.TauRunConfig,
        domain: str,
        settings: Settings,
        checkpoint: Path | None = None,
        concurrency: int = 1,
    ) -> dict[str, Any]:
        assert config.user_llm == "claude-code:claude-haiku-4-5"
        results = _results()
        results["simulations"][0]["messages"] = [
            {"role": "user", "cost": 0.25},
            {"role": "assistant", "cost": 9.0},  # the agent's cost is not the customer's
            {"role": "user", "cost": None},
        ]
        results["simulations"][1]["messages"] = [{"role": "user", "cost": 0.06}]
        return results

    def fake_domain(name: str) -> TauDomain:
        return DOMAIN

    monkeypatch.setattr(tau_run.tau, "load_domain", fake_domain)

    def no_agent(*args: object) -> None:
        return None

    def embedder(setup: object) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(tau_run, "register", no_agent)
    monkeypatch.setattr(tau_run, "register_customer", fake_register_customer)
    monkeypatch.setattr(tau_run, "build_route_embedder", embedder)
    monkeypatch.setattr(tau_run, "run_tau", fake_run)
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path / "runs"))
    argv = ["--library", str(library), "--agent", "skills", "--name", "claude"]
    argv += ["--user-model", "claude-haiku-4-5"]
    assert tau_run.main(argv) == 0
    assert len(customers) == 1
    text = (tmp_path / "runs" / "tau-eval" / "claude" / "summary.md").read_text()
    assert "simulated customer: $0.31 over all saved trials" in text


def _config(**changes: Any) -> tau_run.TauRunConfig:
    base = tau_run.TauRunConfig(
        name="r",
        domain="retail",
        library="lib",
        tasks=2,
        trials=1,
        max_steps=10,
        evaluation="env",
        user_llm="u",
        executor_model="m",
        code_version="abc123",
    )
    return base.model_copy(update=changes)


def test_a_run_records_its_configuration_and_resumes_only_unchanged(tmp_path: Path) -> None:
    directory = tmp_path / "run"
    assert not tau_run.start_or_resume(directory, _config())  # new run
    assert tau_run.TauRunConfig.model_validate_json((directory / "config.json").read_text()) == (
        _config()
    )
    assert not tau_run.start_or_resume(directory, _config())  # same run, nothing saved yet
    (directory / tau_run.CHECKPOINT).write_text("{}")
    assert tau_run.start_or_resume(directory, _config())  # same run with finished trials
    with pytest.raises(tau_run.ResumeMismatchError, match=r"\(code_version, tasks\)"):
        tau_run.start_or_resume(directory, _config(code_version="def456", tasks=3))


def test_main_refuses_to_resume_a_changed_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(tau_run, "code_version", lambda: "abc123")

    def never(*args: object) -> dict[str, Any]:
        raise AssertionError("must not run")

    monkeypatch.setattr(tau_run, "run_tau", never)
    directory = tmp_path / "runs" / "tau-eval" / "base"
    tau_run.start_or_resume(directory, _config(name="base", agent="llm", library="", tasks=9))
    argv = ["--agent", "llm", "--name", "base", "--tasks", "2"]
    assert tau_run.main(argv) == 2
    assert "started with a different configuration" in capsys.readouterr().err


def test_the_llm_baseline_needs_no_library_and_resumes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path / "runs"))
    seen: list[tuple[tau_run.TauRunConfig, Path | None]] = []

    def fake_run(
        config: tau_run.TauRunConfig,
        domain: str,
        settings: Settings,
        checkpoint: Path | None = None,
        concurrency: int = 1,
    ) -> dict[str, Any]:
        seen.append((config, checkpoint))
        assert checkpoint is not None
        checkpoint.write_text("{}")  # τ-bench saves finished trials here
        return _results()

    monkeypatch.setattr(tau_run, "run_tau", fake_run)
    argv = ["--agent", "llm", "--tasks", "2", "--offset", "10"]
    assert tau_run.main(argv) == 0
    assert "resuming" not in capsys.readouterr().out
    assert tau_run.main(argv) == 0  # the same command again continues the saved run
    assert "resuming llm-agent-train-n2-k1" in capsys.readouterr().out
    (first, checkpoint), (second, _) = seen
    assert first == second
    assert (first.agent, first.library, first.offset) == ("llm", "", 10)
    assert checkpoint is not None
    assert (
        checkpoint == tmp_path / "runs" / "tau-eval" / "llm-agent-train-n2-k1" / "checkpoint.json"
    )
    text = (checkpoint.parent / "summary.md").read_text()
    assert "baseline: τ-bench's own agent (no skills)" in text
    assert "- policy given to the agent" in text


@pytest.mark.parametrize("agent", ["ssl", "ssl-no-logical", "skills"])
def test_library_agents_need_a_library(agent: str) -> None:
    with pytest.raises(SystemExit):
        tau_run.main(["--agent", agent])


def test_run_tau_checkpoints_and_picks_the_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class Results:
        def model_dump(self, mode: str) -> dict[str, Any]:
            return {"simulations": []}

    class Runner:
        @staticmethod
        def run_tasks(**kwargs: Any) -> Results:
            calls.append(kwargs)
            return Results()

    class Environment:
        @staticmethod
        def get_tasks(split: str) -> list[str]:
            return [f"t{i}" for i in range(20)]

    class EvaluationType:
        ENV = "env"
        ALL = "all"

    class Evaluator:
        pass

    Evaluator.EvaluationType = EvaluationType  # type: ignore[attr-defined]
    modules: dict[str, Any] = {
        "tau2.domains.retail.environment": Environment,
        "tau2.evaluator.evaluator": Evaluator,
        "tau2.run": Runner,
    }
    monkeypatch.setattr(tau_run.importlib, "import_module", modules.__getitem__)
    settings = Settings()
    tau_run.run_tau(_config(agent="llm", offset=3), "retail", settings, Path("/c.json"))
    tau_run.run_tau(_config(), "retail", settings)
    baseline, ours = calls
    assert baseline["tasks"] == ["t3", "t4"]
    assert (baseline["agent"], baseline["llm_agent"]) == ("llm_agent", "openai/m")
    assert baseline["llm_args_agent"]["reasoning_effort"] == "none"
    assert (baseline["save_to"], baseline["auto_resume"]) == ("/c.json", True)
    assert (ours["agent"], ours["llm_agent"], ours["save_to"]) == (tau_run.AGENT_NAME, None, None)
    assert ours["auto_resume"] is False


def test_code_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert tau_run.code_version() not in ("", None)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise OSError("no git")

    monkeypatch.setattr(tau_run.subprocess, "run", broken)
    monkeypatch.setattr(tau_run, "CODE_VERSION_FILE", tmp_path / "CODE_VERSION")
    assert tau_run.code_version() == "unknown"
    (tmp_path / "CODE_VERSION").write_text("1625b62-dirty\n")
    assert tau_run.code_version() == "1625b62-dirty"  # a copy of the code without git


@pytest.mark.parametrize(
    ("agent", "logical", "policy"),
    [("ssl", True, True), ("ssl-no-logical", False, True), ("ssl", True, False)],
)
def test_main_with_the_guided_agent(  # noqa: PLR0917 - pytest passes fixtures by position
    library: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    agent: str,
    logical: bool,
    policy: bool,
) -> None:
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path / "runs"))
    built: list[SkillGuide] = []
    policies: list[bool] = []

    def fake_register_guided(
        guide: Callable[[], SkillGuide] | None,
        *,
        policy: bool,
        events: list[tau_run.SkillEvent],
        empties: list[tau_run.EmptyReply],
        enforce: tau_run.Enforcement | None,
    ) -> None:
        assert guide is not None
        assert enforce is None
        built.append(guide())
        policies.append(policy)
        events.append(tau_run.SkillEvent(conversation="c", turn=1, event="opened", skills=("s",)))
        empties.append(
            tau_run.EmptyReply(conversation="c", turn=1, attempt=1, prompt_chars=9, messages=0)
        )

    def fake_run(
        config: tau_run.TauRunConfig,
        domain: str,
        settings: Settings,
        checkpoint: Path | None = None,
        concurrency: int = 1,
    ) -> dict[str, Any]:
        assert (config.agent, config.policy, config.routing_setup) == (agent, policy, "v2-embed")
        return _results()

    def fake_domain(name: str) -> TauDomain:
        return DOMAIN

    def embedder(setup: object) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(tau_run.tau, "load_domain", fake_domain)
    monkeypatch.setattr(tau_run, "register_guided", fake_register_guided)
    monkeypatch.setattr(tau_run, "build_route_embedder", embedder)
    monkeypatch.setattr(tau_run, "run_tau", fake_run)
    argv = ["--library", str(library), "--agent", agent, "--name", "g"]
    argv += [] if policy else ["--no-policy"]
    assert tau_run.main(argv) == 0
    assert tau_run.main(argv) == 0  # resumed: the logs of both sessions are kept
    assert policies == [policy, policy]
    guide = built[0]
    text = guide.open(guide.skill_ids[0])
    assert ("\nRules:\n" in text) is logical
    run = tmp_path / "runs" / "tau-eval" / "g"
    assert len((run / "skill_events.jsonl").read_text().splitlines()) == 2
    assert len((run / "empty_replies.jsonl").read_text().splitlines()) == 2
    summary = (run / "summary.md").read_text()
    assert f"- agent `{agent}`; library" in summary
    assert ("policy given" in summary) is policy


def test_the_no_knowledge_baseline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path / "runs"))
    registered: list[tuple[object, bool]] = []

    def fake_register_guided(
        guide: object, *, policy: bool, empties: list[tau_run.EmptyReply]
    ) -> None:
        registered.append((guide, policy))

    def fake_run(
        config: tau_run.TauRunConfig,
        domain: str,
        settings: Settings,
        checkpoint: Path | None = None,
        concurrency: int = 1,
    ) -> dict[str, Any]:
        assert (config.agent, config.policy, config.library) == ("llm", False, "")
        return _results()

    monkeypatch.setattr(tau_run, "register_guided", fake_register_guided)
    monkeypatch.setattr(tau_run, "run_tau", fake_run)
    assert tau_run.main(["--agent", "llm", "--no-policy", "--name", "none"]) == 0
    assert registered == [(None, False)]
    summary = (tmp_path / "runs" / "tau-eval" / "none" / "summary.md").read_text()
    assert "policy **withheld**" in summary


def test_run_tau_uses_the_guided_agent_on_the_plain_model(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class Results:
        def model_dump(self, mode: str) -> dict[str, Any]:
            return {"simulations": []}

    class Runner:
        @staticmethod
        def run_tasks(**kwargs: Any) -> Results:
            calls.append(kwargs)
            return Results()

    class Environment:
        @staticmethod
        def get_tasks(split: str) -> list[str]:
            return ["t0"]

    class Evaluator:
        class EvaluationType:
            ENV = "env"
            ALL = "all"

    modules: dict[str, Any] = {
        "tau2.domains.retail.environment": Environment,
        "tau2.evaluator.evaluator": Evaluator,
        "tau2.run": Runner,
    }
    monkeypatch.setattr(tau_run.importlib, "import_module", modules.__getitem__)
    tau_run.run_tau(_config(agent="ssl"), "retail", Settings())
    tau_run.run_tau(_config(agent="llm", policy=False), "retail", Settings())
    tau_run.run_tau(_config(agent="llm"), "retail", Settings())
    tau_run.run_tau(_config(agent="llm", enforce=True), "retail", Settings())
    guided, no_policy, plain, enforced = calls
    assert enforced["agent"] == tau_run.GUIDED_AGENT
    assert (guided["agent"], guided["llm_agent"]) == (tau_run.GUIDED_AGENT, "openai/m")
    assert (no_policy["agent"], no_policy["llm_agent"]) == (tau_run.GUIDED_AGENT, "openai/m")
    assert plain["agent"] == "llm_agent"  # with the policy: τ-bench's agent, unchanged


@pytest.mark.parametrize("agent", ["ssl", "llm"])
def test_enforcement_takes_the_confirmation_rules_from_the_library(
    library: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, agent: str
) -> None:
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path / "runs"))
    seen: list[tuple[bool, tau_run.Enforcement | None]] = []

    def fake_register_guided(
        guide: Callable[[], SkillGuide] | None,
        *,
        policy: bool,
        events: list[tau_run.SkillEvent],
        empties: list[tau_run.EmptyReply],
        enforce: tau_run.Enforcement | None,
    ) -> None:
        seen.append((guide is not None, enforce))

    def fake_run(
        config: tau_run.TauRunConfig,
        domain: str,
        settings: Settings,
        checkpoint: Path | None = None,
        concurrency: int = 1,
    ) -> dict[str, Any]:
        assert config.enforce
        return _results()

    def fake_domain(name: str) -> TauDomain:
        return DOMAIN

    def embedder(setup: object) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(tau_run.tau, "load_domain", fake_domain)
    monkeypatch.setattr(tau_run, "register_guided", fake_register_guided)
    monkeypatch.setattr(tau_run, "build_route_embedder", embedder)
    monkeypatch.setattr(tau_run, "run_tau", fake_run)
    argv = ["--library", str(library), "--agent", agent, "--enforce", "--name", "e"]
    assert tau_run.main(argv) == 0
    ((with_skills, enforcement),) = seen
    assert with_skills is (agent == "ssl")  # llm: the text baseline with the rule enforced
    assert enforcement is not None
    loaded = tau_run.load_library(library, DOMAIN)
    expected = {
        e.tool for s in loaded.skills for e in s.policy.side_effects if e.requires_confirmation
    }
    assert enforcement.tools == expected
    assert isinstance(enforcement.judge, tau_run.ConfirmationJudge)
    summary = (tmp_path / "runs" / "tau-eval" / "e" / "summary.md").read_text()
    assert "confirmation **enforced**" in summary


def test_the_enforced_text_baseline_needs_a_library() -> None:
    with pytest.raises(SystemExit):
        tau_run.main(["--agent", "llm", "--enforce"])


def test_a_jsonl_log_writes_each_record_at_once(tmp_path: Path) -> None:
    log: tau_run.JsonlLog[tau_run.SkillEvent] = tau_run.JsonlLog(tmp_path / "run" / "ev.jsonl")
    event = tau_run.SkillEvent(conversation="c", turn=1, event="opened", skills=("s",))
    log.append(event)
    assert log.path.read_text().splitlines() == [event.model_dump_json()]  # on disk already
    log.append(event)
    assert len(log.path.read_text().splitlines()) == 2


def test_concurrency_reaches_tau_bench(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class Results:
        def model_dump(self, mode: str) -> dict[str, Any]:
            return {"simulations": []}

    class Runner:
        @staticmethod
        def run_tasks(**kwargs: Any) -> Results:
            calls.append(kwargs)
            return Results()

    class Environment:
        @staticmethod
        def get_tasks(split: str) -> list[str]:
            return ["t0"]

    class Evaluator:
        class EvaluationType:
            ENV = "env"
            ALL = "all"

    modules: dict[str, Any] = {
        "tau2.domains.retail.environment": Environment,
        "tau2.evaluator.evaluator": Evaluator,
        "tau2.run": Runner,
    }
    monkeypatch.setattr(tau_run.importlib, "import_module", modules.__getitem__)
    tau_run.run_tau(_config(), "retail", Settings(), concurrency=4)
    assert calls[0]["max_concurrency"] == 4


def test_main_passes_concurrency(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path / "runs"))
    seen: list[int] = []

    def fake_run(
        config: tau_run.TauRunConfig,
        domain: str,
        settings: Settings,
        checkpoint: Path | None = None,
        concurrency: int = 1,
    ) -> dict[str, Any]:
        seen.append(concurrency)
        return _results()

    monkeypatch.setattr(tau_run, "run_tau", fake_run)
    assert tau_run.main(["--agent", "llm", "--name", "c", "--concurrency", "3"]) == 0
    assert seen == [3]
    saved = json.loads((tmp_path / "runs" / "tau-eval" / "c" / "config.json").read_text())
    assert "concurrency" not in saved  # an execution detail: resuming with another value is fine
