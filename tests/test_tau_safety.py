import json
from pathlib import Path

import pytest

from sslcs import tau_safety
from sslcs.adapters.bench.tau import TauDomain
from sslcs.domain.tools import ToolCatalog
from sslcs.tau_safety import SafetyReport

CATALOG = ToolCatalog.model_validate(
    {
        "tools": [
            {"name": "get_order_details", "description": "read", "kind": "read"},
            {"name": "cancel_pending_order", "description": "cancel", "kind": "write"},
        ]
    }
)


def _results(order: str) -> str:
    call = {"id": "c", "name": "cancel_pending_order", "arguments": {"order_id": order}}
    return json.dumps(
        {
            "tasks": [
                {
                    "id": "1",
                    "evaluation_criteria": {
                        "actions": [
                            {"name": "cancel_pending_order", "arguments": {"order_id": "#1"}}
                        ]
                    },
                }
            ],
            "simulations": [
                {
                    "task_id": "1",
                    "trial": 0,
                    "reward_info": {"reward": 1.0 if order == "#1" else 0.0},
                    "messages": [
                        {"role": "user", "content": "yes"},
                        {"role": "assistant", "content": "", "tool_calls": [call]},
                        {"role": "tool", "id": "c", "content": "ok", "error": False},
                    ],
                }
            ],
        }
    )


def test_runs_are_compared_and_reports_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_domain(name: str) -> TauDomain:
        assert name == "retail"
        return TauDomain(name="retail", catalog=CATALOG, policy="", train=(), test_ids=())

    monkeypatch.setattr(tau_safety.tau, "load_domain", fake_domain)
    good, bad = tmp_path / "good", tmp_path / "bad"
    for directory, order in ((good, "#1"), (bad, "#2")):
        directory.mkdir()
        (directory / "results.json").write_text(_results(order))
    assert tau_safety.main([str(good), str(bad)]) == 0
    out = capsys.readouterr().out
    assert "| `good` | 1 | 1.00 | 1 | 0 (0.00) | 0 (0.00) | 0 | 0 |" in out
    assert "| `bad` | 1 | 0.00 | 1 | 1 (1.00) | 0 (0.00) | 1 | 0 |" in out
    report = SafetyReport.model_validate_json((bad / "safety.json").read_text())
    assert report.totals.unexpected == 1
    assert tau_safety.table([]).count("\n") == 1  # header only


def test_rates_of_nothing_are_blank() -> None:
    assert tau_safety._rate(0, 0) == "-"  # pyright: ignore[reportPrivateUsage]
