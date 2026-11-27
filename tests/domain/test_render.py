from sslcs.domain.render import to_markdown, to_mermaid, to_prompt
from sslcs.domain.skill import Skill
from tests.helpers import example_data, example_skill


def test_mermaid_structure() -> None:
    skill = example_skill("request_refund")
    text = to_mermaid(skill)
    lines = text.splitlines()
    assert lines[0] == "flowchart TD"
    assert sum(line.strip().startswith("subgraph") for line in lines) == len(skill.structure.scenes)
    # node ids follow step order: extract_order=n0, ask_order=n1, lookup_order=n2,
    # check_eligibility=n3, issue_refund=n4, escalate_refund_failure=n5, confirm=n6, decline=n7
    assert "  START((start)) --> n0" in lines
    assert '  n0 -->|"exists($order_id)"| n2' in lines
    assert "  n1 --> n0" in lines
    assert '  n2 -->|"exists($order)"| n3' in lines  # YIELD_SUCCESS -> S_VERIFY entry
    assert "  n2 --> n7" in lines  # YIELD_FAIL -> S_DECLINE entry
    assert "  n4 --> n5" in lines  # refund failed -> RECOVER
    assert '  n5 -->|"billing"| ESCALATED' in lines
    assert "  n6 --> END_SUCCESS" in lines
    assert '    n3{{"DECIDE: Decide whether' in text
    assert "[refund_api]" in text


def test_mermaid_escapes_labels() -> None:
    data = example_data("request_refund")
    data["structure"]["scenes"][0]["goal"] = 'Find "the" order | now'
    text = to_mermaid(Skill.model_validate(data))
    assert "#quot;the#quot; order #124; now" in text
    # conditions containing quotes are escaped too
    assert "#quot;delivered#quot;" in text


def test_markdown_sections() -> None:
    text = to_markdown(example_skill("request_refund"))
    assert text.startswith("# Request refund (`request_refund` v1, active)")
    for heading in ("## When it applies", "## What it does", "## Rules (policy)"):
        assert heading in text
    assert "| `order_id` | identifier | required |" in text
    assert "```mermaid\nflowchart TD" in text
    assert "`$order.total > 500` → `finance`" in text
    assert "| `refund_api` | yes | yes |" in text
    assert "Does **not** apply to: `refund status`" in text
    assert "## Review warnings" not in text


def test_markdown_lists_warnings() -> None:
    data = example_data("request_refund")
    data["policy"]["risk_level"] = "LOW"
    text = to_markdown(Skill.model_validate(data))
    assert "## Review warnings" in text
    assert "risk_understated" in text


def test_markdown_minimal_skill() -> None:
    text = to_markdown(example_skill("authenticate_customer"))
    assert "Must hold before acting" not in text
    assert "Escalate to a human" not in text


def test_the_prompt_view_numbers_the_steps_and_states_where_each_leads() -> None:
    skill = example_skill("request_refund")
    text = to_prompt(skill)
    lines = text.splitlines()
    assert lines[:3] == ["### Skill: Request refund", f"Goal: {skill.scheduling.goal}", "Steps:"]
    assert lines[3].startswith("1. [note] Extract the order number")  # the entry step first
    assert lines[3].endswith("-> if exists($order_id): 3; else: 2")
    assert lines[4].startswith("2. [ask the customer]")
    assert lines[4].endswith("-> 1")
    assert (
        "3. [look up `get_order`] Fetch the order details. -> if exists($order): 4; else: 8" in text
    )
    assert "[ACTION `refund_api`]" in text
    assert (
        "6. [hand over] Summarize the order and the failed refund attempt for a billing agent.\n"
        in (text)
    )  # handing over ends the skill: no arrow
    assert text.count("-> done") == 2  # both finalizing replies end the skill
    assert "I want my money back" not in text  # router material is left out
    rules = text.split("Rules:\n")[1]
    assert rules.startswith(
        "- Before `refund_api`: get the customer's explicit yes (it cannot be undone)."
    )
    assert "- Before `refund_api`: Only delivered orders can be refunded." in rules
    assert "- Hand over to a human if: " in rules


def test_the_prompt_view_without_the_logical_layer() -> None:
    skill = example_skill("request_refund")
    without = to_prompt(skill, logical=False)
    assert "Rules:" not in without
    assert without == to_prompt(skill).split("Rules:\n")[0]


def test_a_skill_without_rules_says_so() -> None:
    assert to_prompt(example_skill("authenticate_customer")).endswith(
        "Rules:\n- none beyond the policy\n"
    )


def test_pitfalls_come_first_among_the_rules_and_appear_in_the_review_document() -> None:
    skill = example_skill("request_refund")
    policy = skill.policy.model_copy(update={"pitfalls": ("Refund only the items named.",)})
    lean = skill.model_copy(update={"policy": policy})
    rules = to_prompt(lean).split("Rules:\n")[1]
    assert rules.startswith("- Pitfall: Refund only the items named.\n")
    assert "Pitfalls:\n- Refund only the items named." in to_markdown(lean)
    assert "Pitfall" not in to_prompt(skill)  # none declared, none shown
