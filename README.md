# sslcs: the worth of written guidelines in logged conversations

Code and data pipeline for the paper

> A. Ghorbani and M. H. Sadreddini, *Where Do a Support Agent's Procedures Come From? The Worth of
> Written Guidelines in Logged Conversations*, submitted to IEEE Access.

A large teacher model writes *skills* for a customer-support agent: typed procedures with a
scheduling, structural and policy layer. They are written from written guidelines, customer messages
or past conversations, and are checked against the actions that agents recorded, without executing
them. The paper asks how many logged conversations the written guidelines are worth, and compares:
- **skills + log:** the logged action sequences attached to the skills, without another model call;
- **the log alone:** mining it, discovering process models from it, or retrieving the sequences of
  similar conversations, also when these may leave an agent no more freedom than the skills do;
- **trace-verified repair:** the teacher revises the skills from recorded deviations, under a
  deterministic check. It is not shown to beat attaching as many logged paths.

## Setup

Python 3.12. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
./scripts/check.sh          # ruff, pyright (strict), pytest with coverage
```

Or with pip: `python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'`.

**Datasets:** downloaded on first use from their original sources, each pinned by revision and SHA-256.
- ABCD: [asappresearch/abcd](https://github.com/asappresearch/abcd)
- Bitext: Hugging Face
- BANKING77
- τ³-bench retail: [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)

**Teacher model:** reached through the Claude Code command-line client (`scripts/teacher.sh`). It reads
`CLAUDE_CODE_OAUTH_TOKEN` from a `.env` file in the repository root, which is ignored by git. Every
teacher answer is cached by a hash of its full request under `.cache/teacher/`, so a run whose requests
are cached makes no teacher call.

**Local model (re-ranking):** Qwen3-8B served by [Ollama](https://ollama.com).

## Reproducing the paper

The results archive `sslcs-results-v1.7.tar.gz`, attached to the
[v1.7 release](https://github.com/alirezaghorbani79/sslcs/releases/tag/v1.7), contains the saved runs
(`runs/`) and the teacher cache (`.cache/teacher/`). Unpack it in the repository root:

```bash
tar -xzf sslcs-results-v1.7.tar.gz
```

The run scripts below skip runs that already exist, so with the archive in place they only score the
saved runs, and `python -m sslcs.procedures` and the analysis scripts recompute every reported number
exactly. Re-running an induction from the cache makes no teacher call; a re-run library can differ
slightly from the saved one. Each script lists the exact command of every
run; `config.json` in a run records its settings but not every flag (e.g. `--discovery`).

**The article**

| Paper | Command or script |
|---|---|
| Sources without a log (VII-A, Table 3) | `scripts/run_abcd.sh`, `scripts/run_more_seeds.sh`, `python -m sslcs.procedures --runs 'abcd-*'` |
| Worth, skills + log (VII-B, Tables 4 and 5, Fig. 3) | `paper/analysis/source_worth.py`, `paper/analysis/worth_checks.py`, `paper/analysis/mining_groups.py` |
| Holm's correction over all leads (Table 5) | `paper/analysis/wide_correction.py` |
| Worth against process discovery (VII-B) | `paper/analysis/stronger_mining.py` |
| Retrieval by vote (VII-B) | `paper/analysis/voting.py` |
| Documented sequences (VII-B) | `paper/analysis/documented_baseline.py`, `paper/analysis/documented_log_baseline.py` |
| Logs that miss request types (VII-C, Table 6) | `paper/analysis/source_worth.py`, `paper/analysis/stronger_mining.py` |
| New conversations (VII-D, Table 7) | `paper/analysis/confirm.py` (`--outside-official`) |
| Equal freedom (VII-E, Table 8) | `paper/analysis/equal_freedom.py` |
| One-path reader and its controls (VII-F, Table 9) | `scripts/run_attached_reader.sh`, `scripts/run_reader_worth.sh`, `scripts/run_shuffled_reader.sh`, `scripts/run_logged_only_reader.sh`; then `paper/analysis/attached_reader.py --report`, `paper/analysis/reader_worth.py --report`, `paper/analysis/reader_checks.py` |
| Repair against attachment (VII-G, Table 10) | `paper/analysis/attach_or_repair.py` |
| The parts of the repair (VII-G) | `scripts/run_extra_step.sh`, `scripts/run_seeds_and_sizes.sh`, `paper/analysis/repair_parts.py`, `paper/analysis/alternatives.py` |
| Incomplete and wrong guidelines (VII-H) | `scripts/run_abcd.sh` (step 3), `scripts/run_abcd_haiku_holdout.sh`, `scripts/run_wrong_guidelines.sh`, `paper/analysis/source_worth.py` |
| Process discovery with the full log (VII-I) | `paper/analysis/process_discovery.py` |
| Official split, workflow discovery (VII-I) | `scripts/run_official.sh`, `python -m sslcs.workflow --mode hybrid\|guidelines`, `paper/analysis/split_overlap.py` |
| Pilot with the raw guidelines (VIII) | `paper/analysis/raw_guidelines_pilot.py` (`--report`) |
| Policy gate (VIII) | `paper/analysis/gate_eval.py` |

The three scripts on process discovery need [PM4Py](https://github.com/process-intelligence-solutions/pm4py),
which is not a dependency of the package: `uv run --with pm4py python paper/analysis/equal_freedom.py`.

**Further experiments, not in the article**

| Experiment | Command or script |
|---|---|
| Documents versus logs, by coverage | `scripts/run_logs.sh`, `paper/analysis/coverage.py` |
| Readers of the repaired skills | `scripts/run_reader.sh`, `scripts/run_mined_reader.sh`, `paper/analysis/reader_seeds.py`, `paper/analysis/reader_local.py` |
| Classical repair, sensitivity, practice drift, check guard | `scripts/run_sensitivity_drift.sh`, `scripts/run_guard.sh`, `scripts/run_guard_validation.sh`, `paper/analysis/model_repair.py`, `paper/analysis/sensitivity.py`, `paper/analysis/drift.py` |
| Path ranking | `paper/analysis/path_ranking.py` |
| Inventory and grouping | `scripts/run_sweep.sh`, `scripts/run_seeds.sh`, `python -m sslcs.baseline_sweep`, `python -m sslcs.llm_baselines`, `scripts/compare_of.sh` |
| Statistics of these | `paper/analysis/stats_main.py`, `paper/analysis/stats_logs.py` |

Only the reader scripts and the pilot call a model (gpt-oss-20b, served by Ollama) when their answers
are not in `runs/`; with `--report` they read the saved answers.

`paper/analysis/` holds the analysis scripts; they and their outputs (`paper/analysis/out/`) produce
the tables that are not written by the package itself. The paper will be added here once it is
published.

**Results archive:** `scripts/pack_results.sh` creates it from a local `runs/` and `.cache/teacher/`.

## Layout

- `src/sslcs/domain/`: the skill representation (typed layers, validation, rendering).
- `src/sslcs/application/`: induction, routing, repair, runtime.
- `src/sslcs/adapters/`: datasets, LLM backends, embedders, the τ-bench bridge.
- `src/sslcs/*.py`: command-line entry points, one per experiment.
- `tests/`: the test suite (fakes for every model, so no API key is needed).

## License

MIT, see `LICENSE`. The datasets keep their own licenses and are not redistributed here.
