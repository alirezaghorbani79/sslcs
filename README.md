# sslcs: source analysis and trace-verified repair of induced support skills

Code and data pipeline for the paper

> A. Ghorbani and M. H. Sadreddini, *Where Do a Support Agent's Procedures Come From? Source Analysis
> and Trace-Verified Repair of Induced Skills*, submitted to IEEE Access.

A large teacher model writes *skills*: typed procedures with a scheduling, structural and policy layer,
for a customer-support agent. They are written from customer messages, written guidelines or past
conversations. Each skill is checked against the actions that agents recorded, without executing it.
**Trace-verified repair** then:
- routes recorded conversations to the skills;
- groups their deviations under a support threshold;
- has the teacher revise the skills under a policy gate;
- keeps a revision only if the check confirms it.

Further passes remove steps that skills force but agents skip, and integrate the log's frequent paths.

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

The results archive `sslcs-results.tar.gz`, attached to the
[v1.4 release](https://github.com/alirezaghorbani79/sslcs/releases/tag/v1.4), contains the saved runs
(`runs/`) and the teacher cache (`.cache/teacher/`). Unpack it in the repository root:

```bash
tar -xzf sslcs-results.tar.gz
```

The run scripts below skip runs that already exist, so with the archive in place they only score the
saved runs, and `python -m sslcs.procedures` and the analysis scripts recompute every reported number
exactly. Re-running an induction from the cache makes no teacher call; a re-run library can differ
slightly from the saved one (Appendix B of the paper). Each script lists the exact command of every
run; `config.json` in a run records its settings but not every flag (e.g. `--discovery`).

| Paper | Command or script |
|---|---|
| Inventory and grouping (Appendix A) | `scripts/run_sweep.sh`, `scripts/run_seeds.sh`, `python -m sslcs.baseline_sweep`, `python -m sslcs.llm_baselines`, `scripts/compare_of.sh` |
| Sources on ABCD (VII-A, VII-B) | `python -m sslcs.induce --dataset abcd ...` (see `scripts/run_abcd.sh`), `python -m sslcs.procedures --runs 'abcd-*'` |
| Placement and trace-verified repair, ablations (VII-C) | `scripts/run_abcd.sh` (`python -m sslcs.place`, `python -m sslcs.trace_repair`) |
| Extra-step pass (VII-C) | `scripts/run_extra_step.sh` (`--mode extra`) |
| Incomplete guidelines (VII-F) | `scripts/run_abcd.sh` (step 3), `scripts/run_abcd_haiku_holdout.sh` |
| Seeds 3–5, repair from 100 / 300 conversations | `scripts/run_seeds_and_sizes.sh` |
| Wrong guidelines (VII-G) | `scripts/run_wrong_guidelines.sh` (`--guidelines-corrupt 0.5`) |
| One-path reader (VII-E) | `scripts/run_reader.sh` (`python -m sslcs.workflow --mode skills`) |
| Documents versus logs, coverage sweep (VII-H, Fig. 3) | `scripts/run_logs.sh` (`--mode paths`, `--unlogged 0.5`), `paper/analysis/*.py`, `scripts/run_mined_reader.sh` |
| Path ranking with complete logs (VII-H) | `paper/analysis/path_ranking.py` |
| Repair parts, six seeds (VII-C, Table 8) | `scripts/run_more_seeds.sh`, `paper/analysis/repair_parts.py` |
| Classical-repair baseline, gate check, sensitivity, practice drift (VII-C) | `scripts/run_sensitivity_drift.sh`, `paper/analysis/model_repair.py`, `paper/analysis/gate_eval.py`, `paper/analysis/sensitivity.py`, `paper/analysis/drift.py` |
| Check guard and its independent validation (VII-C) | `scripts/run_guard.sh`, `scripts/run_guard_validation.sh` (`--guard-checks`), `paper/analysis/drift.py` |
| One-path reader, six seeds (VII-E) | `scripts/run_reader.sh`, `paper/analysis/reader_seeds.py` |
| Test split (VII-I) | `python -m sslcs.procedures --runs ... --split test` |
| Official split, workflow discovery (VII-J) | `scripts/run_official.sh`, `python -m sslcs.workflow --mode hybrid\|guidelines` |
| Statistics (Appendix C) | `paper/analysis/stats_main.py`, `paper/analysis/stats_logs.py` |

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
