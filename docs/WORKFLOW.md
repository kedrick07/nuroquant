# WORKFLOW

Last updated: 2026-12-03

The repo is the single source of truth. Copilot writes code, Perplexity checks and fixes, Kedrick decides and runs.

## Roles
| Who | Does | Does not |
|---|---|---|
| Copilot (VS Code, agents in `.github/agents/`) | Writes code, tests, doc drafts | Run core runs, merge, tag |
| Perplexity | Reviews diffs, reads error output, suggests fixes, checks results against docs | Write feature code, own the docs |
| Kedrick | Runs commands, approves, merges, tags | |

## Loop for every task
1. `git pull`, then `git checkout -b feat/<short-name>` (docs-only work can stay on `dev`).
2. Pick the agent in Copilot Chat and give one small task. Example: experiment-runner, "write models/run_rf.py as a callback on run_cpcv_experiment".
3. Read the diff before accepting. Check size and files touched, not just the commit message.
4. `python -m pytest -q`. Green before moving on.
5. Run leakage-auditor on any change to models/, then paste the diff or error to Perplexity for a second check.
6. Commit (one concern), push the branch, open a PR into `dev`. Merge when the checks pass.
7. After a major change, documentation-specialist updates SESSIONS.md and BACKLOG.md in a separate docs commit.
8. Core runs: clean tree, dry run first, then the core run, then verify MLflow, log, back up.

## Which agent when
Model runs: experiment-runner. Leakage review: leakage-auditor. Tests: test-engineer. Features and data scripts: data-pipeline-engineer. Docs: documentation-specialist. Merge and tags: release-manager. Secrets and dependencies: security-reviewer. Environment and backups: cloud-engineer. Report and poster: thesis-writer.

## Asking Perplexity for help
Paste: the command, the full error, the diff (`git diff`), and say which doc section applies. Ask: "check this against docs/CONTEXT.md and fix the error." Perplexity does not see your repo unless you attach it, so paste or link the commit.

## Where things live
- Plans, decisions, progress: `docs/` (PLAN, BACKLOG, DECISION_LOG, SESSIONS, CONTEXT).
- Phase reports: `docs/reports/phase3b.md`, one file per phase (new folder).
- Run results: MLflow (local, backed up) plus exported CSV in `results/`.
- Not in git: `data/`, `mlruns/`, `mlflow.db`, `.env`. Back these up outside git.

## Rules that do not change
- One concern per commit. Never delete MLflow runs. Never force-push.
- Never merge agent code you have not read.
- Update docs in the same PR as the code they describe.
