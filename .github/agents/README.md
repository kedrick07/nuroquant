# NuroQuant Copilot agents

Put these files in `.github/agents/` (Copilot may require the `.agent.md` suffix, for example `cloud-engineer.agent.md`). Each agent reads `docs/AGENTS.md`, `docs/CONTEXT.md` and `docs/PLAN.md` first, so the repo docs stay the single source of truth.

| Agent | Use it for |
|---|---|
| experiment-runner | Phase 3b model runs, MLflow verification, logging |
| leakage-auditor | Checking splits, tuning, and metrics for leakage before trusting a result |
| data-pipeline-engineer | `fetch_and_validate/` and `features/` scripts and QA gates |
| test-engineer | pytest tests for CPCV, transforms, tuning, metrics |
| documentation-specialist | Updating `docs/` after each major change |
| release-manager | dev to main merges and `phaseN-complete` tags |
| security-reviewer | Secrets, dependencies, data licensing |
| cloud-engineer | Environment, backups, free hosting for the dashboard |
| thesis-writer | Report, poster, and supervisor updates |
