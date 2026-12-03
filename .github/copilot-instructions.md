# NuroQuant: Copilot instructions

Before any task, read `docs/AGENTS.md`, `docs/CONTEXT.md` and `docs/PLAN.md`. They are the single source of truth. If a fact is not in them or in the code, say it is not in context. Never invent file names, columns or APIs.

## Hard rules
- The design is frozen (CONTEXT.md section 6). Any change needs a Decision Log entry first.
- Work on `dev` or a `feat/...` branch. Never push to `main` or tag without being told.
- Never touch `data/`, `.env`, `mlruns/`, `mlflow.db` or `results/labels/headline_sample_human.csv`.
- Do not change `models/cpcv.py`, `models/transform.py` or the seeds (42, 43, 44) without a logged trial.
- Never re-run `features/02_make_label_sample.py`.
- Core model runs need a clean git tree. Do not start one yourself: give the command and wait for the user.

## How to work
- One concern per commit, with a descriptive message (for example `models: add RF tuning grid`).
- Add or update a pytest test with every code change. Run `python -m pytest -q` and show the result.
- Give a short summary of what changed and why. Keep answers short and plain.
- At the end of a major change, update `docs/SESSIONS.md` and `docs/BACKLOG.md` (see Doc update protocol in `docs/AGENTS.md`).
