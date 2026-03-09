# AI-Assisted Development Workflow

How this repository is built and maintained using Cursor IDE, AI coding
agents, and the autoresearch loop.

## Philosophy

> A repository is code **plus instructions for AI**.

Every file in this repo serves two audiences: human developers who read the
code, and AI agents who operate on it.  Module-level architecture diagrams,
Google-style docstrings, and structured data files are all designed to give
agents enough context to modify, extend, and verify the codebase without
external documentation.

## Cursor Integration

### Rules (`.cursor/rules/`)

Cursor rules are markdown files that automatically load into every agent
session.  They encode project conventions:

| Rule | Purpose |
|------|---------|
| `01-cognitive-architecture.mdc` | Plan, execute, verify loop |
| `02-mermaid-visualization.mdc` | Auto-generate diagrams for complex systems |
| `03-git-workflow.mdc` | Conventional commits, PR creation |
| `04-reflection-pattern.mdc` | Self-critique after edits |
| `05-python-quality.mdc` | Type hints, docstrings, SOLID |
| `08-autoresearch-loop.mdc` | Never-stop iteration pattern |
| `10-daily-rules-evolution.mdc` | Rules evolve from observed patterns |

### Skills (`.cursor/skills/`)

Skills are reusable agent capabilities:

- **workspace-dev**: Guides agents across the monorepo (digital_bio,
  algorithm, Huggingface, CUDA projects).
- **github-network-optimizer**: Diagnoses and fixes slow GitHub access from
  mainland China / HK VPN.
- **monthly-skill-curator**: Scans for new community skills monthly.

## Development Loop

Every change follows the **autoresearch** pattern (from
[karpathy/autoresearch](https://github.com/karpathy/autoresearch)):

```
LOOP:
  1. Read state   -- understand current code and recent changes
  2. Hypothesize  -- propose one concrete improvement
  3. Implement    -- make the minimum necessary change
  4. Run          -- execute, test, measure
  5. Evaluate     -- did the metric improve?
       YES -> commit (advance the branch)
       NO  -> revert (return to last known good state)
  6. Log          -- record what was tried and the result
  7. GOTO 1
```

For this repository the metric is: **all 12 example scripts exit 0, all
docstrings present, all type hints complete, no linter errors**.

## Commit Workflow

Agents generate commits following the conventional format:

```
type: concise description

- detail 1
- detail 2
```

Types: `feat`, `fix`, `docs`, `refactor`, `chore`, `test`.

Good results are committed immediately.  Bad results are reverted with
`git reset`.  The commit log reads as a clean experiment history.

## Publishing Workflow

The `digital_bio/` folder is published to a standalone GitHub repository
using folder-scoped publishing:

1. A temporary repo is initialized with only `digital_bio/` contents.
2. Conventional commit messages are created for the publish history.
3. The repo is pushed to the chosen remote (e.g.
   `tianjingsteve123/digital-bio`).
4. Post-push verification confirms the remote matches local state.

This approach keeps the monorepo (`C:\coding`) private while sharing
`digital_bio/` publicly.

## How to Extend

When adding a new project, agents follow this checklist (encoded in the
Contributing section of README.md):

1. Clone upstream into `projects/`.
2. Create `environments/<name>_env.yml`.
3. Write `examples/<name>_example.py` with architecture diagram, docstrings,
   and stdlib demo fallback.
4. Add sample data to `data/<name>/` and update `data/README.md`.
5. Add a validator to `validate_projects.py`.
6. Update the README project tables.
7. Run `python run_all_examples.py --skip-envs` to verify.
8. Commit with `feat: add <name> example and environment`.
