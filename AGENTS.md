# chandra

Chandra OCR 2 converts PDFs and images into Markdown, HTML and JSON layout chunks, through a vLLM
server or locally with Hugging Face transformers. Published to PyPI as `chandra-ocr`. User
documentation: [README.md](README.md) and [docs/](docs/).

## Layout

| Path | What it is |
| --- | --- |
| `chandra/` | The library: input loading (`input.py`), prompts (`prompts.py`), output parsing (`output.py`), settings (`settings.py`) |
| `chandra/model/` | Inference backends: vLLM client (`vllm.py`), transformers (`hf.py`), image sizing (`util.py`) |
| `chandra/scripts/` | The CLI entry points: `chandra` (`cli.py`), `chandra_vllm` (`vllm.py`), `chandra_app` (`viewer.py`), and the olmOCR-bench script |
| `chandra/skills/SKILL.md` | The agent skill shipped with the package |
| `tests/unit/` | CPU tests; the model is mocked, no GPU or network |
| `tests/integration/` | Runs the model with the `hf` backend; needs a GPU and downloads the weights |
| `MODEL_CARD.md` | Source of the Hugging Face model card |

## Setup and checks

```bash
uv sync --frozen --group dev                  # what CI installs
uv run pytest tests/unit                      # what CI runs on every PR
uv run pre-commit run --files <changed files> # ruff check --fix and ruff format
```

CI doesn't run ruff. Run pre-commit on the files you change only: on the whole repo it reformats
files you didn't touch.

GPU tests: `uv run pytest tests/unit tests/integration`. On pull requests they run only from
`gpu.yml`: automatically for a branch in this repo, and for a fork after a maintainer starts them.

## Rules

- Follow the [org guide](https://github.com/datalab-to/.github/blob/main/CONTRIBUTING.md). Write PR
  descriptions with the headings in the PR template.
- Title PRs as Conventional Commits, `<type>(<scope>): <description>`; the guide lists the types.
  Add a scope naming the part of the repo you changed, usually a package or top-level folder
  (`fix(cli): ...`); leave it out only when no single part fits. PRs are squash-merged, so the
  title becomes the commit message.
- Keep each PR to one change. Match the patterns and tests near the code you change, and don't
  reformat unrelated files.
- Run the smallest relevant checks first, and say in the PR which checks you didn't run and why.
- Don't bump the version or edit `CHANGELOG.md` unless a maintainer asks: merging a version bump
  publishes to PyPI. When asked, load the `release` skill.
- When you change a CLI flag, Python API or output format, update `chandra/skills/SKILL.md`, the
  README and `docs/cli.md` to match.
- Don't commit model weights, API keys, or sample documents you don't have the rights to share.
- `MODEL_CARD.md` is the source of the Hugging Face card. Edit it there, never on the Hub; a
  maintainer uploads it with the "Model card" workflow. When you change a tested version (a bound
  in `pyproject.toml`, the vLLM image in `chandra/scripts/vllm.py`), update the Tested versions
  tables in the README, `MODEL_CARD.md` and `docs/self-hosting.md` in the same PR.
- Take prompts, image sizes and sampling settings from the package's code, never from the Hub's
  generated "Use this model" snippets.
- When you change a prompt, image size, sampling setting or `chandra_vllm` server flag, update
  `docs/self-hosting.md` to match.

## Skills

Skills live in `.agents/skills/`; `.claude/skills` is a link to the same folder.

- `chandra`: how to use the package. A link to the `chandra/skills/` folder, the skill the package
  ships.
- `release`: bump the version and write the changelog section.
