# Environment Setup

## Install `uv`

```bash
# macOS / Linux (curl installer)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Homebrew
brew install uv

# apt (Debian/Ubuntu via pip fallback)
pip install uv

# Arch
pacman -S uv
```

## Create the environment

```bash
uv sync
```

This creates `.venv/` and installs all pinned dependencies from `uv.lock`.

## Launch notebooks

```bash
uv run jupyter lab notebooks/
```

## Read-only install (CI)

```bash
uv sync --frozen
```

## Notes

- `.venv/` is git-ignored; never commit it.
- `uv.lock` **is** committed — it pins exact versions for reproducibility.
- Python ≥ 3.10 required.
