set shell := ["bash", "-c"]

# List available commands
default:
  @just --list

# Install dependencies into .venv (Python version comes from .python-version)
install:
	uv sync --frozen

# Run unit tests
test *args="":
	uv run pytest {{args}}

# Run the demo script
demo:
	uv run python examples/demo.py

# Lint and format check
lint:
	uv run ruff check .
	uv run ruff format --check .
