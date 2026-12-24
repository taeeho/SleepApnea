.PHONY: setup test check

setup:
	git config core.hooksPath .githooks
	cd training && uv sync --inexact

test:
	cd training && uv run pytest

check:
	cd training && uv lock --check && uv run ruff check . && uv run ruff format --check .
	$(MAKE) test
