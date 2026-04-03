.PHONY: run nanobot browser

install:
	uv sync --upgrade-package humanize-chat

run:
	uv run main.py