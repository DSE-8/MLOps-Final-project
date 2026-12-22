# We use Bash for complex commands and consistency
SHELL := /bin/bash
# We ensure that ~/.local/bin (where uv can be installed) is in the PATH
PATH := $(HOME)/.local/bin:$(PATH)

# Local port of the API (can be overridden: make run-api PORT=9000)
IMAGE ?= mlops-final-project
PORT ?= 8000
# Source folders checked by black and pylint
SRC := mylib api gui

# Specify targets that are orders, not files, so that it executes them if someone creates a file/folder with the same name
.PHONY: install format format-check lint test run-api run-gui docker-build docker-run docker-tag docker-push docker-upload run-train run-select create-model refactor all

# Installs uv (if needed) and the dependencies, failing if uv.lock is out of date
install:
	@if ! command -v uv &> /dev/null; then \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
	fi
	uv sync --locked --all-groups

# Formats the code (locally)
format:
	uv run black $(SRC) tests

# Checks the format without modifying files (CI): fails if black would change something
format-check:
	uv run black --check --diff $(SRC) tests

lint:
	uv run pylint --recursive=y $(SRC)

test:
	uv run python -m pytest tests -vv --cov=mylib --cov=api \
		--cov-report=term-missing --cov-fail-under=90

# Runs the API locally with auto-reload: http://localhost:8000/docs
run-api:
	uv run uvicorn api.api:app --reload --port $(PORT)

# Runs the Gradio GUI locally against the local API (start it first with make run-api):
# http://localhost:7860
run-gui:
	API_URL=http://localhost:$(PORT) uv run python gui/app.py

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p $(PORT):8000 $(IMAGE)

docker-tag: docker-build
	docker tag $(IMAGE) $(DHU)/$(IMAGE):latest

docker-push:
	docker push $(DHU)/$(IMAGE):latest

docker-upload: docker-build docker-tag docker-push

run-train:
	uv run python -m mylib.train_optuna

run-select:
	uv run python -m mylib.select_and_export

create-model: run-train run-select

refactor: format lint

space:
	du -ah --max-depth=1 | sort -h

clean_enviroment:
	rm -rf .venv

clean_data:
#	rm -rf data

clean_cache:
	find . -type d -name "__pycache__" -exec rm -rf {} +

run-jupyter: install
	uv run --with jupyterlab jupyter lab

clean: clean_enviroment clean_data clean_cache

all: install format-check lint test
