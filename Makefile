PG_URL ?= postgresql://dispatch:dispatch@localhost:5433/dispatch
TENDER ?= tests/fixtures/emails/tender_starred_anon.txt

.PHONY: install fmt lint typecheck test test-postgres test-live check \
        db-up db-down spike-offline spike-live worker worker-offline eval clean-data

install:            ## dependencies, including dev tools
	uv sync

fmt:                ## format and auto-fix
	uv run ruff format src tests
	uv run ruff check --fix src tests

lint:
	uv run ruff format --check src tests
	uv run ruff check src tests

typecheck:
	uv run mypy

test:               ## offline: no network, no API key
	uv run pytest -q

test-postgres: db-up  ## + checkpointer restart test against Postgres
	DISPATCH_TEST_POSTGRES_URL=$(PG_URL) uv run pytest -q -m 'postgres'

test-live:          ## real models, costs money: Claude (ANTHROPIC_API_KEY) and/or DISPATCH_TEST_MODEL=alibaba:qwen-plus
	uv run pytest -q -m live

check: lint typecheck test

db-up:
	docker compose up -d --wait postgres

db-down:
	docker compose down

RUNTIME ?= langchain

spike-offline:      ## spike without API calls (RUNTIME=langchain|anthropic); continue with `dispatch-spike resume`
	uv run dispatch-spike --runtime $(RUNTIME) run $(TENDER) --offline

spike-live:         ## spike on the models from the tenant config (RUNTIME=anthropic needs ANTHROPIC_API_KEY)
	uv run dispatch-spike --runtime $(RUNTIME) run $(TENDER)

worker:             ## the service: mail → loads → Telegram (config/tenant.yaml, .env)
	uv run dispatch-spike worker

worker-offline:     ## one mail pass with scripted models
	uv run dispatch-spike worker --once --offline

eval:               ## golden-set accuracy on the tenant's models (paid calls)
	uv run dispatch-spike eval extraction
	uv run dispatch-spike eval intake

clean-data:         ## drop local demo data and checkpoints (data/*.sqlite)
	rm -f data/*.sqlite
