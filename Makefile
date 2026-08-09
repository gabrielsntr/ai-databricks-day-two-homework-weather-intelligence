.PHONY: up down install dev sync embed search benchmark test test-integration lint fmt submission

VENV_BIN := .venv/bin
SUBMISSION_ZIP := weather-intelligence-submission.zip

up:
	docker compose up -d

down:
	docker compose down

install:
	python3 -m venv .venv
	$(VENV_BIN)/pip install --upgrade pip
	$(VENV_BIN)/pip install -r requirements.txt -r requirements-dev.txt

dev:
	$(VENV_BIN)/uvicorn app:app --reload --host 0.0.0.0 --port 8000

sync:
	$(VENV_BIN)/python -c "import json, urllib.request; \
	req = urllib.request.Request('http://localhost:8000/weather/sync', data=b'{}', headers={'Content-Type': 'application/json'}, method='POST'); \
	print(json.dumps(json.load(urllib.request.urlopen(req)), indent=2))"

embed:
	$(VENV_BIN)/python ingest_weather_embeddings.py

search:
	$(VENV_BIN)/python -c "import json, urllib.request; \
	req = urllib.request.Request('http://localhost:8000/weather/search', data=json.dumps({'query': 'flash flood risk this weekend'}).encode(), headers={'Content-Type': 'application/json'}, method='POST'); \
	print(json.dumps(json.load(urllib.request.urlopen(req)), indent=2))"

benchmark:
	$(VENV_BIN)/python scripts/benchmark_index.py

test:
	$(VENV_BIN)/pytest -m "not integration"

test-integration:
	$(VENV_BIN)/pytest

lint:
	$(VENV_BIN)/ruff check .

fmt:
	$(VENV_BIN)/ruff format .

# Zips up the project source for submission. Fails loudly rather than
# silently including secrets: aborts before zipping if a real .env exists
# anywhere in the tree, and again after zipping if one somehow ended up
# in the archive.
submission:
	@if find . -name ".env" -not -path "./.venv/*" -not -path "./.git/*" | grep -q .; then \
		echo "ERROR: found a .env file - refusing to build $(SUBMISSION_ZIP) (would leak secrets). Remove or move it, then retry."; \
		exit 1; \
	fi
	rm -f $(SUBMISSION_ZIP)
	zip -rq $(SUBMISSION_ZIP) . \
		-x ".venv/*" \
		-x ".git/*" \
		-x "*__pycache__*" \
		-x "*.pyc" \
		-x ".pytest_cache/*" -x "*/.pytest_cache/*" \
		-x ".ruff_cache/*" -x "*/.ruff_cache/*" \
		-x ".mypy_cache/*" -x "*/.mypy_cache/*" \
		-x ".env" \
		-x "$(SUBMISSION_ZIP)"
	@if unzip -l $(SUBMISSION_ZIP) | awk '{print $$4}' | grep -qE '(^|/)\.env$$'; then \
		echo "ERROR: .env leaked into $(SUBMISSION_ZIP) - deleting it. Do not submit."; \
		rm -f $(SUBMISSION_ZIP); \
		exit 1; \
	fi
	@echo "Built $(SUBMISSION_ZIP)"
