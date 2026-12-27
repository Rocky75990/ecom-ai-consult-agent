PY ?= python

.PHONY: install test eval eval-llm cli web-install web-build web-dev run docker-up fmt-check

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) tests/run_tests.py

pytest:
	$(PY) -m pytest tests -q

# 离线基线评测（纯 BM25 + MockLLM + 关键词判官，无 API Key 可跑）
eval:
	$(PY) eval/run.py --judge keyword --mock

# 全量双判官评测（需 .env 配置 DeepSeek key；mock 生成省成本）
eval-llm:
	$(PY) eval/run.py --judge both --mock

cli:
	$(PY) cli.py --mock

web-install:
	cd web && npm install

web-build:
	cd web && npm run build

web-dev:
	cd web && npm run dev

run:
	$(PY) -m uvicorn app:app --host 0.0.0.0 --port 8000

docker-up:
	docker compose up --build
