PY ?= python

.PHONY: help install up down config ingest ingest-sparse load frontend run dev test

help:
	@echo "make install       Python + frontend dependencies"
	@echo "make up            start Neo4j (Docker)"
	@echo "make config        create config.yaml from the example"
	@echo "make load          load the prebuilt graph snapshot into Neo4j"
	@echo "make ingest        scrape + LLM extraction + load (uses your API key)"
	@echo "make ingest-sparse scrape + load without LLM extraction"
	@echo "make frontend      build the React app"
	@echo "make run           start the web app on http://127.0.0.1:8000"
	@echo "make dev           Vite dev server with hot reload (run 'make run' too)"
	@echo "make test          offline unit tests"

install:
	$(PY) -m pip install -r requirements.txt
	cd frontend && npm install

up:
	docker compose up -d

down:
	docker compose down

config:
	@test -f config.yaml && echo "config.yaml already exists" || (cp config.example.yaml config.yaml && echo "created config.yaml: add your API key")

load:
	$(PY) -m graphrag_demo.ingest load

ingest:
	$(PY) -m graphrag_demo.ingest all

ingest-sparse:
	$(PY) -m graphrag_demo.ingest all --no-llm

frontend:
	cd frontend && npm run build

run:
	$(PY) -m graphrag_demo

dev:
	cd frontend && npm run dev

test:
	$(PY) -m pytest -q tests
