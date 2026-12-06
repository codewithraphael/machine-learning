.PHONY: install data train evaluate api test lint format
install:
	pip install -r requirements.txt

data:
	python -m scripts.generate_sample_data

train:
	python -m src.models.train

evaluate:
	python -m src.models.evaluate

api:
	uvicorn src.api.main:app --reload

test:
	pytest -q

lint:
	ruff check src tests scripts

format:
	ruff format src tests scripts
