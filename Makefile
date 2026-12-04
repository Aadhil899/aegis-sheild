.PHONY: install run test test-js check
install:
	python -m pip install -r requirements.txt -r requirements-dev.txt
run:
	python -m aegis.server
test:
	pytest -m "not slow"
test-js:
	node --test tests/js/ui.test.mjs
check: test test-js
