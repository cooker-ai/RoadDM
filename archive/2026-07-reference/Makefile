.PHONY: install test smoke plan package

install:
	pip install -e ".[dev]"

test:
	pytest -q

smoke:
	python roaddm_train.py --config configs/decoder.yaml --smoke-test --steps 2

plan:
	python roaddm_generate.py --request "a broken cone in the lane" --category traffic_cones --resolution 768 --plan-only

package:
	python scripts/package_repository.py
