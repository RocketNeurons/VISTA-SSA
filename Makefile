# make setup | smoke | models | tables | figures        (TORCH=cpu: CPU-only PyTorch, enough to evaluate)
PY := .venv/bin/python
TORCH ?= cu126
MODELS := https://github.com/RocketNeurons/VISTA-SSA/releases/download/v2.0/vista-models-2.0.tar

setup:
	python3.12 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/$(TORCH)
	$(PY) scripts/fetch_build_dependencies.py
	$(PY) -m pip install -e '.[plots]'
ifneq ($(TORCH),cpu)
	# training only: PufferLib's PPO kernel must be compiled against the installed torch
	$(PY) -m pip install --force-reinstall --no-deps --no-build-isolation --no-cache-dir pufferlib==3.0.0
endif

smoke:
	$(PY) tests/smoke.py

models:
	mkdir -p models
	curl -L --fail -o models/vista-models.tar $(MODELS)
	tar -xf models/vista-models.tar -C models && rm models/vista-models.tar
	cd models && sha256sum -c --quiet SHA256SUMS

tables:
	$(PY) tools/tables.py
	$(PY) tools/settings_table.py --params

figures:
	SOURCE_DATE_EPOCH=0 $(PY) tools/figures.py

.PHONY: setup smoke models tables figures
