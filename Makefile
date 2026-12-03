REPO := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PY   := /usr/bin/python3
DEV_PY := $(if $(wildcard $(REPO)/.venv/bin/python),$(REPO)/.venv/bin/python,$(PY))
UNIT := pudgy-voice.service

.PHONY: help run restart status logs chime stop test lint typecheck check doctor stats dev dev-mock install

help:           ## list Make targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

run:            ## start/restart the headless loop (through systemd)
	systemctl --user restart $(UNIT)
	systemctl --user --no-pager --lines=0 status $(UNIT) | head -5

restart: run    ## alias for run

status:         ## unit state + loop process count
	systemctl --user --no-pager status $(UNIT) || true
	@echo "--- loop processes (want exactly 1) ---"
	@pgrep -af "^$(PY) .*pudgy_voice.py run" || echo "none"

logs:           ## follow the loop log
	tail -f $(REPO)/state/voice/listen.log

dev:            ## interactive dev dashboard (local; optional ARGS="--barge-in")
	cd $(REPO) && $(DEV_PY) pudgy_voice.py $(ARGS)

dev-mock:       ## interactive dev dashboard with canned agent replies (offline Mac dev)
	cd $(REPO) && $(DEV_PY) pudgy_voice.py --mock-agent $(ARGS)

chime:          ## regenerate + play all cached chimes (down, up, ack)
	$(DEV_PY) $(REPO)/pudgy_voice.py chime

stop:           ## stop the systemd service
	systemctl --user stop $(UNIT)

test:           ## hermetic unit tests (no mic, no audio)
	cd $(REPO) && $(DEV_PY) -m pytest

lint:           ## ruff lint check
	cd $(REPO) && $(DEV_PY) -m ruff check pudgy pudgy_voice.py tests

typecheck:      ## strict mypy type check
	cd $(REPO) && $(DEV_PY) -m mypy pudgy pudgy_voice.py tests

check: lint typecheck test ## run lint, strict typecheck, and unit tests

doctor:         ## preflight check of binaries, models, and audio device
	cd $(REPO) && $(DEV_PY) pudgy_voice.py doctor

stats:          ## summarize wake/latency/rejection metrics from listen.log
	cd $(REPO) && $(DEV_PY) pudgy_voice.py stats

install:        ## install/refresh the systemd user unit from deploy/
	cp deploy/pudgy-voice.service ~/.config/systemd/user/pudgy-voice.service
	systemctl --user daemon-reload
