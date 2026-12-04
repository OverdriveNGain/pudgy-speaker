REPO := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PY   := /usr/bin/python3
DEV_PY := $(if $(wildcard $(REPO)/.venv/bin/python),$(REPO)/.venv/bin/python,$(PY))
UNIT := pudgy-voice.service
LOOP_PID_CMD := ps -eo pid=,args= 2>/dev/null | awk '/[Pp]ython[^ ]* .*[p]udgy_voice\.py/ && !/(doctor|stats|help|observe)( |$$)/ {print $$1}'

.PHONY: help run restart check-api-key status logs observe chime stop test lint typecheck check doctor stats dev dev-mock install

help:           ## list Make targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

check-api-key:  ## verify TYPESAFE_API_KEY or OPENROUTER_API_KEY is configured for systemd
	@cd $(REPO) && $(DEV_PY) -m pudgy.jev --check-systemd $(UNIT)

run:            ## verify API key, stop prior runs, and restart the headless systemd loop
	@$(MAKE) --no-print-directory check-api-key
	@$(MAKE) --no-print-directory stop
	systemctl --user restart $(UNIT)
	@if ! systemctl --user is-active --quiet $(UNIT); then \
		echo "ERROR: $(UNIT) failed to stay active after restart." >&2; \
		systemctl --user --no-pager --lines=20 status $(UNIT) >&2 || true; \
		echo "ACTION REQUIRED: inspect startup errors with \`make logs\` or \`journalctl --user -u $(UNIT) -n 50 --no-pager\`." >&2; \
		exit 1; \
	fi
	@systemctl --user --no-pager --lines=0 status $(UNIT) | head -5

restart: run    ## alias for run

status:         ## unit state + live loop processes
	@if command -v systemctl >/dev/null 2>&1; then systemctl --user --no-pager status $(UNIT) || true; fi
	@echo "--- loop processes ---"
	@ps -eo pid=,args= 2>/dev/null | awk '/[Pp]ython[^ ]* .*[p]udgy_voice\.py/ && !/(doctor|stats|help|observe)( |$$)/' || true

logs:           ## follow the loop log
	tail -f $(REPO)/state/voice/listen.log

observe:        ## attach read-only live dashboard to a running headless service (SSH)
	cd $(REPO) && $(DEV_PY) pudgy_voice.py observe

dev: stop       ## stop prior runs and launch interactive dev dashboard (ARGS="--barge-in")
	cd $(REPO) && $(DEV_PY) pudgy_voice.py $(ARGS)

dev-mock: stop  ## stop prior runs and launch offline dev dashboard (--mock-agent)
	cd $(REPO) && $(DEV_PY) pudgy_voice.py --mock-agent $(ARGS)

chime:          ## regenerate + play all cached chimes (down, up, ack)
	$(DEV_PY) $(REPO)/pudgy_voice.py chime

stop:           ## stop the systemd service and any running pudgy loop process
	@if command -v systemctl >/dev/null 2>&1; then systemctl --user stop $(UNIT) 2>/dev/null || true; fi
	@pids=$$($(LOOP_PID_CMD)); \
	if [ -n "$$pids" ]; then \
		echo "Stopping existing pudgy loop process(es): $$pids"; \
		kill $$pids 2>/dev/null || true; \
		i=0; while [ $$i -lt 10 ]; do \
			still=$$($(LOOP_PID_CMD)); \
			[ -z "$$still" ] && break; \
			sleep 0.2; \
			i=$$((i + 1)); \
		done; \
		still=$$($(LOOP_PID_CMD)); \
		if [ -n "$$still" ]; then \
			echo "Force killing remaining pudgy loop process(es): $$still"; \
			kill -9 $$still 2>/dev/null || true; \
		fi; \
	fi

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
