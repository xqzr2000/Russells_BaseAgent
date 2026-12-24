.PHONY: setup knowledge colab-setup colab-login colab-check dev start stop dev-log server web test typecheck check build serve clean sandbox-images test-docker eval-card dabstep-data lesson-data eval-dabstep dabstep-check dabstep-scores dabstep-run dabstep-regress dabstep-traj spider-split spider-lock spider-check spider-run spider-traj spider-health spider-compare spider-bundle spider-round

setup:            ## install Python (uv) and UI (npm) dependencies
	uv sync
	cd web && npm ci

knowledge:        ## pull the latest merged skills into knowledge/ (new chats use them; commit the moved pointer)
	git submodule update --init --remote knowledge
	@echo "knowledge/ is at $$(git -C knowledge log --oneline -1)"

colab-setup:      ## install the isolated Google Colab CLI for T4 notebook runs
	uv tool install google-colab-cli==0.8.0

COLAB_SCOPES = openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

colab-login:      ## sign in to Google once for Colab T4 runs (kept across rebuilds)
	gcloud auth application-default login --no-launch-browser --scopes=$(COLAB_SCOPES)
	colab --auth adc usage

colab-check:      ## confirm the Colab CLI can use your Google sign-in
	colab --auth adc usage

dev:              ## agent server + chat room with hot reload in this terminal; open port 5173
	bash scripts/dev.sh

start:            ## the same, in the background (the dev container does this on every start/resume)
	bash scripts/background.sh start

stop:             ## stop the background chat room
	bash scripts/background.sh stop

dev-log:          ## follow the background chat room's log
	@touch runs/dev-server.log 2>/dev/null || (mkdir -p runs && touch runs/dev-server.log)
	tail -n 50 -f runs/dev-server.log

server:           ## agent server only (port 8000, auto-reload)
	uv run uvicorn baseagent.server.app:app --host 0.0.0.0 --port 8000 --reload --reload-dir src --reload-dir skills

web:              ## chat room only (port 5173)
	cd web && npm run dev

test:             ## Python tests (offline, no API calls)
	uv run pytest -q

eval-card:        ## grade the newest card-CNN Colab run (or NOTEBOOK=workspace/<chat>/outputs/baseagent-*/analysis.ipynb)
	uv run python evals/card_cnn/grader.py $(NOTEBOOK)

# DABStep (eval case 2). huggingface-hub is added for these commands only (--with).
DABSTEP = uv run --with "huggingface-hub>=0.36" python evals/dabstep/dabstep.py

dabstep-data:     ## download DABStep tasks + context files into data/dabstep/ at the pinned revision
	$(DABSTEP) data

eval-dabstep:     ## score an answers file on the 10 dev tasks: make eval-dabstep ANSWERS=path.jsonl
	$(DABSTEP) grade $(ANSWERS)

dabstep-run:      ## run the analyst over DABStep: SPLIT=dev|default TAG=v1 [TASKS=5,49 CAP=5 WORKERS=3] or RUN=<folder> to continue
	uv run python evals/dabstep/run.py $(if $(RUN),--run $(RUN),--split $(or $(SPLIT),dev) --tag $(or $(TAG),v1) $(if $(TASKS),--tasks $(TASKS))) $(if $(CAP),--cap $(CAP)) $(if $(WORKERS),--workers $(WORKERS))

dabstep-regress:  ## rerun questions an earlier submission got right and compare: make dabstep-regress SCORES=<task_scores.jsonl> [N=40 | TASKS=1273,1274]
	uv run python evals/dabstep/run.py --split default --tag $(or $(TAG),regress) --tasks $(or $(TASKS),$$(uv run python evals/dabstep/dabstep.py sample $(SCORES) --n $(or $(N),40))) $(if $(CAP),--cap $(CAP)) && \
	uv run python evals/dabstep/dabstep.py regress $(SCORES) $$(ls -td runs/dabstep/$(or $(TAG),regress)-default-*/ | head -1)answers.jsonl

dabstep-traj:     ## what the analyst did, step by step: make dabstep-traj RUNS="runs/dabstep/<a> runs/dabstep/<b>" [SCORES="<a scores> <b scores>"]
	uv run python evals/dabstep/traj.py $(RUNS) $(if $(SCORES),--scores $(SCORES)) --out $(lastword $(RUNS))/trajectories.md

OUR_DABSTEP = Jack-v1 Jack-v2 Jack-v3 Jack-v4 Jack-v4r Jack-v5 Jack-v5r

lesson-data:      ## for the chat room's data-analyst lessons: DABStep, and our own scored runs to check answers against
	$(DABSTEP) data
	@for a in $(OUR_DABSTEP); do $(DABSTEP) scores --organisation xqzr2000 --agent $$a || exit 1; done

dabstep-check:    ## check an answers file before submitting: make dabstep-check ANSWERS=path.jsonl
	$(DABSTEP) check $(ANSWERS)

dabstep-scores:   ## our submission's per-task results: make dabstep-scores ORG=... AGENT=...
	$(DABSTEP) scores --organisation "$(ORG)" --agent "$(AGENT)"

SPIDER = uv run python evals/spider/spider.py

spider-split:     ## Spider: the fixed dev / held-out split by database (already committed; never regenerated)
	$(SPIDER) split

spider-lock:      ## Spider: record the data's SHA-256 after unzipping the SQLite files: make spider-lock [ZIP=path/to/zip]
	$(SPIDER) lock $(if $(ZIP),--zip $(ZIP))

spider-check:     ## Spider: check the data on disk against evals/spider/data.lock.json
	$(SPIDER) check

spider-run:       ## run the analyst (SQL tools) over Spider and score it: SPLIT=dev|held_out TAG=v1 [MODEL=gpt-6.2-sol MCP=1 TASKS=local001,... CAP=5 WORKERS=3] or RUN=<folder> to continue
	uv run python evals/spider/run.py $(if $(RUN),--run $(RUN),--split $(or $(SPLIT),dev) --tag $(or $(TAG),v1) $(if $(MODEL),--model $(MODEL)) $(if $(filter 1,$(MCP)),--mcp) $(if $(TASKS),--tasks $(TASKS))) $(if $(CAP),--cap $(CAP)) $(if $(WORKERS),--workers $(WORKERS))

spider-round:     ## a dev round: checks, 4 dev runs (TAG=v2 -> v2a..v2d), report, bundle pushed for review [MODEL=... MCP=1 PUSH=0]
	@test -n "$(TAG)" || { echo "Give the round: make spider-round TAG=v2"; exit 2; }
	uv run python evals/spider/rounds.py check
	@for r in a b c d; do \
	  $(MAKE) --no-print-directory spider-run SPLIT=dev TAG=$(TAG)$$r $(if $(MODEL),MODEL=$(MODEL)) $(if $(MCP),MCP=$(MCP)) || exit 1; \
	done
	$(MAKE) --no-print-directory spider-bundle TAG=$(TAG) $(if $(PUSH),PUSH=$(PUSH))

spider-health:    ## did our own tools work? all logs of a round: ROUND=v4 [SPLIT=held_out PARTIAL=1]
	uv run python evals/spider/health.py $(ROUND) $(if $(filter held_out,$(SPLIT)),--held-out) $(if $(filter 1,$(PARTIAL)),--partial)

spider-traj:      ## a round's trajectory report: ROUND=v1 or RUNS="runs/spider/<a> runs/spider/<b>" [OUT=file.md SPLIT=held_out, once spent]
	uv run python evals/spider/trajectories.py $(if $(ROUND),--round $(ROUND) $(if $(filter held_out,$(SPLIT)),--held-out),$(RUNS)) --out $(or $(OUT),runs/spider/trajectories-$(or $(ROUND),runs).md)

spider-compare:   ## round against round, question by question, with the noise threshold: A=v1 B=v2 [SPLIT=held_out]
	uv run python evals/spider/rounds.py compare $(A) $(B) $(if $(filter held_out,$(SPLIT)),--held-out)

spider-bundle:    ## copy a round into ../jack-knows-it-all (eval-runs/spider/<TAG>) on a branch and push it: TAG=v1 [REPO=... PUSH=0 SPLIT=held_out PARTIAL=1]
	uv run python evals/spider/rounds.py bundle $(TAG) $(if $(filter held_out,$(SPLIT)),--held-out) $(if $(filter 1,$(PARTIAL)),--partial) $(if $(REPO),--repo $(REPO)) $(if $(filter 0,$(PUSH)),--no-push)

sandbox-images:   ## build the code runner's image (needs Docker)
	docker build -t baseagent-runner:1 docker/runner

test-docker:      ## the code runner in real containers (after make sandbox-images)
	uv run pytest -q -m docker tests/sandbox

typecheck:        ## TypeScript type check for the UI
	cd web && npm run typecheck

check: test typecheck

build:            ## build the UI into web/dist
	cd web && npm run build

serve: build      ## one port: the server also serves the built UI on 8000
	uv run baseagent-server

clean:
	rm -rf web/dist .pytest_cache
