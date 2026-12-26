# Copyright 2025 KU Leuven.
# Not released under license. All rights reserved.
#
# Author: Robin Geens <robin.geens@esat.kuleuven.be>

CFG_OVERRIDE ?= cfg/snax_simbacore_cluster.hjson
# Path to the snitch_cluster directory (four levels up from this data dir)
CLUSTER_DIR := $(abspath $(CURR_DIR)/../../../../)

DATAGEN_PY ?= $(DATA_DIR)/datagen.py
DATAGEN_DEPS ?= $(CURR_DIR)/../../main/data/datagen_base.py
DATAGEN_DEPS += $(CURR_DIR)/../../main/data/datagen_cli.py
DATA_H     ?= $(DATA_DIR)/data.h

# Read desired workload parameters from a local params file (input).
# The PARAMS_IN env var overrides the path (batch_run points it at a generated
# temp file so it never edits the tracked params_in.hjson in place).
WORKLOAD_PARAMS := $(or $(PARAMS_IN),$(CURR_DIR)/params_in.hjson)

.PHONY: clean-data clean

clean-data:
	rm -f $(DATA_H) $(EXTRA_CLEAN)

clean: clean-data


CHISEL_SSM := $(shell bender path chisel-ssm 2>/dev/null)
ifneq ($(CHISEL_SSM),)

DATA_CFG     ?= $(CHISEL_SSM)/generated/data/$(APP_NAME)/params.hjson
SBT_GEN_DIR  := $(CHISEL_SSM)/generated/data/$(APP_NAME)

# Build generator args from all top-level key:value pairs (key=value)
GENERATOR_ARGS := $(strip $(shell grep -E '^[[:space:]]*("[^"]+"|[A-Za-z0-9_]+)[[:space:]]*:' $(WORKLOAD_PARAMS) | sed -e 's://.*$$::' -e 's/[",{}]//g' -e 's/^[[:space:]]*//;s/[[:space:]]*$$//' -e 's/[[:space:]]*:[[:space:]]*/=/' | tr '\n' ' '))
GENERATOR_ARGS += name=$(APP_NAME)

# Only use data-shape args for the cache key
DATAGEN_CACHE_DIR := $(CLUSTER_DIR)/.datagen_cache/$(APP_NAME)
CACHE_ARGS        := $(filter-out nb_tiles% nb_l_tiles% nb_slots% nb_dt_tiles% nb_dt_slots% safe_to_start% bc_swizzle% out_proj% nb_in% force% name=%,$(GENERATOR_ARGS))

.PHONY: clean-cache cache-seed

clean-cache:
	rm -rf $(DATAGEN_CACHE_DIR)

cache-seed:
	@if [ ! -d "$(SBT_GEN_DIR)" ]; then \
		echo "No sbt output for $(APP_NAME)"; exit 0; \
	fi
	@CACHE_KEY=$$(echo "$(CACHE_ARGS)" | md5sum | cut -d' ' -f1); \
	mkdir -p "$(DATAGEN_CACHE_DIR)"; \
	tar cf "$(DATAGEN_CACHE_DIR)/$$CACHE_KEY.tar" -C "$(SBT_GEN_DIR)" .; \
	printf '%s' "$(CACHE_ARGS)" > "$(DATAGEN_CACHE_DIR)/$$CACHE_KEY.args"; \
	echo "[DATAGEN CACHE] Seeded $(APP_NAME) → $$CACHE_KEY"

# Step 1: ensure sbt golden data exists (from cache or fresh run).
# Step 2: always run Python datagen to produce data.h (fast, encodes nb_tiles).
#
# The whole block is serialized with flock on a per-app lockfile. SBT_GEN_DIR is a single
# dir shared by every build of this app, so without the lock a concurrent build (e.g. the
# batch runner launching the same app at a different seqLen) would rm -rf / sbt / tar-extract
# into SBT_GEN_DIR mid-flight — tarring a mixed dir and reading the wrong params.hjson into
# data.h. That poisons the cache (tar keyed for one seqLen holding another's params) and makes
# main.c compile with mismatched buffer sizes → TCDM overflow. The sanity check then refuses
# any params.hjson whose seqLen/dModel disagree with the requested params, turning a silent
# corruption into a loud build failure.
# sbt runs with -batch and closed stdin: a failed project load then fails the build instead
# of spinning forever on the interactive "(r)etry?" prompt while holding the flock.
$(DATA_H): $(WORKLOAD_PARAMS) $(DATAGEN_PY) $(DATAGEN_DEPS)
	@set -e; \
	mkdir -p "$(DATAGEN_CACHE_DIR)"; \
	exec 9>"$(DATAGEN_CACHE_DIR)/.datagen.lock"; flock 9; \
	CACHE_KEY=$$(echo "$(CACHE_ARGS)" | md5sum | cut -d' ' -f1); \
	CACHED="$(DATAGEN_CACHE_DIR)/$$CACHE_KEY.tar"; \
	ARGS_FILE="$(DATAGEN_CACHE_DIR)/$$CACHE_KEY.args"; \
	if [ -f "$$CACHED" ] && [ "$$(cat "$$ARGS_FILE" 2>/dev/null)" = "$(CACHE_ARGS)" ]; then \
		echo "[DATAGEN CACHE] Hit ($(APP_NAME)) — restoring sbt output"; \
		rm -rf "$(SBT_GEN_DIR)"; mkdir -p "$(SBT_GEN_DIR)"; \
		tar xf "$$CACHED" --no-same-owner -C "$(SBT_GEN_DIR)"; \
	else \
		[ -f "$$CACHED" ] && echo "[DATAGEN CACHE] Stale/mismatched entry for $$CACHE_KEY — ignoring"; \
		echo "[DATAGEN CACHE] Miss ($(APP_NAME)) — running sbt"; \
		echo "  Scala $(GENERATOR_CLASS) $(GENERATOR_ARGS)"; \
		rm -rf "$(SBT_GEN_DIR)"; \
		( cd $(CHISEL_SSM) && sbt -batch "test:runMain $(GENERATOR_CLASS) $(GENERATOR_ARGS)" < /dev/null ); \
		if [ ! -f "$(DATA_CFG)" ]; then \
			echo "[DATAGEN CACHE] ERROR: sbt produced no $(DATA_CFG) for $(APP_NAME) — check params_in.hjson" >&2; \
			exit 1; \
		fi; \
		mkdir -p "$(DATAGEN_CACHE_DIR)"; \
		tar cf "$$CACHED" -C "$(SBT_GEN_DIR)" .; \
		printf '%s' "$(CACHE_ARGS)" > "$$ARGS_FILE"; \
		echo "[DATAGEN CACHE] Stored $(APP_NAME) → $$CACHE_KEY"; \
	fi; \
	for kv in $$(echo "$(CACHE_ARGS)" | tr ' ' '\n' | grep -E '^(seqLen|dModel)='); do \
		k=$${kv%%=*}; v=$${kv#*=}; \
		got=$$(grep -E "^[[:space:]]*$$k[[:space:]]*:" "$(DATA_CFG)" | head -1 | sed -e 's/.*://' -e 's/[^0-9]//g'); \
		if [ "$$got" != "$$v" ]; then \
			echo "[DATAGEN CACHE] ERROR: $(APP_NAME) golden $$k=$$got but params_in.hjson wants $$k=$$v (poisoned cache?). Remove $$CACHED and rebuild." >&2; \
			exit 1; \
		fi; \
	done; \
	echo "Generating data.h from $(DATA_CFG)"; \
	$(DATAGEN_PY) --swcfg $(DATA_CFG) > $@

endif
