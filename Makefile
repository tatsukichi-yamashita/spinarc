CXX ?= g++
CC  ?= gcc
PYTHON ?= python3
EMXX ?= $(shell command -v em++ 2>/dev/null || echo $(HOME)/.local/emsdk/upstream/emscripten/em++)
NODE ?= $(shell command -v node 2>/dev/null || echo $(HOME)/.local/bin/node)
CXXFLAGS ?= -std=c++17 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -Iinclude -pthread

.PHONY: all shared test test-multi-isa test-python bench examples wasm pages pages-check clean

all: shared

wasm: docs/wasm/spinarc.js

docs/wasm/spinarc.js: src/wasm_api.cpp include/spinarc/*.h* Makefile
	@mkdir -p docs/wasm
	$(EMXX) -O3 -g0 -fno-rtti -std=c++17 -msimd128 -flto -Wall -Wextra -Werror -ffp-contract=off \
	  -ffile-prefix-map=$(CURDIR)=. -ffile-prefix-map=$(HOME)=. \
	  -Iinclude src/wasm_api.cpp -o docs/wasm/spinarc.js \
	  -sMODULARIZE=1 -sEXPORT_NAME=SpinarcWasm -sENVIRONMENT=web,node \
	  -sSTACK_SIZE=4194304 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=33554432 -sMAXIMUM_MEMORY=268435456 -sFILESYSTEM=0 \
	  -sEXPORTED_RUNTIME_METHODS='["UTF8ToString","stringToUTF8","lengthBytesUTF8","HEAPU8"]' \
	  -sEXPORTED_FUNCTIONS='["_malloc","_free","_spn_wasm_version","_spn_wasm_last_error","_spn_wasm_table_from_bytes","_spn_wasm_table_destroy","_spn_wasm_table_info_json","_spn_wasm_router_create","_spn_wasm_router_destroy","_spn_wasm_router_register_batch_json","_spn_wasm_router_learn_json","_spn_wasm_router_unlearn_json","_spn_wasm_router_compact_json","_spn_wasm_router_set_lexical_shadow","_spn_wasm_router_set_scope_gate","_spn_wasm_router_calibrate","_spn_wasm_router_calibrate_heldout_tsv","_spn_wasm_router_seed_risk_audit","_spn_wasm_router_route_json"]'

pages: docs/artifacts/spinarc_v1_4teacher_fusion.spnx.gz

docs/artifacts/spinarc_v1_4teacher_fusion.spnx.gz: artifacts/spinarc_v1_4teacher_fusion.spnx
	@mkdir -p docs/artifacts
	gzip -9 -n -c artifacts/spinarc_v1_4teacher_fusion.spnx > docs/artifacts/spinarc_v1_4teacher_fusion.spnx.gz

pages-check: pages
	$(NODE) --check docs/data/scenarios.js
	$(NODE) --check docs/app.js
	$(NODE) tests/test_wasm_pages.mjs

shared: build/libspinarc.so

build/libspinarc.so: src/c_api.cpp include/spinarc/*.h*
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -DSPN_BUILDING_DLL -shared -fPIC src/c_api.cpp -o build/libspinarc.so

test: shared
	$(CXX) -std=c++17 -O2 -march=native -ffp-contract=off -Wall -Wextra -Werror -UNDEBUG -Iinclude -pthread tests/test_spinarc.cpp -o build/test_spinarc
	./build/test_spinarc
	$(CXX) $(CXXFLAGS) -UNDEBUG tests/test_causal_and_dualgate.cpp -o build/test_causal_and_dualgate
	./build/test_causal_and_dualgate

test-multi-isa:
	bash tests/run_tests.sh /tmp/spinarc_oss_tests scalar sse_baseline avx2_O3 avx512_native c11_header

test-python: shared
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -B tests/test_python_and_builder.py

bench:
	@mkdir -p build
	$(CXX) $(CXXFLAGS) benchmarks/bench_spinarc.cpp -o build/bench_spinarc
	./build/bench_spinarc

examples: shared
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -UNDEBUG examples/quickstart_cpp.cpp -o build/quickstart_cpp
	./build/quickstart_cpp
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -B examples/quickstart_python.py

clean:
	rm -rf build dist *.egg-info spinarc/_lib spinarc/_data docs/artifacts spinarc/__pycache__ tests/__pycache__ tools/__pycache__
