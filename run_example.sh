#!/usr/bin/env bash
set -euo pipefail

command -v matlab >/dev/null 2>&1 || { echo "MATLAB was not found on PATH." >&2; exit 127; }

repository_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PSOGMBP_REPOSITORY_ROOT="$repository_root" matlab -batch "cd(getenv('PSOGMBP_REPOSITORY_ROOT')); results = runtests('tests'); assert(all([results.Passed])); run('examples/run_excavation_example.m');"
