#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"

function deps() {
  uv sync --all-packages --locked
  uv lock
  uv run --no-sync python "${ROOT_DIR}/hack/apply_guidellm_backport.py"
  uv tree
}

#
# main
#

benchmark_runner::log::info "+++ DEPS +++"
deps
benchmark_runner::log::info "--- DEPS ---"
