#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/run.sh" demo "${1:-all}"
