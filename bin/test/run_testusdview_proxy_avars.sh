#!/bin/bash
# bin/test/run_testusdview_proxy_avars.sh -- headless end-to-end test of
# proxy avars in the viewer (tests/testUsdviewProxyAvars.py) on
# tests/fixtures/proxy_avars.usda.
#
# Edits, keys, resets, drags and zeroes a proxy avar and asserts its source
# took the edit and the proxy none. Prints RIGEXEC_PROXY_AVARS_OK.
#
# Usage: bin/test/run_testusdview_proxy_avars.sh [rendererDisplayName]
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]:-$0}")/../_env.sh"

rigexec_require_python
rigexec_require_usd "$TESTUSDVIEW"
rigexec_build

STAGE="$RIG/tests/fixtures/proxy_avars.usda"
rigexec_require_stage "$STAGE"

# A bare (non-flag) argument is the renderer display name, matching the
# other runners.
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then
    set -- --renderer "$@"
fi

exec "$PY" "$TESTUSDVIEW" --testScript "$RIG/tests/testUsdviewProxyAvars.py" \
     "$@" "$STAGE"
