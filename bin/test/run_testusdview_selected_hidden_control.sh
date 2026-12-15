#!/bin/bash
# bin/test/run_testusdview_selected_hidden_control.sh -- headless end-to-end test of
# a selected control drawn while its guide is hidden
# (tests/testUsdviewSelectedHiddenControl.py) on examples/biped/Biped.usda.
#
# Asserts the drawn opacity of controls a dial hides, selected and
# deselected. Prints RIGEXEC_SELECTED_HIDDEN_CONTROL_OK.
#
# Usage: bin/test/run_testusdview_selected_hidden_control.sh [rendererDisplayName]
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]:-$0}")/../_env.sh"

rigexec_require_python
rigexec_require_usd "$TESTUSDVIEW"
rigexec_build

STAGE="$RIG/examples/biped/Biped.usda"
rigexec_require_stage "$STAGE"

# A bare (non-flag) argument is the renderer display name, matching the
# other runners.
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then
    set -- --renderer "$@"
fi

exec "$PY" "$TESTUSDVIEW" --testScript "$RIG/tests/testUsdviewSelectedHiddenControl.py" \
     "$@" "$STAGE"
