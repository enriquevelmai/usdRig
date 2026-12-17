#!/bin/bash
# bin/test/run_testusdview_selection_bbox.sh -- headless end-to-end test of
# the selection bounding box (tests/testUsdviewSelectionBBox.py) on
# examples/ArmShotAnim.usda.
#
# Drags a control with the translate gizmo and asserts the box usdview draws
# around the selection is the control's through the drag, after the commit,
# after undo, after an aborted drag and after Zero Pose. Prints
# SELECTION_BBOX_OK.
#
# Usage: bin/test/run_testusdview_selection_bbox.sh [rendererDisplayName]
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]:-$0}")/../_env.sh"

rigexec_require_python
rigexec_require_usd "$TESTUSDVIEW"
rigexec_build

STAGE="$RIG/examples/ArmShotAnim.usda"
rigexec_require_stage "$STAGE"

# A bare (non-flag) argument is the renderer display name, matching the
# other runners.
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then
    set -- --renderer "$@"
fi

exec "$PY" "$TESTUSDVIEW" --testScript "$RIG/tests/testUsdviewSelectionBBox.py" \
     "$@" "$STAGE"
