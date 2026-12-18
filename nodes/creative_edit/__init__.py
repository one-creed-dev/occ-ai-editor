"""Node 5: Creative Edit Captain (`nodes/creative_edit`) — B-roll assembly, transitions, DaVinci `.fcpxml` polish."""

from nodes.creative_edit.agent import CREATIVE_EDIT_STYLES, CreativeEditCaptain
from nodes.creative_edit.fcpxml_importer import DaVinciImportResult, import_davinci_fcpxml
from nodes.creative_edit.tools import (
    STARTER_TOOL_CATALOG,
    build_transition_contact_sheet,
    render_creative_edit_plan,
)

__all__ = [
    "CREATIVE_EDIT_STYLES",
    "CreativeEditCaptain",
    "DaVinciImportResult",
    "STARTER_TOOL_CATALOG",
    "build_transition_contact_sheet",
    "import_davinci_fcpxml",
    "render_creative_edit_plan",
]
