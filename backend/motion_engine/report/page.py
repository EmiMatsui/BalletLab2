"""Write the report as one HTML file that works offline and loads nothing from the internet."""

import json
from html import escape
from pathlib import Path
from typing import Final

from motion_engine.report.data import Json

_TEMPLATE: Final = Path(__file__).with_name("template.html")


def render(data: Json, video: Path | None = None) -> str:
    """`video` is linked, not copied, so the player works only while the file stays in place."""
    # These characters could otherwise end the script element that holds the data.
    text = json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=False)
    for character in "<>&\u2028\u2029":
        text = text.replace(character, f"\\u{ord(character):04x}")
    source = "" if video is None else escape(video.resolve().as_uri(), quote=True)
    before, rest = _TEMPLATE.read_text(encoding="utf-8").split("{{VIDEO}}")
    middle, after = rest.split("{{DATA}}")
    return f"{before}{source}{middle}{text}{after}"
