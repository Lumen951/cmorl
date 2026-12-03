"""Check the entry-map size, six knowledge modules, and local Markdown links."""

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ARTICLE = ROOT / "docs" / "天猫技术大型 AI 项目的研发协同实践.md"


def main() -> int:
    errors = []
    agents = ROOT / "AGENTS.md"
    entry_text = agents.read_text(encoding="utf-8")
    if agents.read_bytes() != (ROOT / "CLAUDE.md").read_bytes():
        errors.append("AGENTS.md and CLAUDE.md must be byte-for-byte identical")
    for heading in ("仓库地图", "快速命令", "关键约定速查表", "当前状态表"):
        if "## " + heading not in entry_text:
            errors.append("Missing entry-map section: {}".format(heading))
    lines = len(entry_text.splitlines())
    if lines > 120:
        errors.append("AGENTS.md exceeds 120 lines: {}".format(lines))
    elif lines >= 115:
        print("Warning: AGENTS.md has {} lines; move details to docs.".format(lines))
    for module in ("specs", "changelog", "architecture", "runbook", "vendor", "wiki"):
        if not (ROOT / "docs" / module / "README.md").is_file():
            errors.append("Missing knowledge module README: {}".format(module))
    # Scope: authored Markdown path links, not Obsidian wikilinks or anchor IDs.
    documents = list(ROOT.glob("*.md")) + list((ROOT / "docs").rglob("*.md"))
    count = 0
    for document in documents:
        if document == SOURCE_ARTICLE:
            continue
        count += 1
        text = document.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]\n]+\]\(([^)\n]+)\)", text):
            target = match.group(1).strip().strip("<>")
            parsed = urlsplit(target)
            if parsed.scheme or not parsed.path:
                continue
            path = (document.parent / unquote(parsed.path)).resolve()
            if not path.exists():
                errors.append("{}: missing link {}".format(document.relative_to(ROOT), target))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("Documentation checks passed: {} authored files; AGENTS.md {} lines.".format(count, lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
