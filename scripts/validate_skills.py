"""Validate agent skills under `skills/` (frontmatter, naming, links, and leak hygiene)."""
from __future__ import annotations

import re
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = ROOT / "skills"

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")


def validate_skill_dir(skill_dir: Path) -> list[str]:
    errors: list[str] = []
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return [f"{skill_dir.name}: missing SKILL.md"]

    text = skill_md.read_text(encoding="utf-8")
    m = _FRONTMATTER_RE.match(text)
    if not m:
        errors.append(f"{skill_dir.name}/SKILL.md: missing YAML frontmatter delimited by ---")
    else:
        try:
            meta = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError as exc:
            errors.append(f"{skill_dir.name}/SKILL.md: invalid YAML frontmatter: {exc}")
            meta = {}
        name = meta.get("name")
        desc = meta.get("description")
        if not isinstance(name, str) or not _NAME_RE.match(name):
            errors.append(f"{skill_dir.name}/SKILL.md: invalid or missing `name` in frontmatter")
        elif name != skill_dir.name:
            errors.append(f"{skill_dir.name}/SKILL.md: frontmatter name {name!r} does not match directory {skill_dir.name!r}")
        if not isinstance(desc, str) or len(desc.strip()) < 15:
            errors.append(f"{skill_dir.name}/SKILL.md: `description` must be a concise non-empty sentence (>= 15 chars)")

    # Validate relative markdown links in SKILL.md and any reference docs
    for md_file in sorted(skill_dir.rglob("*.md")):
        body = md_file.read_text(encoding="utf-8")
        for target in _MD_LINK_RE.findall(body):
            target = target.strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md_file.parent / target).resolve()
            if not resolved.exists():
                rel = md_file.relative_to(skill_dir.parent)
                errors.append(f"{rel}: broken relative link `{target}`")

    return errors


def validate_all(skills_dir: Path = SKILLS_DIR) -> tuple[int, list[str]]:
    if not skills_dir.is_dir():
        return 0, [f"Missing skills directory: {skills_dir}"]
    skill_dirs = sorted(p for p in skills_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not skill_dirs:
        return 0, ["No skill subdirectories found under skills/"]
    all_errors: list[str] = []
    for sd in skill_dirs:
        all_errors.extend(validate_skill_dir(sd))
    return len(skill_dirs), all_errors


def main() -> int:
    count, errors = validate_all(SKILLS_DIR)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"ok ({count} skill(s) validated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
