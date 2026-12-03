"""Unit tests for repository agent skills and scripts/validate_skills.py."""
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import validate_skills as vs  # noqa: E402


def test_repo_skills_pass_validation():
    count, errors = vs.validate_all(ROOT / "skills")
    assert count >= 3
    assert errors == []


def test_validator_catches_name_mismatch_and_broken_link(tmp_path: Path):
    bad = tmp_path / "demo-skill"
    bad.mkdir()
    (bad / "SKILL.md").write_text(
        "---\nname: wrong-name\ndescription: A sample skill with a broken reference link.\n---\n\n"
        "See [missing](references/does-not-exist.md).\n",
        encoding="utf-8",
    )
    errs = vs.validate_skill_dir(bad)
    joined = "\n".join(errs)
    assert "does not match directory" in joined
    assert "broken relative link" in joined


def test_skills_workflow_yaml_parses():
    wf = ROOT / ".github" / "workflows" / "skills.yml"
    parsed = yaml.safe_load(wf.read_text(encoding="utf-8"))
    assert "jobs" in parsed and "validate-skills" in parsed["jobs"]
