"""Keep the agent docs honest: everything they name must exist in the code.

Checks the Agent Skill format (agentskills.io) of ``skills/sanjaya-dev``, the discovery symlinks, relative
links, and every path, ``module.function()``, ``module.CONSTANT``, config key and ``sanjaya ...`` command
or flag mentioned in the skill, ``AGENTS.md``, ``CLAUDE.md`` and ``README.md``.
"""

from __future__ import annotations

import re
import shlex
import types
import typing
from pathlib import Path

import pytest
import typer
from pydantic import BaseModel

from sanjaya import cli
from sanjaya.config import Config

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "sanjaya-dev"
DOCS = [SKILL / "SKILL.md", *sorted((SKILL / "references").glob("*.md")), ROOT / "AGENTS.md",
        ROOT / "CLAUDE.md", ROOT / "README.md"]
SRC_MODULES = {p.stem: p for p in (ROOT / "src" / "sanjaya").glob("*.py") if p.stem != "__init__"}
TEST_MODULES = {p.stem: p for p in (ROOT / "tests").glob("*.py")}
MODULES = {**SRC_MODULES, **TEST_MODULES}
ALL_CODE = "\n".join(p.read_text(encoding="utf-8") for p in MODULES.values())
FILE_EXTS = {"mp4", "jpg", "json", "txt", "py", "toml", "md", "otio", "fcpxml", "sqlite", "wav", "png", "cube",
             "nut", "log", "zip", "mov", "npy", "xmp", "lock"}
PATH_PREFIXES = ("src/", "tests/", "skills/", ".claude/", ".agents/", "references/")
GLOBAL_OPTS_WITH_VALUE = {"-c", "--collection", "--config", "--workdir"}


def _text(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _fences(text: str) -> list[str]:
    return re.findall(r"```[^\n]*\n(.*?)```", text, re.S)


def _inline(text: str) -> list[str]:
    return re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.S))


def _defined(name: str, code: str) -> bool:
    return bool(re.search(rf"^\s*(?:async\s+def|def|class)\s+{re.escape(name)}\b", code, re.M)
                or re.search(rf"^\s*{re.escape(name)}\s*(?::[^=\n]*)?=", code, re.M))


def _config_path_ok(parts: list[str]) -> bool:
    model: type[BaseModel] = Config
    for i, part in enumerate(parts):
        field = model.model_fields.get(part)
        if field is None:
            return False
        ann = field.annotation
        if typing.get_origin(ann) in (typing.Union, types.UnionType):
            ann = next((a for a in typing.get_args(ann) if a is not type(None)), ann)
        if i == len(parts) - 1:
            return True
        if typing.get_origin(ann) is dict:
            return i + 1 == len(parts) - 1
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            model = ann
            continue
        return False
    return True


def _frontmatter() -> dict[str, str]:
    text = _text(SKILL / "SKILL.md")
    assert text.startswith("---\n")
    block = text.split("---\n", 2)[1]
    out = {}
    for line in block.splitlines():
        m = re.match(r"^([a-z][\w-]*):\s*(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def test_skill_frontmatter_follows_agent_skills_spec():
    fm = _frontmatter()
    name = fm["name"]
    assert name == SKILL.name
    assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) and len(name) <= 64
    assert 1 <= len(fm["description"]) <= 1024
    assert len(fm.get("compatibility", "")) <= 500
    assert len(_text(SKILL / "SKILL.md").splitlines()) < 500


def test_skill_is_discoverable_by_agents():
    for link in (ROOT / ".claude" / "skills" / "sanjaya-dev", ROOT / ".agents" / "skills" / "sanjaya-dev"):
        assert link.is_symlink() and not Path(link.readlink()).is_absolute()
        assert link.resolve() == SKILL.resolve()
    assert re.search(r"^@AGENTS\.md$", _text(ROOT / "CLAUDE.md"), re.M)
    assert "skills/sanjaya-dev/SKILL.md" in _text(ROOT / "AGENTS.md")
    assert "skills/sanjaya-dev/SKILL.md" in _text(ROOT / "README.md")


def test_relative_links_resolve():
    bad = []
    for doc in DOCS:
        for target in re.findall(r"\]\(([^)\s]+)\)", _text(doc)):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            if not (doc.parent / target.split("#")[0]).exists():
                bad.append(f"{doc.name}: {target}")
    assert not bad, bad


def test_module_map_lists_every_module():
    skill = _text(SKILL / "SKILL.md")
    missing = [f"{m}.py" for m in SRC_MODULES if f"`{m}.py`" not in skill]
    assert not missing, f"add to the SKILL.md module map: {missing}"


def test_referenced_paths_symbols_and_config_keys_exist():
    bad = []
    for doc in DOCS:
        for tok in _inline(_text(doc)):
            tok = tok.strip()
            if tok.startswith(PATH_PREFIXES) and " " not in tok and "*" not in tok and "<" not in tok:
                path, _, func = tok.partition("::")
                base = SKILL if path.startswith("references/") else ROOT
                if not (base / path).exists() and not (base / path).is_symlink():
                    bad.append(f"{doc.name}: path {tok}")
                elif func and not _defined(func, _text(base / path)):
                    bad.append(f"{doc.name}: {func} not in {path}")
                continue
            m = re.fullmatch(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\(\)", tok)
            if m:
                parts = m.group(1).split(".")
                code = _text(MODULES[parts[0]]) if parts[0] in MODULES and len(parts) > 1 else ALL_CODE
                if not _defined(parts[-1], code):
                    bad.append(f"{doc.name}: function {tok}")
                continue
            m = re.fullmatch(r"(?:cfg\.)?([a-z_]\w*(?:\.\w+)+)", tok)
            if m:
                parts = m.group(1).split(".")
                if parts[-1] in FILE_EXTS:
                    continue
                is_mod, is_cfg = parts[0] in MODULES, parts[0] in Config.model_fields
                if not (is_mod or is_cfg):
                    continue
                ok = (is_mod and len(parts) == 2 and _defined(parts[1], _text(MODULES[parts[0]]))) or (
                    is_cfg and _config_path_ok(parts))
                if not ok:
                    bad.append(f"{doc.name}: {tok} is neither a module attribute nor a config key")
    assert not bad, "\n".join(bad)


def _invocations(text: str) -> list[list[str]]:
    lines = []
    for block in _fences(text):
        lines += block.replace("\\\n", " ").splitlines()
    lines += _inline(text)
    out = []
    for line in lines:
        line = re.sub(r"\s#.*$", "", line).strip()
        for prefix in ("uv run ", "$ "):
            if line.startswith(prefix):
                line = line[len(prefix):]
        if not line.startswith("sanjaya ") or "$(" in line:
            continue
        try:
            out.append(shlex.split(line)[1:])
        except ValueError:
            out.append(line.split()[1:])
    return out


def _check_opts(cmd, tokens: list[str]) -> list[str]:
    names = {"--help"}
    for p in cmd.params:
        names |= set(getattr(p, "opts", [])) | set(getattr(p, "secondary_opts", []))
    return [t for t in tokens if t.startswith("-") and len(t) > 1 and not t[1].isdigit()
            and t.split("=")[0] not in names]


def test_cli_commands_and_flags_in_docs_exist():
    root = typer.main.get_command(cli.app)
    bad = []
    for doc in DOCS:
        for toks in _invocations(_text(doc)):
            i = 0
            while i < len(toks) and toks[i].startswith("-"):
                i += 2 if toks[i] in GLOBAL_OPTS_WITH_VALUE else 1
            if i >= len(toks) or toks[i].startswith(("<", "...")):
                continue
            for name in toks[i].split("|"):
                cmd = root.commands.get(name)
                if cmd is None:
                    bad.append(f"{doc.name}: unknown command {name!r} in {' '.join(toks)}")
                    continue
                rest = toks[i + 1:]
                if hasattr(cmd, "commands"):  # a sub-group (typer vendors its own click)
                    if not rest or rest[0].startswith(("-", "<")):
                        continue
                    for sub in rest[0].split("|"):
                        sc = cmd.commands.get(sub)
                        if sc is None:
                            bad.append(f"{doc.name}: unknown command '{name} {sub}'")
                        else:
                            bad += [f"{doc.name}: unknown option {o} for '{name} {sub}'"
                                    for o in _check_opts(sc, rest[1:])]
                else:
                    bad += [f"{doc.name}: unknown option {o} for {name!r}" for o in _check_opts(cmd, rest)]
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_docs_are_not_tied_to_old_names(doc):
    old_names = ("saku" + "ga", "kule" + "shov")  # split so the repo never contains them verbatim
    assert not re.search("|".join(old_names), _text(doc), re.I)
