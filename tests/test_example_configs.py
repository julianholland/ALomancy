"""Every example config -- the files under examples/ and the config blocks
in docs/ -- must build its workflow and resolve each module's settings
with the current code, without warnings. A renamed or removed key then
breaks a test here instead of the next person who copies an example."""

import copy
import logging
import re
from pathlib import Path

import pytest
import yaml

from alomancy.core.active_learning_workflow import build_workflow
from alomancy.mlip.base import installed_trainers

_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLES = _ROOT / "examples"
_CONFIGS = sorted(
    p
    for p in _EXAMPLES.rglob("*.yaml")
    if p.name != "hpc_config.yaml" and "results" not in p.parts
)
_PHASES = (
    "initialization",
    "training",
    "structure_generation",
    "high_accuracy_evaluation",
)
# Stands in for the named profiles in ~/.alomancy/hpc_config.yaml.
_HPC = {"hpc_name": "example", "pre_cmds": [], "partitions": ["p"]}


def _with_inline_hpc(config: dict) -> dict:
    """The stand-in profile's environment has what the example needs: its
    trainer's backend, torch-sim for training.engine: torchsim, and for
    engine: lammps the passing LAMMPS check `alomancy setup-lammps` writes."""
    training = config.get("training") or {}
    trainer = training.get("trainer", "mace")
    extras = [trainer]
    if training.get("engine") == "torchsim":
        extras.append("torchsim")
    profile: dict = {**_HPC, "extras": extras}
    if training.get("engine") == "lammps":
        profile["lammps"] = {
            "pre_cmds": [],
            "probe": {"ok": True, "backends": [trainer], "cueq": False},
        }
    for phase in _PHASES:
        section = config.get(phase) or {}
        if not isinstance(section.get("hpc"), dict):
            section["hpc"] = copy.deepcopy(profile)
        config[phase] = section
    return config


def _config_warnings(config: dict, allow_unused: bool = False) -> list[str]:
    """Build the workflow and its settings summary; return the warnings.
    *allow_unused*: accept the warning about settings of modules the config
    doesn't select, which a one-line module swap leaves behind.

    An example is written for one MLIP backend (its training.trainer), and
    each backend is its own install: an example whose backend isn't
    installed here is skipped (it runs in that backend's CI job)."""
    trainer = (config.get("training") or {}).get("trainer", "mace")
    if trainer not in installed_trainers():
        pytest.skip(f"example for the {trainer!r} backend, not installed here")
    records: list[logging.LogRecord] = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = records.append  # type: ignore[method-assign]
    # The construction-time warnings (unknown keys) come from this module's
    # logger: setup_logging, called during construction, replaces the
    # handlers on "alomancy" itself.
    loggers = [
        logging.getLogger("alomancy.core.active_learning_workflow"),
        logging.getLogger("alomancy"),
    ]
    loggers[0].addHandler(handler)
    try:
        workflow = build_workflow(_with_inline_hpc(config))
        loggers[1].addHandler(handler)
        workflow.display_workflow_summary()
    finally:
        for logger in loggers:
            logger.removeHandler(handler)
    # The triton notice is about the local PyTorch install, not the config.
    return [
        r.getMessage()
        for r in records
        if "triton" not in r.getMessage().lower()
        and not (allow_unused and getattr(r, "event", None) == "config_key_unused")
    ]


# -- the docs ----------------------------------------------------------------

_DOCS = _ROOT / "docs"
# The complete config every partial docs block is applied over: the one
# "Run your first active-learning loop" (docs/tutorials/first_run.md) shows.
_BASE_CONFIG = yaml.safe_load(
    (_EXAMPLES / "configs" / "committee_mace_cold_start.yaml").read_text()
)
# Pages whose config blocks show old, removed keys on purpose.
_NOT_RUN_CONFIGS = {"reference/deprecations.md"}


def _yaml_blocks(path: Path) -> list:
    return [
        yaml.safe_load(text)
        for text in re.findall(r"```yaml\n(.*?)```", path.read_text(), re.S)
    ]


def _is_config(block) -> bool:
    """A run config, whole or partial: only config sections at the top (HPC
    profiles, report output and the like have other keys)."""
    return (
        isinstance(block, dict) and bool(block) and set(block) <= {"general", *_PHASES}
    )


_DOC_SNIPPETS = [
    (page, i, block)
    for path in sorted(_DOCS.rglob("*.md"))
    if not ({"architecture", "general_reports", "_build"} & set(path.parts))
    and (page := path.relative_to(_DOCS).as_posix()) not in _NOT_RUN_CONFIGS
    for i, block in enumerate(_yaml_blocks(path))
    if _is_config(block)
]


def _deep_merge(base: dict, snippet: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in snippet.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


@pytest.mark.unit
def test_examples_are_found():
    assert len(_CONFIGS) >= 8


@pytest.mark.unit
@pytest.mark.parametrize(
    "path", _CONFIGS, ids=[str(p.relative_to(_EXAMPLES)) for p in _CONFIGS]
)
def test_example_config_builds_and_resolves(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert _config_warnings(yaml.safe_load(path.read_text())) == []


@pytest.mark.unit
def test_doc_snippets_are_found():
    """The pages that show config blocks still have them: a page split or
    renamed without its blocks would otherwise drop their tests silently."""
    pages = {page for page, _, _ in _DOC_SNIPPETS}
    assert {
        "how-to/swap_modules.md",
        "how-to/start_from_existing_data.md",
        "tutorials/explore_with_ezga.md",
    } <= pages
    assert len([p for p in pages if p.startswith("reference/configuration/")]) >= 3
    assert len(_DOC_SNIPPETS) >= 30
    assert len([b for p, _, b in _DOC_SNIPPETS if p == "how-to/swap_modules.md"]) >= 6


@pytest.mark.unit
@pytest.mark.parametrize(
    "snippet",
    [block for _, _, block in _DOC_SNIPPETS],
    ids=[f"{page}#{i}" for page, i, _ in _DOC_SNIPPETS],
)
def test_doc_snippet_applied_to_the_base_config_builds(snippet, tmp_path, monkeypatch):
    """Every config block in the docs, applied over the first tutorial's
    config, builds without warnings, so a renamed key breaks a test, not a
    reader."""
    monkeypatch.chdir(tmp_path)
    assert _config_warnings(_deep_merge(_BASE_CONFIG, snippet), allow_unused=True) == []


@pytest.mark.unit
def test_first_tutorial_shows_the_tested_config():
    """docs/tutorials/first_run.md includes the base config file itself, so
    the config readers copy is the one tested here."""
    text = (_DOCS / "tutorials" / "first_run.md").read_text()
    assert "../../examples/configs/committee_mace_cold_start.yaml" in text


@pytest.mark.unit
def test_ezga_walkthrough_config_matches_tested_example():
    """docs/tutorials/explore_with_ezga.md walks through
    examples/configs/committee_mace_ezga_hise.yaml (its first config block;
    the later ones are the mutations section's partial examples, built by
    the snippet test), so the two can't drift apart."""
    example = yaml.safe_load(
        (_EXAMPLES / "configs" / "committee_mace_ezga_hise.yaml").read_text()
    )
    blocks = [
        block
        for page, _, block in _DOC_SNIPPETS
        if page == "tutorials/explore_with_ezga.md"
    ]
    assert blocks[0] == example
    assert len(blocks) == 4
