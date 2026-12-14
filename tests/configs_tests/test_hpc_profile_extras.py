"""An HPC profile's ``extras``: which alomancy extras its venv has (one MLIP
backend, optionally torchsim), checked against the run at construction."""

import pytest

from alomancy.configs.hpc_profiles import (
    check_profile_has_backend,
    hpc_profile_row,
    install_spec,
    profile_extras,
)


@pytest.mark.unit
def test_a_profile_from_before_the_split_is_a_mace_environment():
    assert profile_extras({"hpc_name": "raven"}) == ["mace"]


@pytest.mark.unit
def test_extras_are_read_and_deduplicated():
    profile = {"extras": ["sevennet", "torchsim", "sevennet"]}
    assert profile_extras(profile) == ["sevennet", "torchsim"]
    assert profile_extras({"extras": "sevennet"}) == ["sevennet"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("extras", "match"),
    [
        (["mace", "sevennet"], "can't share one environment"),
        (["nequip"], "unknown extras"),
        ({"mace": True}, "must be a list"),
    ],
)
def test_bad_extras_raise(extras, match):
    with pytest.raises(ValueError, match=match):
        profile_extras({"hpc_name": "raven", "extras": extras})


@pytest.mark.unit
def test_install_spec_is_quoted_for_the_remote_shell():
    assert install_spec(["sevennet", "torchsim"]) == "'alomancy[sevennet,torchsim]'"
    assert install_spec([]) == "alomancy"


@pytest.mark.unit
def test_a_profile_with_the_trainers_backend_passes():
    check_profile_has_backend(
        {"extras": ["sevennet"]}, "training", "sevennet", torchsim=False
    )
    check_profile_has_backend(
        {"extras": ["mace", "torchsim"]}, "training", "mace", torchsim=True
    )


@pytest.mark.unit
def test_a_profile_without_the_trainers_backend_raises():
    with pytest.raises(ValueError) as raised:
        check_profile_has_backend(
            {"hpc_name": "raven"}, "training", "sevennet", torchsim=False
        )
    message = str(raised.value)
    assert "'raven'" in message and "['sevennet']" in message
    assert "upgrade-hpc" in message


@pytest.mark.unit
def test_torchsim_engine_needs_torchsim_in_the_profile():
    with pytest.raises(ValueError, match="torchsim"):
        check_profile_has_backend(
            {"extras": ["mace"]}, "structure_generation", "mace", torchsim=True
        )


@pytest.mark.unit
def test_list_hpc_row_shows_extras_and_survives_bad_ones():
    assert hpc_profile_row("a", {"extras": ["sevennet"]})["extras"] == "sevennet"
    row = hpc_profile_row("b", {"extras": ["mace", "sevennet"]})
    assert row["extras"].startswith("invalid:")
