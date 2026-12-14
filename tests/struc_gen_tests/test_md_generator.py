"""Tests for structure_generation/md/md_wfl.py's structure_generator
entry points (generate, output_paths, read_existing_result) and its remote
worker _run_md_with_spec, which builds the trained model's calculator from
a CalculatorSpec on the node.

run_md's own dynamics-loop behavior is covered by TestMolecularDynamics in
test_structure_generation.py.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from ase import Atoms
from ase.io import read, write

from alomancy.mlip.base import CalculatorSpec
from alomancy.structure_generation.md.md_wfl import (
    _run_md_with_spec,
    generate,
    output_paths,
    read_existing_result,
    run_md,
)

_MODULE = "alomancy.structure_generation.md.md_wfl"
_SPEC = CalculatorSpec(trainer="sevennet", trainer_config={}, model_path="model.pth")


def _seed_atoms(n=5, config_type="init_amorphous"):
    out = []
    for _i in range(n):
        a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]], cell=[10, 10, 10], pbc=True)
        a.info["config_type"] = config_type
        out.append(a)
    return out


@pytest.mark.unit
class TestRunMdCalculator:
    @pytest.mark.unit
    @patch(f"{_MODULE}.Langevin")
    def test_given_calculator_drives_the_dynamics(self, mock_langevin_cls, tmp_path):
        mock_langevin_cls.side_effect = RuntimeError("stop")
        explicit_calc = MagicMock(name="explicit_calc")

        initial_structure = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
        initial_structure.info["job_id"] = 0
        with pytest.raises(RuntimeError, match="stop"):
            run_md(
                structure_generation_job_dict={
                    "name": "t",
                    "num_of_structures_to_generate": 1,
                },
                initial_structure=initial_structure,
                total_md_runs=1,
                out_dir=str(tmp_path),
                calculator=explicit_calc,
                steps=10,
            )
        passed_atoms = mock_langevin_cls.call_args.kwargs["atoms"]
        assert passed_atoms.calc is explicit_calc


@pytest.mark.unit
class TestRunMdWithSpec:
    @pytest.mark.unit
    def test_builds_the_spec_calculator_on_the_node(self, tmp_path):
        """The worker asks the spec's own trainer for the calculator --
        the trainer that trained the model, never a hardcoded one."""
        fake_calc = MagicMock(name="fake_calc")
        fake_get_calculator = MagicMock(return_value=fake_calc)

        initial_structure = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
        initial_structure.info["job_id"] = 0

        with (
            patch("alomancy.mlip.base.get_trainer") as mock_get_trainer,
            patch(f"{_MODULE}.run_md") as mock_run_md,
        ):
            mock_get_trainer.return_value = MagicMock(
                get_calculator=fake_get_calculator
            )
            _run_md_with_spec(
                structure_generation_job_dict={"name": "t"},
                initial_structure=initial_structure,
                total_md_runs=1,
                out_dir=str(tmp_path),
                calculator_spec=_SPEC,
                steps=10,
            )

        mock_get_trainer.assert_called_once_with("sevennet", {})
        fake_get_calculator.assert_called_once_with("model.pth")
        assert mock_run_md.call_args.kwargs["calculator"] is fake_calc
        assert mock_run_md.call_args.kwargs["steps"] == 10


@pytest.mark.unit
class TestOutputPathsAndReadExistingResult:
    @pytest.mark.unit
    def test_output_paths_is_the_candidates_file(self):
        paths = output_paths({}, base_name="al_loop_0", name="md")
        assert paths == [
            Path("results/al_loop_0/structure_generation/md_generated_candidates.xyz")
        ]

    @pytest.mark.unit
    def test_read_existing_result_raises_when_missing(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="No cached"):
            read_existing_result({}, base_name="al_loop_0", name="md")

    @pytest.mark.unit
    def test_read_existing_result_reads_candidates(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        path = Path(
            "results/al_loop_0/structure_generation/md_generated_candidates.xyz"
        )
        path.parent.mkdir(parents=True)
        write(str(path), _seed_atoms(2), format="extxyz")
        result = read_existing_result({}, base_name="al_loop_0", name="md")
        assert len(result) == 2


@pytest.mark.unit
class TestGenerate:
    @pytest.mark.unit
    def test_num_of_md_starts_defaults_to_ten(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        seeds = _seed_atoms(15)

        def fake_submit_n(function, job_configs, remote_info, **kwargs):
            for jc in job_configs:
                out_dir = Path(jc["function_kwargs"]["out_dir"])
                out_dir.mkdir(parents=True)
                write(str(out_dir / "md.xyz"), _seed_atoms(2), format="extxyz")
            return [None] * len(job_configs)

        with (
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit_n) as mock_submit_n,
            patch(f"{_MODULE}.get_remote_info"),
        ):
            generate(
                seed_atoms=seeds,
                calculator_spec=_SPEC,
                config={},
                base_name="al_loop_0",
                name="md",
                hpc={},
                max_time="1H",
            )

        job_configs = mock_submit_n.call_args.args[1]
        assert len(job_configs) == 10

    @pytest.mark.unit
    def test_selects_seeds_and_fans_out_one_job_per_seed(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        seeds = _seed_atoms(10)

        def fake_submit_n(function, job_configs, remote_info, **kwargs):
            # Simulate each remote job writing its own trajectory file.
            for jc in job_configs:
                out_dir = Path(jc["function_kwargs"]["out_dir"])
                out_dir.mkdir(parents=True)
                write(str(out_dir / "md.xyz"), _seed_atoms(2), format="extxyz")
            return [None] * len(job_configs)

        with (
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit_n) as mock_submit_n,
            patch(f"{_MODULE}.get_remote_info") as mock_get_remote_info,
        ):
            result = generate(
                seed_atoms=seeds,
                calculator_spec=_SPEC,
                config={
                    "md_kwargs": {"structure_selection_kwargs": {"num_of_md_starts": 3}}
                },
                base_name="al_loop_0",
                name="md",
                hpc={"hpc_name": "test"},
                max_time="1H",
            )

        assert mock_submit_n.call_count == 1
        job_configs = mock_submit_n.call_args.args[1]
        assert len(job_configs) == 3
        assert len(result) == 3  # 3 runs x 2 frames, minus each run's seed frame
        assert mock_get_remote_info.call_args.args[0] == {
            "hpc": {"hpc_name": "test"},
            "name": "md",
            "max_time": "1H",
        }
        # run_md (unchanged, shared with the old production path) reads its
        # own "name" out of structure_generation_job_dict -- config itself
        # carries no "name" key (hardcoded by the skeleton, not user
        # config), so generate() must merge it in.
        assert (
            job_configs[0]["function_kwargs"]["structure_generation_job_dict"]["name"]
            == "md"
        )

    @pytest.mark.unit
    def test_md_kwargs_forwarded_to_run_md_excluding_selection_kwargs(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)

        def fake_submit_n(function, job_configs, remote_info, **kwargs):
            for jc in job_configs:
                out_dir = Path(jc["function_kwargs"]["out_dir"])
                out_dir.mkdir(parents=True)
                write(str(out_dir / "md.xyz"), _seed_atoms(2), format="extxyz")
            return [None] * len(job_configs)

        with (
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit_n) as mock_submit_n,
            patch(f"{_MODULE}.get_remote_info"),
        ):
            generate(
                seed_atoms=_seed_atoms(3),
                calculator_spec=_SPEC,
                config={
                    "md_kwargs": {
                        "steps": 2000,
                        "temperature": 1000,
                        "max_volume_ratio": 2.5,
                        "structure_selection_kwargs": {"num_of_md_starts": 3},
                    }
                },
                base_name="al_loop_0",
                name="md",
                hpc={},
                max_time="1H",
            )

        job_configs = mock_submit_n.call_args.args[1]
        function_kwargs = job_configs[0]["function_kwargs"]
        assert function_kwargs["steps"] == 2000
        assert function_kwargs["temperature"] == 1000
        # structure_selection_kwargs is consumed by select_diverse_seeds
        # inside generate() itself; run_md has no matching parameter.
        assert "structure_selection_kwargs" not in function_kwargs
        # Nor is max_volume_ratio: generate() filters the frames with it.
        assert "max_volume_ratio" not in function_kwargs

    @pytest.mark.unit
    def test_jobs_get_the_calculator_spec_and_alomancy_defaults(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)

        def fake_submit_n(function, job_configs, remote_info, **kwargs):
            for jc in job_configs:
                out_dir = Path(jc["function_kwargs"]["out_dir"])
                out_dir.mkdir(parents=True)
                write(str(out_dir / "md.xyz"), _seed_atoms(2), format="extxyz")
            return [None] * len(job_configs)

        with (
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit_n) as mock_submit_n,
            patch(f"{_MODULE}.get_remote_info"),
        ):
            generate(
                seed_atoms=_seed_atoms(3),
                calculator_spec=_SPEC,
                config={},
                base_name="al_loop_0",
                name="md",
                hpc={},
                max_time="1H",
            )

        job_configs = mock_submit_n.call_args.args[1]
        function_kwargs = job_configs[0]["function_kwargs"]
        assert function_kwargs["calculator_spec"] is _SPEC
        # ALomancy's own defaults, not run_md's far-shorter built-in ones.
        assert function_kwargs["steps"] == 20000
        assert function_kwargs["temperature"] == 300
        assert function_kwargs["timestep_fs"] == 0.5

    @pytest.mark.unit
    def test_md_kwargs_defaults_overridden_by_config(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        def fake_submit_n(function, job_configs, remote_info, **kwargs):
            for jc in job_configs:
                out_dir = Path(jc["function_kwargs"]["out_dir"])
                out_dir.mkdir(parents=True)
                write(str(out_dir / "md.xyz"), _seed_atoms(2), format="extxyz")
            return [None] * len(job_configs)

        with (
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit_n) as mock_submit_n,
            patch(f"{_MODULE}.get_remote_info"),
        ):
            generate(
                seed_atoms=_seed_atoms(3),
                calculator_spec=_SPEC,
                config={"md_kwargs": {"steps": 500, "temperature": 1200}},
                base_name="al_loop_0",
                name="md",
                hpc={},
                max_time="1H",
            )

        function_kwargs = mock_submit_n.call_args.args[1][0]["function_kwargs"]
        assert function_kwargs["steps"] == 500
        assert function_kwargs["temperature"] == 1200
        # Untouched default still applies for whatever wasn't overridden.
        assert function_kwargs["timestep_fs"] == 0.5

    @pytest.mark.unit
    def test_reuses_cached_candidates_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        candidates_path = Path(
            "results/al_loop_0/structure_generation/md_generated_candidates.xyz"
        )
        candidates_path.parent.mkdir(parents=True)
        write(str(candidates_path), _seed_atoms(4), format="extxyz")

        with patch(f"{_MODULE}.submit_n") as mock_submit_n:
            result = generate(
                seed_atoms=_seed_atoms(10),
                calculator_spec=_SPEC,
                config={},
                base_name="al_loop_0",
                name="md",
                hpc={},
                max_time="1H",
            )

        mock_submit_n.assert_not_called()
        assert len(result) == 4

    @pytest.mark.unit
    def test_partial_existing_only_submits_remaining_seeds(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        md_dir = Path("results/al_loop_0/structure_generation")
        existing = md_dir / "md_output_0"
        existing.mkdir(parents=True)
        write(str(existing / "md.xyz"), _seed_atoms(2), format="extxyz")

        def fake_submit_n(function, job_configs, remote_info, **kwargs):
            for jc in job_configs:
                out_dir = Path(jc["function_kwargs"]["out_dir"])
                out_dir.mkdir(parents=True)
                write(str(out_dir / "md.xyz"), _seed_atoms(2), format="extxyz")
            return [None] * len(job_configs)

        with (
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit_n) as mock_submit_n,
            patch(f"{_MODULE}.get_remote_info"),
        ):
            generate(
                seed_atoms=_seed_atoms(10),
                calculator_spec=_SPEC,
                config={
                    "md_kwargs": {"structure_selection_kwargs": {"num_of_md_starts": 3}}
                },
                base_name="al_loop_0",
                name="md",
                hpc={},
                max_time="1H",
            )

        job_configs = mock_submit_n.call_args.args[1]
        assert len(job_configs) == 2  # 3 requested, 1 already existing
        # New jobs use directory indices continuing from the existing one.
        out_dirs = {jc["function_kwargs"]["out_dir"] for jc in job_configs}
        assert str(md_dir / "md_output_1") in out_dirs
        assert str(md_dir / "md_output_2") in out_dirs


def _distinct_seeds(n: int) -> list[Atoms]:
    """Eligible structures with different geometries (so "not used yet"
    can tell them apart)."""
    out = []
    for i in range(n):
        a = Atoms(
            "H2", positions=[[0, 0, 0], [0, 0, 0.7 + 0.05 * i]], cell=[10] * 3, pbc=True
        )
        a.info["config_type"] = "init_amorphous"
        a.info["source"] = i
        out.append(a)
    return out


def _md_generate(tmp_path, outcome, n_seeds=3, eligible=None, items=None):
    """Run generate() with a fake submit_n. `outcome(run_index, seed_atoms)`
    returns the number of frames that run writes (0 = no output at all).
    Returns (result, submitted run indices per submit_n call)."""
    calls: list[list[int]] = []

    def fake_submit_n(function, job_configs, remote_info, **kwargs):
        indices = []
        if items is not None:
            items.append([jc.get("item") for jc in job_configs])
        for jc in job_configs:
            out_dir = Path(jc["function_kwargs"]["out_dir"])
            index = int(out_dir.name.rsplit("_", 1)[1])
            indices.append(index)
            frames = outcome(index, jc["function_kwargs"]["initial_structure"])
            out_dir.mkdir(parents=True, exist_ok=True)
            if frames:
                write(str(out_dir / "md.xyz"), _seed_atoms(frames), format="extxyz")
        calls.append(indices)
        return [None] * len(job_configs)

    with (
        patch(f"{_MODULE}.submit_n", side_effect=fake_submit_n),
        patch(f"{_MODULE}.get_remote_info"),
    ):
        result = generate(
            seed_atoms=eligible if eligible is not None else _distinct_seeds(10),
            calculator_spec=_SPEC,
            config={
                "md_kwargs": {
                    "structure_selection_kwargs": {"num_of_md_starts": n_seeds}
                }
            },
            base_name="al_loop_0",
            name="md",
            hpc={},
            max_time="1H",
        )
    return result, calls


_MD_DIR = Path("results/al_loop_0/structure_generation")


@pytest.mark.unit
class TestGenerateFailedRuns:
    @pytest.mark.unit
    def test_partial_runs_kept_and_not_replaced(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        result, calls = _md_generate(tmp_path, lambda i, a: 3 if i == 0 else 2)

        assert calls == [[0, 1, 2]]  # nothing replaced
        assert len(result) == 2 + 1 + 1  # frames minus each run's seed frame

    @pytest.mark.unit
    def test_runs_that_never_stepped_are_replaced_once_with_unused_seeds(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        # run 1 records only its starting structure; run 2 writes nothing.
        result, calls = _md_generate(
            tmp_path, lambda i, a: {0: 2, 1: 1, 2: 0}.get(i, 2)
        )

        assert calls == [[0, 1, 2], [3, 4]]
        seeds = read(_MD_DIR / "md_seeds.xyz", ":")
        assert [a.info.get("replaces") for a in seeds[3:]] == [1, 2]
        original_sources = {a.info["source"] for a in seeds[:3]}
        assert not original_sources & {a.info["source"] for a in seeds[3:]}
        assert len({a.info["md_seed"] for a in seeds}) == 5
        assert len(result) == 1 + 1 + 1  # runs 0, 3 and 4, seed frames excluded

    @pytest.mark.unit
    def test_replacements_carry_the_item_of_the_run_they_replace(
        self, tmp_path, monkeypatch
    ):
        """So the loop report can tell that run 1's replacement succeeded
        and hide run 1's failure (analysis/report/current_events.py)."""
        monkeypatch.chdir(tmp_path)
        items: list[list[str]] = []
        _md_generate(tmp_path, lambda i, a: {1: 0}.get(i, 2), items=items)

        assert items == [["md_run_0", "md_run_1", "md_run_2"], ["md_run_1"]]

    @pytest.mark.unit
    def test_replacement_that_also_fails_is_not_replaced_again(
        self, tmp_path, monkeypatch, caplog
    ):
        monkeypatch.chdir(tmp_path)
        result, calls = _md_generate(tmp_path, lambda i, a: 0 if i in (1, 3) else 2)

        assert calls == [[0, 1, 2], [3]]  # one replacement round only
        assert len(result) == 1 + 1  # runs 0 and 2, seed frames excluded

    @pytest.mark.unit
    def test_all_runs_failing_raises_and_caches_nothing(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(RuntimeError, match="completed a single MD step"):
            _md_generate(tmp_path, lambda i, a: 1)

        assert not (_MD_DIR / "md_generated_candidates.xyz").exists()

    @pytest.mark.unit
    def test_restart_reuses_saved_seeds_and_submits_only_missing_runs(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        # A previous attempt chose seeds and finished run 0 before stopping.
        seeds = _distinct_seeds(3)
        for i, a in enumerate(seeds):
            a.info["md_seed"] = 803 + i
        _MD_DIR.mkdir(parents=True)
        write(_MD_DIR / "md_seeds.xyz", seeds, format="extxyz")
        (_MD_DIR / "md_output_0").mkdir()
        write(_MD_DIR / "md_output_0/md.xyz", _seed_atoms(2), format="extxyz")
        submitted_sources = []

        def outcome(i, seed_atoms):
            submitted_sources.append(seed_atoms.info["source"])
            return 2

        _, calls = _md_generate(tmp_path, outcome)

        assert calls == [[1, 2]]
        assert submitted_sources == [1, 2]  # the saved seeds, not new ones


# --- picking candidates from an oversampled trajectory --------------------------


def _frames(steps):
    out = []
    for step in steps:
        a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]], cell=[10] * 3, pbc=True)
        a.info["md_frame"] = step
        out.append(a)
    return out


@pytest.mark.unit
def test_spread_frames_keeps_the_ends_and_spaces_the_rest():
    from alomancy.structure_generation.md.md_wfl import spread_frames

    frames = _frames(range(0, 100, 10))  # steps 0..90
    picked = [f.info["md_frame"] for f in spread_frames(frames, 4)]
    assert picked == [0, 30, 60, 90]
    assert spread_frames(frames, 20) == frames
    assert spread_frames(frames, 0) == []


@pytest.mark.unit
def test_spread_frames_follows_md_steps_across_gaps():
    """Frames removed by the bond filter leave gaps; spacing is by MD step,
    not by position in the list."""
    from alomancy.structure_generation.md.md_wfl import spread_frames

    frames = _frames([0, 10, 20, 30, 90, 100])
    picked = [f.info["md_frame"] for f in spread_frames(frames, 3)]
    assert picked == [0, 30, 100]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("available", "total", "expected"),
    [
        ([10, 10, 10], 12, [4, 4, 4]),
        ([1, 10, 10], 12, [1, 6, 5]),
        ([2, 3, 0], 50, [2, 3, 0]),
        ([5, 5], 7, [4, 3]),
    ],
)
def test_share_out_passes_short_runs_remainder_on(available, total, expected):
    from alomancy.structure_generation.md.md_wfl import share_out

    shares = share_out(available, total)
    assert shares == expected
    assert sum(shares) == min(total, sum(available))
    assert all(s <= a for s, a in zip(shares, available, strict=True))


@pytest.mark.unit
def test_generate_picks_spread_physical_frames_and_keeps_the_trajectory(
    tmp_path, monkeypatch
):
    """Each run's file is its whole trajectory (left untouched); the
    candidates leave out the seed frame and collapsed frames, and are
    spread over each run up to num_of_structures_to_generate."""
    monkeypatch.chdir(tmp_path)

    def trajectory(collapse_after):
        frames = []
        for step in range(0, 110, 10):  # 11 frames, step 0 = the seed
            d = 1.0 if step <= collapse_after else 0.2
            a = Atoms("H2", positions=[[0, 0, 0], [0, 0, d]], cell=[10] * 3, pbc=True)
            a.info["md_frame"] = step
            frames.append(a)
        return frames

    def fake_submit_n(function, job_configs, remote_info, **kwargs):
        for jc in job_configs:
            out_dir = Path(jc["function_kwargs"]["out_dir"])
            index = int(out_dir.name.rsplit("_", 1)[1])
            out_dir.mkdir(parents=True, exist_ok=True)
            # run 0 stays physical; run 1 collapses after step 40
            frames = trajectory(100 if index == 0 else 40)
            write(str(out_dir / "md.xyz"), frames, format="extxyz")
        return [None] * len(job_configs)

    with (
        patch(f"{_MODULE}.submit_n", side_effect=fake_submit_n),
        patch(f"{_MODULE}.get_remote_info"),
    ):
        result = generate(
            seed_atoms=_distinct_seeds(10),
            calculator_spec=_SPEC,
            config={
                "num_of_structures_to_generate": 8,
                "md_kwargs": {"structure_selection_kwargs": {"num_of_md_starts": 2}},
            },
            base_name="al_loop_0",
            name="md",
            hpc={},
            max_time="1H",
        )

    by_run = {0: [], 1: []}
    for a in result:
        by_run[a.info["md_run"]].append(a.info["md_frame"])
    assert by_run == {0: [10, 40, 70, 100], 1: [10, 20, 30, 40]}
    assert all(
        len(read(_MD_DIR / f"md_output_{i}" / "md.xyz", ":")) == 11 for i in (0, 1)
    )


def _expanding_trajectory(expand_from):
    """11 frames of 2 H atoms in a 10 Å cell, md_frame 0..100 (0 = the
    seed); from md_frame *expand_from* on the cell is 2x longer (8x the
    volume)."""
    frames = []
    for step in range(0, 110, 10):
        length = 10.0 if expand_from is None or step < expand_from else 20.0
        a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]], cell=[length] * 3, pbc=True)
        a.info["md_frame"] = step
        frames.append(a)
    return frames


def _generate_with_expansion(md_kwargs, expand_from=(None, 50)):
    """generate() over two runs; run i expands from md_frame
    expand_from[i] (None: never; default run 1 from 50). Returns
    (candidates, logged records)."""
    import logging

    def fake_submit_n(function, job_configs, remote_info, **kwargs):
        for jc in job_configs:
            out_dir = Path(jc["function_kwargs"]["out_dir"])
            index = int(out_dir.name.rsplit("_", 1)[1])
            out_dir.mkdir(parents=True, exist_ok=True)
            frames = _expanding_trajectory(expand_from[index])
            write(str(out_dir / "md.xyz"), frames, format="extxyz")
        return [None] * len(job_configs)

    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger = logging.getLogger(_MODULE)
    logger.addHandler(handler)
    level = logger.level
    logger.setLevel(logging.INFO)  # md_summary is INFO
    try:
        with (
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit_n),
            patch(f"{_MODULE}.get_remote_info"),
        ):
            result = generate(
                seed_atoms=_distinct_seeds(10),
                calculator_spec=_SPEC,
                config={
                    "num_of_structures_to_generate": 20,
                    "md_kwargs": {
                        "ensemble": "npt",
                        **md_kwargs,
                        "structure_selection_kwargs": {"num_of_md_starts": 2},
                    },
                },
                base_name="al_loop_0",
                name="md",
                hpc={},
                max_time="1H",
            )
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return result, records


@pytest.mark.unit
def test_generate_cuts_a_run_at_its_first_frame_past_the_volume_ratio(
    tmp_path, monkeypatch
):
    """A run whose cell grows past max_volume_ratio x its seed's volume
    gives no candidate from that frame on; the other run keeps all its
    frames, the trajectory file is untouched, and a warning suggests a
    small positive pressure."""
    monkeypatch.chdir(tmp_path)
    result, records = _generate_with_expansion({})  # default ratio 3

    by_run = {0: [], 1: []}
    for a in result:
        by_run[a.info["md_run"]].append(a.info["md_frame"])
    assert by_run == {0: list(range(10, 110, 10)), 1: [10, 20, 30, 40]}
    assert len(read(_MD_DIR / "md_output_1" / "md.xyz", ":")) == 11

    (warning,) = [
        r for r in records if getattr(r, "event", None) == "md_volume_expanded"
    ]
    assert warning.data == {"n_runs": 1, "n_frames": 6, "items": ["md_run_1"]}
    assert "md_kwargs.pressure" in warning.getMessage()
    (summary,) = [r for r in records if getattr(r, "event", None) == "md_summary"]
    assert summary.data["expanded_per_run"] == [0, 6]
    assert summary.data["max_volume_ratio"] == 3.0


@pytest.mark.unit
def test_generate_volume_filter_off_or_above_the_growth(tmp_path, monkeypatch):
    """max_volume_ratio null turns the filter off; a ratio above the
    growth (8x) leaves every frame in. Neither warns."""
    for i, ratio in enumerate((None, 10)):
        run_dir = tmp_path / f"r{i}"
        run_dir.mkdir()
        monkeypatch.chdir(run_dir)
        result, records = _generate_with_expansion({"max_volume_ratio": ratio})
        assert len(result) == 20
        assert not [
            r for r in records if getattr(r, "event", None) == "md_volume_expanded"
        ]


@pytest.mark.unit
def test_generate_caches_nothing_when_every_run_expands_at_once(tmp_path, monkeypatch):
    """Every run past the ratio by its first recorded frame leaves no
    candidate: generate raises (suggesting pressure) and writes no
    candidates file, so a restart reruns MD instead of reloading []."""
    from alomancy.structure_generation.md.md_wfl import _candidates_path

    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match=r"md_kwargs\.pressure"):
        _generate_with_expansion({}, expand_from=(10, 10))
    assert not _candidates_path("al_loop_0", "md").exists()


@pytest.mark.unit
@pytest.mark.parametrize(("ensemble", "suggests_nvt"), [("npt", True), ("nvt", False)])
def test_volume_warning_suggests_nvt_only_when_not_already_nvt(
    tmp_path, monkeypatch, ensemble, suggests_nvt
):
    monkeypatch.chdir(tmp_path)
    _, records = _generate_with_expansion({"ensemble": ensemble})
    (warning,) = [
        r for r in records if getattr(r, "event", None) == "md_volume_expanded"
    ]
    assert ("use ensemble 'nvt'" in warning.getMessage()) is suggests_nvt


@pytest.mark.unit
def test_a_seed_without_a_positive_volume_is_never_cut():
    """A periodic seed with a degenerate cell gives no meaningful limit, so
    the run is kept whole rather than cut at frame 1."""
    from alomancy.structure_generation.md.md_wfl import _cut_expanded

    frames = _expanding_trajectory(50)
    frames[0].set_cell([0.0, 10.0, 10.0])
    assert _cut_expanded(frames, 3.0) == len(frames)
    assert _cut_expanded(_expanding_trajectory(50), 3.0) == 5


@pytest.mark.unit
@pytest.mark.parametrize("bad", [1, 0.5, "3", True, -2, float("nan"), float("inf")])
def test_validate_kwargs_rejects_a_bad_max_volume_ratio(bad):
    from alomancy.structure_generation.md.md_wfl import validate_kwargs

    with pytest.raises(ValueError, match="max_volume_ratio"):
        validate_kwargs({"md_kwargs": {"max_volume_ratio": bad}}, elements=[], seed=0)


@pytest.mark.unit
@pytest.mark.parametrize("good", [None, 2.5, 3])
def test_validate_kwargs_accepts_a_max_volume_ratio(good):
    from alomancy.structure_generation.md.md_wfl import validate_kwargs

    validate_kwargs({"md_kwargs": {"max_volume_ratio": good}}, elements=[], seed=0)
    validate_kwargs({}, elements=[], seed=0)


@pytest.mark.unit
def test_md_registers_its_construction_time_check():
    from alomancy.registry import resolve
    from alomancy.structure_generation.md.md_wfl import validate_kwargs

    assert resolve("structure_generator", "md").validate_kwargs is validate_kwargs


@pytest.mark.unit
def test_torchsim_engine_runs_every_seed_in_one_job(tmp_path, monkeypatch):
    """training.engine: torchsim: one job (run_md_batched_with_spec) for all
    seeds, each still with its own md_output_<i>, read back as usual."""
    from alomancy.structure_generation.md.torchsim_md import run_md_batched_with_spec

    monkeypatch.chdir(tmp_path)
    spec = CalculatorSpec(
        trainer="mace", trainer_config={"engine": "torchsim"}, model_path="m.model"
    )

    def fake_submit_n(function, job_configs, remote_info, **kwargs):
        (config,) = job_configs
        kwargs = config["function_kwargs"]
        assert config["output_files"] == kwargs["out_dirs"]
        for out_dir in kwargs["out_dirs"]:
            Path(out_dir).mkdir(parents=True)
            write(str(Path(out_dir) / "md.xyz"), _seed_atoms(2), format="extxyz")
        return [None]

    with (
        patch(f"{_MODULE}.submit_n", side_effect=fake_submit_n) as mock_submit_n,
        patch(f"{_MODULE}.get_remote_info"),
    ):
        result = generate(
            seed_atoms=_seed_atoms(10),
            calculator_spec=spec,
            config={
                "md_kwargs": {
                    "steps": 50,
                    "structure_selection_kwargs": {"num_of_md_starts": 3},
                }
            },
            base_name="al_loop_0",
            name="md",
            hpc={"hpc_name": "test"},
            max_time="1H",
        )

    assert mock_submit_n.call_count == 1
    assert mock_submit_n.call_args.args[0] is run_md_batched_with_spec
    (config,) = mock_submit_n.call_args.args[1]
    kwargs = config["function_kwargs"]
    assert kwargs["out_dirs"] == [
        str(Path("results/al_loop_0/structure_generation") / f"md_output_{i}")
        for i in range(3)
    ]
    assert len(kwargs["initial_structures"]) == 3
    assert kwargs["calculator_spec"] is spec
    assert kwargs["steps"] == 50
    assert kwargs["structure_generation_job_dict"]["name"] == "md"
    # Per-run items, so the loop report can resolve each run's warnings.
    assert config["items"] == ["md_run_0", "md_run_1", "md_run_2"]
    assert len(result) == 3  # 3 runs x 2 frames, minus each run's seed frame


@pytest.mark.unit
def test_lammps_engine_runs_one_lammps_job_per_seed_with_its_setup(
    tmp_path, monkeypatch
):
    """training.engine: lammps: one job per seed, as ASE's, running the
    LAMMPS worker, with the profile's lammps.pre_cmds after its own."""
    from alomancy.structure_generation.md.lammps_md import run_md_lammps_with_spec

    monkeypatch.chdir(tmp_path)
    spec = CalculatorSpec(
        trainer="mace", trainer_config={"engine": "lammps"}, model_path="m.model"
    )
    hpc = {
        "hpc_name": "test",
        "pre_cmds": ["source /v/bin/activate"],
        "lammps": {"pre_cmds": ["module load lammps"], "probe": {"ok": True}},
    }

    def fake_submit_n(function, job_configs, remote_info, **kwargs):
        for config in job_configs:
            out_dir = Path(config["function_kwargs"]["out_dir"])
            out_dir.mkdir(parents=True)
            write(str(out_dir / "md.xyz"), _seed_atoms(2), format="extxyz")
        return [None] * len(job_configs)

    with (
        patch(f"{_MODULE}.submit_n", side_effect=fake_submit_n) as mock_submit_n,
        patch(f"{_MODULE}.get_remote_info") as mock_remote_info,
    ):
        result = generate(
            seed_atoms=_seed_atoms(10),
            calculator_spec=spec,
            config={
                "md_kwargs": {
                    "steps": 50,
                    "structure_selection_kwargs": {"num_of_md_starts": 3},
                }
            },
            base_name="al_loop_0",
            name="md",
            hpc=hpc,
            max_time="1H",
        )

    assert mock_submit_n.call_args.args[0] is run_md_lammps_with_spec
    assert len(mock_submit_n.call_args.args[1]) == 3
    job_hpc = mock_remote_info.call_args.args[0]["hpc"]
    assert job_hpc["pre_cmds"] == ["source /v/bin/activate", "module load lammps"]
    assert hpc["pre_cmds"] == ["source /v/bin/activate"]  # the profile is untouched
    assert len(result) == 3
