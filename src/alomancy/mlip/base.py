"""ALomancyTrainer: the generic base of every MLIP trainer backend.

A backend (``mlip/mace/trainer.py``'s ``MaceTrainer``,
``mlip/sevennet/trainer.py``'s ``SevenNetTrainer``) subclasses ``ALomancyTrainer``, declares its settings as class attributes
and implements three methods:

- ``fit(...)``: train one model, return the model file's path (or None);
- ``model_path(fit_dir)``: where ``fit`` puts that file;
- ``get_calculator(model_path, *, device=None)``: an ASE calculator for a
  trained model. Structure generators never call it directly: they get a
  ``CalculatorSpec`` (trainer name, config, model path) and ``build()`` it
  where the calculator is needed, so exploration always uses the MLIP that
  ``training.trainer`` trained.

Everything else is shared and lives here: the standard ``train`` entry
point, resolving the per-element isolated-atom energies, evaluating the
model on every split (``{split}_pred.xyz`` + ``evaluation_metrics.json``),
restart checks and clean-up. A backend may also implement
``training_history`` so its per-epoch errors reach the training-curve plots
and the loop report (``TrainingHistory``).

``train`` always takes the three split paths and the seed and returns the
model's path, or None if no model was produced. Metrics are not returned:
the workflow reads them back from ``evaluation_metrics.json``
(``read_existing_result``), checksum-verified, on every path.

ExPyRe pickles remote functions by reference, so the remote worker is the
module-level ``run_training``, never a method: it receives only plain data
(the trainer's registry name, its config dict, paths, the seed) and builds
the trainer on the remote node. Register a trainer with
``register("mlip_trainer", "<name>", "<module>", trainer_class="<Class>")``.
"""

import logging
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import polars as pl
from ase import Atoms
from ase.io import read, write

from alomancy.mlip.evaluation import (
    _voigt_stress,
    prediction_metrics,
    read_evaluation,
    save_evaluation,
)
from alomancy.utils.clean_structures import (
    drop_unwritable_info,
    recover_swallowed_model_energy,
)

logger = logging.getLogger(__name__)

EVALUATION_FILENAME = "evaluation_metrics.json"
_SPLITS = ("train", "valid", "test")


@dataclass
class TrainingHistory:
    """Per-epoch training errors of one fit, in one backend-independent form,
    so the training-curve plots and the loop report never need to know a
    backend's log file names or formats.

    ``frame`` has one row per epoch per split: columns ``epoch``, ``split``
    ("train" or "valid"), and whichever of ``loss``, ``mae_e_per_atom``
    (eV/atom) and ``mae_f`` (eV/Å) the backend records. The two optional
    markers are drawn as vertical lines: ``stage_two_epoch`` (e.g. MACE's
    SWA start) and ``selected_epoch`` (the epoch whose weights were kept).
    """

    frame: pl.DataFrame
    stage_two_epoch: int | None = None
    selected_epoch: int | None = None


def isolated_atom_reference_energies_by_z(
    energies: dict, setting_name: str
) -> dict[int, float]:
    """{element symbol or atomic number: energy (eV)} -> {atomic number:
    energy}, rejecting unknown keys and non-finite values. *setting_name*
    names the config setting in error messages."""
    from ase.data import atomic_numbers

    converted: dict[int, float] = {}
    for key, energy in energies.items():
        if isinstance(key, str) and key in atomic_numbers:
            z = atomic_numbers[key]
        elif isinstance(key, int) and not isinstance(key, bool) and key > 0:
            z = key
        elif isinstance(key, str) and key.isdigit() and int(key) > 0:
            z = int(key)
        else:
            raise ValueError(
                f"{setting_name} key {key!r} is not an element symbol or atomic number."
            )
        value = float(energy)
        if not np.isfinite(value):
            raise ValueError(f"{setting_name}[{key!r}] is not finite: {energy!r}.")
        converted[z] = value
    return converted


class ALomancyTrainer(ABC):
    """Generic MLIP trainer; see the module docstring."""

    #: Registry name (training.trainer).
    NAME: ClassVar[str] = ""
    #: training.<KWARGS_KEY> holds the backend's own settings.
    KWARGS_KEY: ClassVar[str] = ""
    #: Defaults for training.<KWARGS_KEY>; shown in the config summary.
    KWARGS_DEFAULTS: ClassVar[dict[str, Any]] = {}
    #: The backend setting holding the per-element isolated-atom reference
    #: energies (MACE "E0s", SevenNet "isolated_atom_reference_energies");
    #: None if not needed.
    ISOLATED_ATOM_ENERGIES_KWARG: ClassVar[str | None] = None

    def __init__(self, config: dict, name: str = "training") -> None:
        """*config* is the workflow's ``training`` section; *name* is the
        fit directory's parent name, used by backends in file names."""
        self.config = config
        self.name = name
        self.kwargs: dict[str, Any] = {
            **self.KWARGS_DEFAULTS,
            **(config.get(self.KWARGS_KEY) or {}),
        }

    # -- What a backend implements ------------------------------------------

    @abstractmethod
    def fit(
        self,
        train_path: Path,
        valid_path: Path | None,
        test_path: Path,
        seed: int,
        fit_dir: Path,
        *,
        isolated_atom_energies: Any,
        elements: list[str] | None = None,
    ) -> Path | None:
        """Train one model into *fit_dir*; return the model file (or None).

        Paths are absolute. *isolated_atom_energies* is already resolved and
        formatted for the backend (see resolve_isolated_atom_energies), or
        None when nothing was given and the backend should fall back to its
        own behaviour. *elements* is general.elements (None when unknown),
        for a backend that needs the element set up front."""

    @abstractmethod
    def model_path(self, fit_dir: Path) -> Path:
        """Where fit() writes the model that evaluation, MD and prediction use."""

    @abstractmethod
    def get_calculator(
        self, model_path: str | Path, *, device: str | None = None
    ) -> Any:
        """An ASE calculator for a trained model, on *device* (None: the
        backend's own choice). Called in remote jobs (evaluation, MD,
        EZGA, prediction), and in the driver process by EZGA with
        ezga_kwargs.local."""

    # -- Overridable, with generic defaults ----------------------------------

    #: Top-level packages the backend imports (checked at construction by
    #: check_trainer_installed); a backend lives in its own install
    #: (alomancy[mace], alomancy[sevennet]).
    REQUIRES: ClassVar[tuple[str, ...]] = ()
    #: The extra that installs REQUIRES (``pip install 'alomancy[<extra>]'``).
    INSTALL_EXTRA: ClassVar[str | None] = None

    #: training.torchsim_kwargs.dtype values this trainer's torch-sim model
    #: supports (checked at construction by torchsim_engine.validate_engine).
    TORCHSIM_DTYPES: tuple[str, ...] = ("float32", "float64")

    def get_torchsim_model(
        self,
        model_path: str | Path,
        *,
        device: str | None = None,
        dtype: str | None = None,
        compute_stress: bool = False,
    ) -> Any:
        """A torch-sim ``ModelInterface`` for a trained model
        (``training.engine: torchsim``, ``mlip/torchsim_engine.py``), on
        *device* (None: the backend's choice) in *dtype* ("float32" /
        "float64"; None: the backend's). Backends without one keep this
        default, and choosing the engine for them raises at construction."""
        raise NotImplementedError(
            f"The {self.NAME!r} trainer has no torch-sim model; "
            "use training.engine: ase."
        )

    def get_lammps_mliap_model(
        self, model_path: str | Path, *, cueq: bool = False
    ) -> Any:
        """The backend's own LAMMPS ML-IAP model object (an ``MLIAPUnified``)
        for a trained model, for ``lammps.mliap.load_unified``
        (``training.engine: lammps``, ``mlip/lammps_engine.py``). It must
        name its elements in ``element_types``. *cueq*: cuEquivariance
        kernels. Backends without one keep this default, and choosing the
        engine for them raises at construction."""
        raise NotImplementedError(
            f"The {self.NAME!r} trainer has no LAMMPS ML-IAP model; "
            "use training.engine: ase or torchsim."
        )

    def deployable_model_path(self, fit_dir: Path) -> Path | None:
        """The file copied to results/best_model/ (None: don't update it)."""
        path = self.model_path(fit_dir)
        return path if path.exists() else None

    def cleanup_paths(self, fit_dir: Path) -> list[Path]:  # noqa: ARG002
        """Files or directories to delete once a fit is finished."""
        return []

    def format_isolated_atom_energies(self, energies: dict) -> Any:
        """Convert a resolved {symbol or Z: eV} dict to the backend's format."""
        return energies

    def report_section(self, stats: dict, **kwargs: Any) -> Any:  # noqa: ARG002
        """This trainer's loop-report section (analysis/report); None = none."""
        return None

    def training_history(
        self,
        fit_dir: Path,  # noqa: ARG002
        seed: int,  # noqa: ARG002
    ) -> TrainingHistory | None:
        """The fit's per-epoch errors, read from wherever the backend logs
        them; None when there is nothing to read (no training curves)."""
        return None

    def effective_kwargs(self) -> dict[str, Any]:
        """The fully resolved backend settings, for the config summary."""
        effective = dict(self.kwargs)
        key = self.ISOLATED_ATOM_ENERGIES_KWARG
        if key and key not in effective:
            effective[key] = "<resolved at train time from IsolatedAtom structures>"
        return effective

    # -- Shared behaviour ------------------------------------------------------

    def resolve_isolated_atom_energies(
        self,
        elements: list[str] | None,
        isolated_atom_energies: dict[str, float] | None,
    ) -> Any:
        """The per-element isolated-atom energies to train with.

        1. The backend setting (``<KWARGS_KEY>.<ISOLATED_ATOM_ENERGIES_KWARG>``,
           e.g. ``mace_kwargs.E0s``) wins. A string (e.g. "average", a .json
           path) passes through untouched.
        2. Otherwise the database's IsolatedAtom energies.
        3. Neither, while *elements* is given: ValueError, before training.

        A dict must cover every element in *elements* (by symbol or atomic
        number). Returns None when the backend doesn't use these energies,
        or when there is nothing to pass and no *elements* to check.
        """
        key = self.ISOLATED_ATOM_ENERGIES_KWARG
        if key is None:
            return None
        energies = self.kwargs.get(key)
        if energies is None:
            if isolated_atom_energies:
                energies = dict(isolated_atom_energies)
            elif elements:
                raise ValueError(
                    f"{self.KWARGS_KEY}.{key} is not set, and no IsolatedAtom "
                    "structures with REF_energy were found in the GlobalDatabase "
                    f"to default it from. Either set {key} explicitly in "
                    f"{self.KWARGS_KEY} (e.g. an {{element: energy}} dict), or "
                    "make sure IsolatedAtom structures for every element in "
                    f"general.elements ({elements}) have been DFT-evaluated first."
                )
            else:
                return None
        if not isinstance(energies, dict):
            return energies
        if elements:
            from ase.data import atomic_numbers

            missing = [
                el
                for el in elements
                if el not in energies and atomic_numbers.get(el) not in energies
            ]
            if missing:
                raise ValueError(
                    f"{self.KWARGS_KEY}.{key} is missing an entry for element(s) "
                    f"{missing} (from general.elements={elements}). These "
                    "reference energies can't be inferred by the model -- add "
                    f"them to {self.KWARGS_KEY}.{key}, or make sure an "
                    "IsolatedAtom structure for each element has been "
                    "DFT-evaluated into the GlobalDatabase."
                )
        return self.format_isolated_atom_energies(energies)

    def train(
        self,
        train_path: str | Path,
        valid_path: str | Path | None,
        test_path: str | Path,
        seed: int,
        *,
        fit_dir: str | Path,
        elements: list[str] | None = None,
        isolated_atom_energies: dict[str, float] | None = None,
    ) -> str | None:
        """Train, evaluate and tidy up one model. Returns the model's path,
        or None if no model was produced."""
        fit_dir = Path(fit_dir).resolve()
        fit_dir.mkdir(parents=True, exist_ok=True)
        train_file = Path(train_path).resolve()
        test_file = Path(test_path).resolve()
        valid_file = Path(valid_path).resolve() if valid_path else None
        for path in (train_file, test_file, valid_file):
            if path is not None and not path.exists():
                raise FileNotFoundError(f"Split file not found: {path}.")

        energies = self.resolve_isolated_atom_energies(elements, isolated_atom_energies)
        model = self.fit(
            train_file,
            valid_file,
            test_file,
            seed,
            fit_dir,
            isolated_atom_energies=energies,
            elements=elements,
        )
        if model is None or not Path(model).exists():
            logger.warning("No model produced in %s.", fit_dir)
            return None
        splits = {"train": train_file, "test": test_file}
        if valid_file is not None:
            splits["valid"] = valid_file
        self.evaluate(Path(model), splits, fit_dir)
        self.cleanup(fit_dir)
        return str(model)

    def evaluate(
        self, model_path: Path, splits: dict[str, Path], fit_dir: Path
    ) -> dict:
        """Predict every structure of every split with the trained model,
        write ``{split}_pred.xyz`` (``model_energy``, ``model_forces`` and,
        where DFT stress exists, ``model_stress``) and record the metrics in
        evaluation_metrics.json together with the model's checksum.

        Per-structure failures are counted, not fatal; the first one is
        logged with its traceback. Returns {split: metrics}.
        """
        from alomancy.mlip.torchsim_engine import (
            resolve_engine,
            resolve_torchsim_kwargs,
            static_predict,
        )

        torchsim = resolve_engine(self.config) == "torchsim"
        try:
            if torchsim:
                ts_kwargs = resolve_torchsim_kwargs(self.config)
                model = self.get_torchsim_model(
                    model_path, dtype=ts_kwargs["dtype"], compute_stress=True
                )
            else:
                calc = self.get_calculator(model_path)
        except Exception as exc:
            logger.warning("Could not load %s for evaluation: %s", model_path, exc)
            return {}

        split_results: dict[str, dict] = {}
        for tag, xyz_path in splits.items():
            try:
                atoms_list = list(read(xyz_path, ":", format="extxyz"))
            except Exception as exc:
                logger.debug("Could not read %s for evaluation: %s", xyz_path, exc)
                continue
            prepared = []
            for atoms in atoms_list:
                # Inputs written by older versions can carry an empty info
                # value that would swallow model_energy in the pred file.
                a = drop_unwritable_info(atoms.copy())
                a.info.pop("model_energy", None)
                a.info.pop("model_stress", None)
                a.arrays.pop("model_forces", None)
                prepared.append(a)
            # torch-sim: the whole split in batches, one result (or the
            # exception that structure raised) per structure.
            batched = (
                static_predict(
                    model,
                    prepared,
                    ts_kwargs["max_atoms_per_batch"],
                    with_stress=True,
                )
                if torchsim
                else None
            )
            out = []
            n_ok = n_failed = n_no_stress = 0
            for k, (atoms, a) in enumerate(zip(atoms_list, prepared, strict=True)):
                try:
                    if batched is not None:
                        result = batched[k]
                        if isinstance(result, Exception):
                            raise result
                        a.info["model_energy"] = float(result["energy"])
                        a.arrays["model_forces"] = result["forces"]
                        n_ok += 1
                        if "REF_stresses" in a.info:
                            if "stress" in result:
                                a.info["model_stress"] = result["stress"]
                            else:
                                n_no_stress += 1
                    else:
                        a.calc = calc
                        a.info["model_energy"] = float(a.get_potential_energy())
                        a.arrays["model_forces"] = a.get_forces()
                        n_ok += 1
                        # Only where DFT stress exists, and never fatal (e.g.
                        # non-periodic cells have none).
                        if "REF_stresses" in a.info:
                            try:
                                a.info["model_stress"] = a.get_stress()
                            except Exception:
                                n_no_stress += 1
                except Exception as exc:
                    n_failed += 1
                    if n_failed == 1:
                        logger.warning(
                            "Prediction failed for structure %d/%d (config_type=%s): %s",
                            n_ok + n_failed,
                            len(atoms_list),
                            atoms.info.get("config_type"),
                            exc,
                            exc_info=True,
                        )
                    else:
                        # The same failure on every structure would flood the
                        # log; the summary line below still gives the count.
                        logger.debug(
                            "Prediction failed for structure %d/%d: %s",
                            n_ok + n_failed,
                            len(atoms_list),
                            exc,
                        )
                finally:
                    # Keep only the explicit model_* fields: ASE would also
                    # try to write the calculator's results, some of which
                    # aren't per-atom and break extxyz writing.
                    a.calc = None
                out.append(a)
            if n_no_stress:
                logger.info(
                    "%s predictions: model stress unavailable for %d structure(s).",
                    tag,
                    n_no_stress,
                )
            if n_failed:
                logger.warning(
                    "%s predictions: %d succeeded, %d failed out of %d structures.",
                    tag,
                    n_ok,
                    n_failed,
                    len(atoms_list),
                )
            try:
                write(fit_dir / f"{tag}_pred.xyz", out, format="extxyz")
            except Exception as exc:
                logger.warning("Failed to write %s_pred.xyz: %s", tag, exc)
            try:
                split_results[tag] = prediction_metrics(out)
            except ValueError as exc:
                split_results[tag] = {
                    "complete": False,
                    "reason": str(exc),
                    "n_structures": len(out),
                }
        save_evaluation(fit_dir, model_path, split_results)
        return split_results

    def cleanup(self, fit_dir: Path) -> None:
        """Delete cleanup_paths(fit_dir); failures are logged, never raised."""
        for path in self.cleanup_paths(fit_dir):
            if not path.exists():
                continue
            try:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                logger.info("Removed %s after a finished fit.", path)
            except OSError as exc:
                logger.warning("Failed to remove %s: %s", path, exc)

    def output_paths(self, fit_dir: Path) -> list[Path]:
        """Files that exist once a fit has genuinely finished: the model and
        its evaluation. Used by the workflow's restart checks."""
        return [self.model_path(fit_dir), fit_dir / EVALUATION_FILENAME]

    def read_existing_result(self, fit_dir: Path) -> tuple[str, str | None, dict]:
        """(model_path, deployable_model_path or None, {split: metrics}) for
        a finished fit, every split checksum-verified against the model
        (read_evaluation). Raises ValueError if no split verifies."""
        metrics: dict = {}
        for split in _SPLITS:
            try:
                metrics[split], _ = read_evaluation(fit_dir, split)
            except (FileNotFoundError, KeyError, ValueError):
                continue
        if not metrics:
            raise ValueError(
                f"No valid checkpoint-verified evaluation found for {fit_dir} -- "
                "cannot reconstruct a cached result."
            )
        deployable = self.deployable_model_path(fit_dir)
        return (
            str(self.model_path(fit_dir)),
            str(deployable) if deployable is not None else None,
            metrics,
        )


@dataclass(frozen=True)
class CalculatorSpec:
    """How to build the calculator of one trained model: which trainer
    (registry name and config) and which model file. Plain data, so it can
    be pickled into a remote job (a live, possibly GPU-resident calculator
    can't); ``build()`` there asks the trainer for the calculator."""

    trainer: str
    trainer_config: dict
    model_path: str

    def build(self, device: str | None = None) -> Any:
        trainer = get_trainer(self.trainer, self.trainer_config)
        if device is None:
            return trainer.get_calculator(self.model_path)
        return trainer.get_calculator(self.model_path, device=device)

    @property
    def engine(self) -> str:
        """training.engine of the trainer config ("ase", "torchsim" or
        "lammps")."""
        from alomancy.mlip.torchsim_engine import resolve_engine

        return resolve_engine(self.trainer_config)

    def build_lammps_mliap(self) -> Any:
        """The model's LAMMPS ML-IAP object, on the node, with
        training.lammps_kwargs.cueq."""
        from alomancy.mlip.lammps_engine import resolve_lammps_kwargs

        trainer = get_trainer(self.trainer, self.trainer_config)
        return trainer.get_lammps_mliap_model(
            self.model_path, cueq=resolve_lammps_kwargs(self.trainer_config)["cueq"]
        )

    def build_torchsim(self, *, compute_stress: bool = False) -> Any:
        """The model's torch-sim ModelInterface, on the node, with
        training.torchsim_kwargs.dtype (None: the trainer's own)."""
        from alomancy.mlip.torchsim_engine import resolve_torchsim_kwargs

        trainer = get_trainer(self.trainer, self.trainer_config)
        return trainer.get_torchsim_model(
            self.model_path,
            dtype=resolve_torchsim_kwargs(self.trainer_config)["dtype"],
            compute_stress=compute_stress,
        )


def get_trainer(name: str, config: dict, fit_name: str = "training") -> ALomancyTrainer:
    """The trainer registered as *name* (training.trainer), built for *config*."""
    from alomancy.registry import resolve

    trainer_class: type[ALomancyTrainer] = resolve("mlip_trainer", name).trainer_class
    return trainer_class(config, name=fit_name)


def _is_installed(package: str) -> bool:
    """Whether *package* is a real installed package. A directory of that
    name on sys.path without an __init__.py (a source checkout next to the
    working directory, say) is a namespace package with no origin: not an
    install."""
    import importlib.util

    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return False
    return spec is not None and spec.origin not in (None, "namespace")


def installed_trainers() -> list[str]:
    """The registered trainers whose REQUIRES are installed here, in
    registration order (MACE first)."""
    from alomancy.registry import registered, resolve

    return [
        name
        for name in registered("mlip_trainer")
        if all(
            _is_installed(p)
            for p in resolve("mlip_trainer", name).trainer_class.REQUIRES
        )
    ]


def check_trainer_installed(name: str) -> None:
    """Raise ValueError naming the install command when the packages the
    *name* trainer needs (its REQUIRES) are missing. Called at workflow
    construction: a run never starts on a backend that can't train."""
    from alomancy.registry import resolve

    trainer_class: type[ALomancyTrainer] = resolve("mlip_trainer", name).trainer_class
    missing = [p for p in trainer_class.REQUIRES if not _is_installed(p)]
    if missing:
        extra = trainer_class.INSTALL_EXTRA
        how = (
            f"pip install 'alomancy[{extra}]'"
            if extra
            else f"install {', '.join(missing)}"
        )
        raise ValueError(
            f"training.trainer: {name!r} needs {missing}, which this Python "
            f"environment doesn't have. Each backend lives in its own install: "
            f"{how} (in a separate environment from other backends), or choose "
            f"a trainer this environment has: {installed_trainers() or 'none'}."
        )


def run_training(
    trainer: str,
    config: dict,
    train_atoms_path: str,
    valid_atoms_path: str | None,
    test_atoms_path: str,
    seed: int,
    *,
    fit_dir: str,
    fit_name: str = "training",
    elements: list[str] | None = None,
    isolated_atom_energies: dict[str, float] | None = None,
) -> str | None:
    """The remote worker the workflow submits once per fit: builds the
    trainer by registry name on the remote node and runs its train()."""
    return get_trainer(trainer, config, fit_name).train(
        train_atoms_path,
        valid_atoms_path,
        test_atoms_path,
        seed,
        fit_dir=fit_dir,
        elements=elements,
        isolated_atom_energies=isolated_atom_energies,
    )


def read_prediction_file(path: Path) -> list[Atoms]:
    """Every structure of a ``{split}_pred.xyz``, with model energies that
    older files lost to the empty-value extxyz bug recovered (one warning
    per file). Raises what ``ase.io.read`` raises."""
    atoms_list = list(read(path, ":", format="extxyz"))
    recovered = sum(recover_swallowed_model_energy(a) for a in atoms_list)
    if recovered:
        logger.warning(
            "Recovered model_energy for %d of %d structure(s) in %s (a file "
            "written before ALomancy 1.0.2, whose extxyz header had swallowed it).",
            recovered,
            len(atoms_list),
            path,
            extra={
                "event": "predictions_recovered",
                "data": {"file": str(path), "n": recovered, "of": len(atoms_list)},
            },
        )
    return atoms_list


def read_predictions(fit_dir: Path) -> dict[int, dict]:
    """Per-structure predictions from a fit's train_pred.xyz/test_pred.xyz,
    as {global_db_id: {"energy": float, "forces": list[, "stress": list]}}
    ("stress", Voigt 6 in eV/Å^3, only where the model predicted it);
    {} if none."""
    preds: dict[int, dict] = {}
    for tag in ("train", "test"):
        xyz = fit_dir / f"{tag}_pred.xyz"
        if not xyz.exists():
            continue
        try:
            atoms_list = read_prediction_file(xyz)
        except Exception as exc:
            logger.warning("Failed to read %s: %s", xyz, exc)
            continue
        n_skipped = 0
        for atoms in atoms_list:
            gid = atoms.info.get("global_db_id")
            if gid is None or "model_energy" not in atoms.info:
                n_skipped += 1
                continue
            forces = atoms.arrays.get("model_forces")
            preds[int(gid)] = {
                "energy": float(atoms.info["model_energy"]),
                "forces": np.asarray(forces).tolist() if forces is not None else [],
            }
            stress = _voigt_stress(atoms.info.get("model_stress"))
            if stress is not None:
                preds[int(gid)]["stress"] = stress.tolist()
        if n_skipped:
            logger.warning(
                "%d of %d structure(s) in %s have no model_energy or "
                "global_db_id; they are left out of the parity plots.",
                n_skipped,
                len(atoms_list),
                xyz,
                extra={
                    "event": "predictions_unreadable",
                    "data": {"file": str(xyz), "n": n_skipped, "of": len(atoms_list)},
                },
            )
    return preds
