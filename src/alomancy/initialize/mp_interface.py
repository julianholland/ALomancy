import itertools
import logging
import os

from alomancy.utils.dft_utils import RELAX_CELL_KEY

logger = logging.getLogger(__name__)


def retrieve_mp_material_docs(
    elements: list,
    max_energy_above_hull: float,
    max_num_atoms: int,
) -> list:
    from mp_api.client import MPRester

    mp_api_key = os.getenv("MP_API_KEY")
    if not mp_api_key:
        raise ValueError(
            "MP_API_KEY environment variable not set. Please set it to your Materials Project API key."
        )
    element_permutations = []
    for i in range(len(elements)):
        n_elements = list(itertools.combinations(elements, i + 1))
        element_permutations.extend(n_elements)

    docs_list = []
    for el in element_permutations:
        logger.info(
            "Retrieving structures from Materials Project: elements=%s, hull_cutoff=%.2f eV, max_atoms=%d",
            el,
            max_energy_above_hull,
            max_num_atoms,
        )

        with MPRester(mp_api_key) as mpr:
            # Restrict to the fields docs_to_atoms actually reads (structure,
            # energy_above_hull) plus material_id. Requesting all_fields (the client default)
            # pulls in the full SummaryDoc, including sub-models like
            # bandstructure whose schema the live MP API and the installed
            # mp_api client version can drift out of sync on — a missing
            # field there raises a pydantic ValidationError and kills the
            # whole fetch even though we never use that data.
            docs = mpr.materials.summary.search(
                elements=el,
                num_elements=len(el),
                energy_above_hull=(0, max_energy_above_hull),
                # 1, not 2: elemental ground states often have a 1-atom
                # primitive cell (fcc Pt, mp-126), which a lower bound of 2
                # silently excluded.
                num_sites=(1, max_num_atoms),
                fields=["material_id", "structure", "energy_above_hull"],
            )
            docs_list.extend(docs)

    return docs_list


def docs_to_atoms(docs: list) -> list:
    """One Atoms per MP summary doc, with ``info["mp_id"]`` (the material
    id: external property validation fetches MP references by it) and
    ``info["mp_energy_above_hull"]`` (eV/atom; surface initialisation picks
    its bulk structures by it)."""
    from pymatgen.io.ase import AseAtomsAdaptor

    toatoms = AseAtomsAdaptor()
    atoms_list = []
    for doc in docs:
        atoms = toatoms.get_atoms(doc.structure, msonable=False)
        atoms.info["mp_id"] = str(doc.material_id)
        e_hull = getattr(doc, "energy_above_hull", None)
        if e_hull is not None:
            atoms.info["mp_energy_above_hull"] = float(e_hull)
        atoms_list.append(atoms)

    return atoms_list


def atoms_list_from_mp(
    elements: list,
    max_energy_above_hull: float,
    max_num_atoms: int,
    relax_structures: bool = False,
) -> list:
    docs = retrieve_mp_material_docs(elements, max_energy_above_hull, max_num_atoms)
    atoms_list = docs_to_atoms(docs)
    for atoms in atoms_list:
        atoms.info["config_type"] = "init_MP"
        atoms.info["needs_relaxation"] = relax_structures
        # The cell relaxes too: MP's PBE lattice is not this run's.
        atoms.info[RELAX_CELL_KEY] = relax_structures

    return atoms_list


if __name__ == "__main__":
    elements = ["C", "Na", "O"]
    max_energy_above_hull = 0.1
    max_num_atoms = 20
    atoms_list = atoms_list_from_mp(elements, max_energy_above_hull, max_num_atoms)
    logger.info("Retrieved %d structures from Materials Project.", len(atoms_list))
