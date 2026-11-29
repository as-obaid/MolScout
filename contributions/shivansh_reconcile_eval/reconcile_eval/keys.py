"""Identity keys for a structure: its RDKit canonical SMILES and its InChIKey.

Two structures are the same molecule when their InChIKeys are equal. SMILES text is not compared,
because canonical SMILES can change between RDKit versions, while the InChIKey is fixed by the InChI
standard (Heller et al., 2015). Standard InChI also treats some tautomers as one molecule.

An InChIKey has three blocks. The first, 14 characters, encodes the connectivity: the skeleton
without stereo or protonation. It is the stereo-blind key here, as in MolScout's vote.py and
finalize.py.

A SMILES that RDKit cannot parse has no key. Neither does one with dummy atoms (`*`, `[*:1]`, the
open slots of an R-group core): InChI cannot describe them, and such a structure is not a whole
molecule.

Adapted from MolCensus (src/molcensus/chem.py, Featurizer), without the fingerprints.
"""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, rdBase

CONNECTIVITY_CHARS = 14  # the InChIKey's first block; the same constant as molscout.pipeline.vote


@dataclass(frozen=True)
class Keys:
    """A parsed structure: RDKit canonical SMILES (stereo kept) and the full InChIKey."""

    smiles: str
    inchikey: str

    @property
    def connectivity(self) -> str:
        return connectivity(self.inchikey)


def connectivity(inchikey: str) -> str:
    """The stereo-blind key: the InChIKey's first block."""
    return inchikey[:CONNECTIVITY_CHARS]


def parse(smiles: object) -> Chem.Mol | None:
    """The molecule RDKit reads from `smiles`, or None for empty or unreadable text."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    with rdBase.BlockLogs():  # a bad read is an expected input, not an error to print
        return Chem.MolFromSmiles(smiles.strip())


def has_dummy_atoms(mol: Chem.Mol) -> bool:
    """Whether the structure still has an open slot (`*`, R1, X), so it is not a whole molecule."""
    return any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms())


def keys_for(smiles: object) -> Keys | None:
    """The canonical SMILES and InChIKey of `smiles`, or None when it has none (see the module docstring)."""
    mol = parse(smiles)
    if mol is None or has_dummy_atoms(mol):
        return None
    with rdBase.BlockLogs():  # InChI warns about undefined stereo centres; the key is still valid
        inchikey = Chem.MolToInchiKey(mol)
    if not inchikey:
        return None
    return Keys(smiles=Chem.MolToSmiles(mol), inchikey=inchikey)


def without_stereo(keys: Keys) -> Keys:
    """The same skeleton with every stereo centre and double-bond geometry removed."""
    mol = Chem.MolFromSmiles(keys.smiles)
    Chem.RemoveStereochemistry(mol)
    stripped = keys_for(Chem.MolToSmiles(mol))
    if stripped is None:  # cannot happen for a structure that already had a key
        raise ValueError(f"no InChIKey after removing stereo from {keys.smiles}")
    return stripped
