import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Data


def smiles_to_schnet_data(smiles: str) -> Data:
    """
    Converts a SMILES string to a PyG Data object for SchNet.
    SchNet requires atomic numbers `z` and 3D coordinates `pos`.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Add hydrogens to get proper 3D geometry
    mol = Chem.AddHs(mol)

    # Generate 3D coordinates
    res = AllChem.EmbedMolecule(mol, randomSeed=42)
    if res == -1:
        return None

    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except:
        pass  # Optimization might fail, but coordinates exist

    conf = mol.GetConformer()

    # Extract atomic numbers
    z = torch.tensor([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=torch.long)

    # Extract 3D positions
    pos = torch.tensor(conf.GetPositions(), dtype=torch.float32)

    return Data(z=z, pos=pos)
