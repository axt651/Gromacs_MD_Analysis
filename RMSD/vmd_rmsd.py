from vmd import molecule
import numpy as np
from vmd import atomsel
import sys


def calc_receptor_rmsd_vmd(pdb_file, dcd_file, align_type='receptor'):
    top_pdb = molecule.load('pdb', pdb_file)
    full_TMs = atomsel("resid 11 to 51 58 to 86 93 to 127 136 to 161 192 to 224 295 to 298 310 to 347 and name CA and chain R")
    ref_TMs = atomsel("resid 11 to 51 58 to 86 93 to 127 136 to 161 192 to 224 295 to 298 310 to 347 and name CA and chain R")
    ref_whole = atomsel("all")
    ref_ligand = atomsel("(resname LIG or resname LIG2) and chain Z and not hydrogen")
    whole = atomsel("all")
    ligand = atomsel("(resname LIG or resname LIG2) and chain Z and not hydrogen")

    # TODO: Verify these residue numbers for RECEPTOR motifs
    ref_npxxy_motif = atomsel("resid 334 335 336 337 338 and not hydrogen and chain R")
    npxxy_motif = atomsel("resid 334 335 336 337 338 and not hydrogen and chain R")

    ref_pif_motif = atomsel("resid 246 157 291 and not hydrogen and chain R")
    pif_motif = atomsel("resid 246 157 291 and not hydrogen and chain R")

    ref_dry_motif = atomsel("resid 166 167 168 and not hydrogen and chain R")
    dry_motif = atomsel("resid 166 167 168 and not hydrogen and chain R")

    ref_chainA = atomsel("name CA and chain A")
    chainA = atomsel("name CA and chain A")

    ref_chainB = atomsel("name CA and chain B")
    chainB = atomsel("name CA and chain B")

    ref_chainC = atomsel("name CA and chain C")
    chainC = atomsel("name CA and chain C")

    if isinstance(dcd_file, list):
        for dcd in dcd_file:
            molecule.read(top_pdb, "dcd", dcd, stride=1, waitfor=-1)
    else:
        molecule.read(top_pdb, "dcd", dcd_file, stride=1, waitfor=-1)
    num_steps = molecule.numframes(top_pdb)

    # Check which selections exist
    has_npxxy = len(ref_npxxy_motif.get('index')) > 0
    has_pif = len(ref_pif_motif.get('index')) > 0
    has_dry = len(ref_dry_motif.get('index')) > 0
    has_chainA = len(ref_chainA.get('index')) > 0
    has_chainB = len(ref_chainB.get('index')) > 0
    has_chainC = len(ref_chainC.get('index')) > 0

    full_system_RMSD = []
    receptor_RMSD = []
    ligand_RMSD = []
    npxxy_RMSD = []
    pif_RMSD = []
    dry_RMSD = []
    chainA_RMSD = []
    chainB_RMSD = []
    chainC_RMSD = []

    for t in range(1, num_steps):
        full_TMs.frame = t
        whole.frame = t
        ligand.frame = t

        if has_npxxy:
            npxxy_motif.frame = t
        if has_pif:
            pif_motif.frame = t
        if has_dry:
            dry_motif.frame = t
        if has_chainA:
            chainA.frame = t
        if has_chainB:
            chainB.frame = t
        if has_chainC:
            chainC.frame = t

        ref_TMs.frame = 0
        ref_whole.frame = 0
        ref_ligand.frame = 0

        if has_npxxy:
            ref_npxxy_motif.frame = 0
        if has_pif:
            ref_pif_motif.frame = 0
        if has_dry:
            ref_dry_motif.frame = 0
        if has_chainA:
            ref_chainA.frame = 0
        if has_chainB:
            ref_chainB.frame = 0
        if has_chainC:
            ref_chainC.frame = 0

        full_TMs.update()
        ref_TMs.update()
        whole.update()
        ref_whole.update()
        ligand.update()
        ref_ligand.update()

        if has_npxxy:
            npxxy_motif.update()
            ref_npxxy_motif.update()
        if has_pif:
            pif_motif.update()
            ref_pif_motif.update()
        if has_dry:
            dry_motif.update()
            ref_dry_motif.update()
        if has_chainA:
            chainA.update()
            ref_chainA.update()
        if has_chainB:
            chainB.update()
            ref_chainB.update()
        if has_chainC:
            chainC.update()
            ref_chainC.update()

        if align_type == 'receptor' and len(full_TMs.get('index')) > 0:
            mat = full_TMs.fit(ref_TMs)
            whole.move(mat)
        elif align_type == 'all' and len(whole.get('index')) > 0:
            mat = whole.fit(ref_whole)
            whole.move(mat)
        else:
            if align_type not in ['receptor', 'all']:
                print('unknown align type')

        full_system_RMSD.append(whole.rmsd(ref_whole) if len(whole.get('index')) > 0 else 0.0)
        receptor_RMSD.append(full_TMs.rmsd(ref_TMs) if len(full_TMs.get('index')) > 0 else 0.0)
        ligand_RMSD.append(ligand.rmsd(ref_ligand) if len(ligand.get('index')) > 0 else 0.0)

        if has_npxxy:
            npxxy_RMSD.append(npxxy_motif.rmsd(ref_npxxy_motif))
        else:
            npxxy_RMSD.append(0.0)

        if has_pif:
            pif_RMSD.append(pif_motif.rmsd(ref_pif_motif))
        else:
            pif_RMSD.append(0.0)

        if has_dry:
            dry_RMSD.append(dry_motif.rmsd(ref_dry_motif))
        else:
            dry_RMSD.append(0.0)

        # Chain A - align to chain A, calculate chain A RMSD (only if chain exists)
        if has_chainA:
            matA = chainA.fit(ref_chainA)
            chainA_temp = atomsel("name CA and chain A")
            chainA_temp.frame = t
            chainA_temp.update()
            chainA_temp.move(matA)
            chainA_RMSD.append(chainA_temp.rmsd(ref_chainA))
        else:
            chainA_RMSD.append(0.0)

        # Chain B - align to chain B, calculate chain B RMSD (only if chain exists)
        if has_chainB:
            matB = chainB.fit(ref_chainB)
            chainB_temp = atomsel("name CA and chain B")
            chainB_temp.frame = t
            chainB_temp.update()
            chainB_temp.move(matB)
            chainB_RMSD.append(chainB_temp.rmsd(ref_chainB))
        else:
            chainB_RMSD.append(0.0)

        # Chain C - align to chain C, calculate chain C RMSD (only if chain exists)
        if has_chainC:
            matC = chainC.fit(ref_chainC)
            chainC_temp = atomsel("name CA and chain C")
            chainC_temp.frame = t
            chainC_temp.update()
            chainC_temp.move(matC)
            chainC_RMSD.append(chainC_temp.rmsd(ref_chainC))
        else:
            chainC_RMSD.append(0.0)

    # Molecule cleanup
    molecule.delete(top_pdb)

    return (full_system_RMSD, receptor_RMSD, ligand_RMSD, npxxy_RMSD, pif_RMSD, dry_RMSD,
            chainA_RMSD, chainB_RMSD, chainC_RMSD)


def calc_receptor_rmsd_vmd_last_frame(pdb_file, dcd_file, align_type='receptor'):
    top_pdb = molecule.load('pdb', pdb_file)
    full_TMs = atomsel("resid 11 to 51 58 to 86 93 to 127 136 to 161 192 to 224 295 to 298 310 to 347 and name CA and chain R")
    ref_TMs = atomsel("resid 11 to 51 58 to 86 93 to 127 136 to 161 192 to 224 295 to 298 310 to 347 and name CA and chain R")
    ref_whole = atomsel("all")
    ref_ligand = atomsel("(resname LIG or resname LIG2) and chain Z and not hydrogen")
    whole = atomsel("all")
    ligand = atomsel("(resname LIG or resname LIG2) and chain Z and not hydrogen")

    if isinstance(dcd_file, list):
        for dcd in dcd_file:
            molecule.read(top_pdb, "dcd", dcd, stride=1, waitfor=-1)
    else:
        molecule.read(top_pdb, "dcd", dcd_file, stride=1, waitfor=-1)
    num_steps = molecule.numframes(top_pdb)

    has_full_TMs = len(full_TMs.get('index')) > 0
    has_whole = len(whole.get('index')) > 0
    has_ligand = len(ligand.get('index')) > 0

    full_system_RMSD = []
    receptor_RMSD = []
    ligand_RMSD = []

    for t in range(1, num_steps):
        full_TMs.frame = t
        whole.frame = t
        ligand.frame = t

        ref_TMs.frame = num_steps - 1
        ref_whole.frame = num_steps - 1
        ref_ligand.frame = num_steps - 1

        full_TMs.update()
        ref_TMs.update()
        whole.update()
        ref_whole.update()
        ligand.update()
        ref_ligand.update()

        if align_type == 'receptor' and has_full_TMs:
            mat = full_TMs.fit(ref_TMs)
            whole.move(mat)
        elif align_type == 'all' and has_whole:
            mat = whole.fit(ref_whole)
            whole.move(mat)
        else:
            if align_type not in ['receptor', 'all']:
                print('unknown align type')
                sys.exit()

        full_system_RMSD.append(whole.rmsd(ref_whole) if has_whole else 0.0)
        receptor_RMSD.append(full_TMs.rmsd(ref_TMs) if has_full_TMs else 0.0)
        ligand_RMSD.append(ligand.rmsd(ref_ligand) if has_ligand else 0.0)

    # Molecule cleanup
    molecule.delete(top_pdb)

    return full_system_RMSD, receptor_RMSD, ligand_RMSD
