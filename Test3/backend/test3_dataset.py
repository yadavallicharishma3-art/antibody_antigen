"""Build real and artificially mismatched Test 3 feature matrices.

The amino-acid frequency channel follows Zhang et al. Test 3. Four extra
channels summarize relative SASA, buried/exposed status, contact distance, and
local contact density. DSSP channels are added only when DSSP succeeds for
every selected source structure.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, PDBParser, ShrakeRupley

TEST3_ROOT = Path(__file__).resolve().parents[1]
SHARED_PROJECT = TEST3_ROOT.parent / "abag"
SHARED_BACKEND = SHARED_PROJECT / "backend"
if str(SHARED_BACKEND) not in sys.path:
    sys.path.insert(0, str(SHARED_BACKEND))

from app.structure import (  # noqa: E402
    AA_INDEX_MAP,
    AMINO_3_CODES,
    build_interaction_representation,
    find_intermolecular_contacts,
    get_sidechain_heavy_atoms,
    identify_antibody_cdrs,
    identify_complex_entities,
    normalize_pdb_id,
    parse_structure_file,
)

SOURCE_PAIR_CSV = SHARED_PROJECT / "data" / "processed" / "test3_pair_details.csv"
DEFAULT_METADATA = SHARED_PROJECT / "data" / "abdb" / "abag_split.csv"
DEFAULT_OUTPUT = TEST3_ROOT / "data" / "processed"
CUTOFF_ANGSTROM = 5.0
MAX_ASA = {
    # Theoretical allowed maximum ASA values from Tien et al. (2013), in Å².
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0,
    "CYS": 167.0, "GLN": 225.0, "GLU": 223.0, "GLY": 104.0,
    "HIS": 224.0, "ILE": 197.0, "LEU": 201.0, "LYS": 236.0,
    "MET": 224.0, "PHE": 240.0, "PRO": 159.0, "SER": 155.0,
    "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
BASE_CHANNELS = [
    "paper_normalized_internal_contact_frequency",
    "mean_relative_sasa",
    "buried_residue_fraction",
    "normalized_minimum_contact_distance",
    "normalized_local_contact_density",
]
SS_CHANNELS = ["helix_fraction", "sheet_fraction", "coil_fraction"]
METADATA_COLUMNS = [
    "INSTANCE", "PDB_ID", "Hchain", "Lchain", "agchains", "type",
    "agtypes", "ab_ag_split", "resolution", "method",
    "VH_numbering_list", "VL_numbering_list", "CDRH1", "CDRH2", "CDRH3",
    "CDRL1", "CDRL2", "CDRL3",
]


def _stable_rank(value: str) -> str:
    return hashlib.sha256(("test3-pair-blocks-v1|" + value).encode("utf-8")).hexdigest()


def prepare_pair_details(source_csv: Path = SOURCE_PAIR_CSV, output_csv: Path | None = None) -> Path:
    """Create 240 balanced rows with disjoint two-complex groups.

    Each group has two real pairs and two reciprocal decoys. A group's source
    complexes remain together in one split and one CV fold.
    """
    destination = output_csv or DEFAULT_OUTPUT / "test3_pair_details.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(source_csv, dtype=str).fillna("")
    real = source[source["sample_type"] == "real"].drop_duplicates("antibody_source_instance")
    if len(real) != 120:
        raise ValueError(f"Expected 120 distinct real source complexes; found {len(real)}.")

    train = real[real["split"] == "train"].sort_values("antibody_source_pdb_id").to_dict("records")
    validation = real[real["split"] == "validation"].sort_values("antibody_source_pdb_id").to_dict("records")
    test = real[real["split"] == "test"].sort_values("antibody_source_pdb_id").to_dict("records")
    # Group sizes must be even. Move one source from validation to test.
    test.append(validation.pop())
    source_partitions = {"train": train, "validation": validation, "test": test}
    used_ids: dict[str, set[str]] = {}
    for split_name, rows in source_partitions.items():
        if len(rows) % 2:
            raise ValueError(f"{split_name} source count must be even to make leakage-safe pair groups.")
        used_ids[split_name] = {row["antibody_source_pdb_id"] for row in rows}
    if any(used_ids[a] & used_ids[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("A source PDB appears in more than one split.")

    pair_rows: list[dict[str, Any]] = []
    pair_number = 0
    for split_name, sources in source_partitions.items():
        ranked = sorted(sources, key=lambda row: _stable_rank(row["antibody_source_pdb_id"]))
        for index in range(0, len(ranked), 2):
            pair_number += 1
            left, right = ranked[index:index + 2]
            group_id = f"T3_GROUP_{pair_number:03d}"
            for real_source in (left, right):
                pair_rows.append(_pair_row(real_source, real_source, split_name, group_id, True))
            pair_rows.append(_pair_row(left, right, split_name, group_id, False))
            pair_rows.append(_pair_row(right, left, split_name, group_id, False))

    pair_frame = pd.DataFrame(pair_rows)
    if len(pair_frame) != 240 or pair_frame["label"].value_counts().to_dict() != {1: 120, 0: 120}:
        raise ValueError("Pair construction did not produce 240 balanced samples.")
    pair_frame.to_csv(destination, index=False)
    return destination


def _pair_row(antibody: dict, antigen: dict, split: str, group_id: str, is_real: bool) -> dict[str, Any]:
    ab_instance = antibody["antibody_source_instance"]
    ag_instance = antigen["antibody_source_instance"]
    ab_pdb = antibody["antibody_source_pdb_id"]
    ag_pdb = antigen["antibody_source_pdb_id"]
    if is_real and ab_pdb != ag_pdb:
        raise ValueError("A positive example must use partners from the same source complex.")
    if not is_real and ab_pdb == ag_pdb:
        raise ValueError("A decoy must use partners from different source complexes.")
    return {
        "sample_id": f"REAL_{ab_instance}" if is_real else f"MISMATCH_{ab_instance}__{ag_instance}",
        "sample_type": "real" if is_real else "artificially_mismatched",
        "label": 1 if is_real else 0,
        "split": split,
        "pair_group_id": group_id,
        "antibody_source_instance": ab_instance,
        "antigen_source_instance": ag_instance,
        "antibody_source_pdb_id": ab_pdb,
        "antigen_source_pdb_id": ag_pdb,
        "antibody_type": antibody["antibody_type"],
        "antibody_heavy_chain": antibody["antibody_heavy_chain"],
        "antibody_light_chain": antibody["antibody_light_chain"],
        "antigen_chain_ids": antigen["antigen_chain_ids"],
        "antigen_type": antigen["antigen_type"],
        "antibody_source_structure_in_archive": antibody["antibody_source_structure_in_archive"],
        "antigen_source_structure_in_archive": antigen["antibody_source_structure_in_archive"],
        "pairing_note": (
            "Experimentally documented pair." if is_real else
            "Artificial feature pairing from different complexes; not an observed or proven nonbinding complex."
        ),
    }


def _metadata_fingerprint(metadata_path: Path, pair_csv: Path, archive_path: Path, source_ids: list[str]) -> str:
    metadata_stat = metadata_path.stat()
    pair_hash = hashlib.sha256(pair_csv.read_bytes()).hexdigest()
    archive_stat = archive_path.stat()
    payload = {
        "version": 2,
        "metadata_size": metadata_stat.st_size,
        "metadata_mtime": metadata_stat.st_mtime_ns,
        "pair_csv_sha256": pair_hash,
        "archive_size": archive_stat.st_size,
        "archive_mtime": archive_stat.st_mtime_ns,
        "source_ids": source_ids,
        "cutoff": CUTOFF_ANGSTROM,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _save_checkpoint(path: Path, checkpoint: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(checkpoint, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _residue_key(chain_id: str, residue_number: int, insertion_code: str) -> tuple[str, int, str]:
    return chain_id, int(residue_number), str(insertion_code or " ").strip()


def _bio_residue_sasa(model, partner_chains: list[str]) -> tuple[dict, dict]:
    """Calculate absolute ASA for the complex and for the isolated partner chains."""
    ShrakeRupley(n_points=100).compute(model, level="R")
    complex_asa = {}
    for chain in model:
        for residue in chain:
            if residue.id[0] == " ":
                key = _residue_key(chain.id, residue.id[1], residue.id[2])
                complex_asa[key] = float(getattr(residue, "sasa", 0.0))

    isolated = copy.deepcopy(model)
    for chain in list(isolated):
        if chain.id not in partner_chains:
            isolated.detach_child(chain.id)
    ShrakeRupley(n_points=100).compute(isolated, level="R")
    partner_asa = {}
    for chain in isolated:
        for residue in chain:
            if residue.id[0] == " ":
                key = _residue_key(chain.id, residue.id[1], residue.id[2])
                partner_asa[key] = float(getattr(residue, "sasa", 0.0))
    return complex_asa, partner_asa


def _dssp_assignments(model, cif_path: Path, pdb_id: str, executable: str | None) -> dict | None:
    if not executable:
        return None
    try:
        from Bio.PDB.DSSP import DSSP
        dssp = DSSP(model, str(cif_path), dssp=executable)
        output = {}
        for chain_id, residue_id in dssp.keys():
            code = str(dssp[(chain_id, residue_id)][2]).upper()
            category = "helix" if code in {"H", "G", "I"} else "sheet" if code in {"E", "B"} else "coil"
            output[_residue_key(chain_id, residue_id[1], residue_id[2])] = category
        return output
    except Exception:
        return None


def _pair_distance_features(residue_pairs, local_density: dict, sasa: dict, dssp: dict | None, direction: str) -> dict:
    """Aggregate residue-pair measurements by amino-acid type pair."""
    grouped: dict[tuple[int, int], list[list[float]]] = {}
    residue_rows = []
    all_densities = [float(value) for value in local_density.values()]
    maximum_density = max(all_densities, default=0.0)

    for residue_a, residue_b in residue_pairs:
        atoms_a = get_sidechain_heavy_atoms(residue_a)
        atoms_b = get_sidechain_heavy_atoms(residue_b)
        if not atoms_a or not atoms_b:
            continue
        coords_a = np.asarray([atom.coord for atom in atoms_a], dtype=np.float32)
        coords_b = np.asarray([atom.coord for atom in atoms_b], dtype=np.float32)
        distances = np.linalg.norm(coords_a[:, None, :] - coords_b[None, :, :], axis=2)
        minimum_distance = float(distances.min())
        atom_contacts = int(np.sum(distances <= CUTOFF_ANGSTROM))
        index_a = AA_INDEX_MAP[residue_a.residue_name]
        index_b = AA_INDEX_MAP[residue_b.residue_name]
        aa_pair = (min(index_a, index_b), max(index_a, index_b))
        key_a = _residue_key(residue_a.chain_id, residue_a.residue_number, residue_a.insertion_code)
        key_b = _residue_key(residue_b.chain_id, residue_b.residue_number, residue_b.insertion_code)
        rsa_a = float(sasa[key_a]["relative_sasa"])
        rsa_b = float(sasa[key_b]["relative_sasa"])
        buried_a = float(rsa_a <= 0.20)
        buried_b = float(rsa_b <= 0.20)
        density_a = float(local_density.get(key_a, 0)) / maximum_density if maximum_density else 0.0
        density_b = float(local_density.get(key_b, 0)) / maximum_density if maximum_density else 0.0
        ss_counts = [0.0, 0.0, 0.0]
        if dssp is not None:
            for key in (key_a, key_b):
                ss_category = dssp.get(key, "coil")
                ss_counts[{"helix": 0, "sheet": 1, "coil": 2}[ss_category]] += 0.5
        values = [
            (rsa_a + rsa_b) / 2.0,
            (buried_a + buried_b) / 2.0,
            float(np.clip(1.0 - minimum_distance / CUTOFF_ANGSTROM, 0.0, 1.0)),
            (density_a + density_b) / 2.0,
            *ss_counts,
        ]
        grouped.setdefault(aa_pair, []).append(values)
        for residue, key, rsa, buried, density in (
            (residue_a, key_a, rsa_a, buried_a, density_a),
            (residue_b, key_b, rsa_b, buried_b, density_b),
        ):
            sasa_info = sasa[key]
            residue_rows.append({
                "partner": direction,
                "chain_id": residue.chain_id,
                "residue_number": residue.residue_number,
                "insertion_code": residue.insertion_code.strip(),
                "amino_acid": residue.one_letter_code,
                "absolute_sasa_angstrom2": sasa_info["absolute_sasa"],
                "relative_sasa": rsa,
                "buried_or_exposed": "buried" if buried else "exposed",
                "buried_sasa_angstrom2": sasa_info["buried_sasa"],
                "intrachain_contact_density": local_density.get(key, 0),
                "normalized_local_contact_density": density,
                "secondary_structure": dssp.get(key, "unavailable") if dssp is not None else "unavailable",
                "minimum_intrachain_contact_distance_angstrom": minimum_distance,
                "intrachain_atom_pair_count": atom_contacts,
            })

    means = {key: np.mean(values, axis=0).astype(np.float32) for key, values in grouped.items()}
    return {"means": means, "residue_rows": residue_rows}


def _source_features(cif_path: Path, metadata_row: pd.Series, pdb_id: str, dssp_executable: str | None) -> tuple[np.ndarray, list[dict], dict]:
    complex_data = parse_structure_file(cif_path, pdb_id=normalize_pdb_id(pdb_id))
    complex_data = identify_complex_entities(complex_data, sabdab_record=metadata_row)
    complex_data = identify_antibody_cdrs(complex_data, sabdab_record=metadata_row)

    if not complex_data.antibody.heavy_chain_id and not complex_data.antibody.light_chain_id:
        raise ValueError("SAbDab antibody chain identifiers were not present in the structure.")
    if not complex_data.antigen_chain_ids:
        raise ValueError("SAbDab antigen chain identifiers were not present in the structure.")
    valid_cdrs = [cdr for cdr in complex_data.antibody.cdrs.values() if cdr.residues]
    if not valid_cdrs:
        raise ValueError("No antibody CDR residues could be mapped to the structure.")
    interface = find_intermolecular_contacts(complex_data, cutoff=CUTOFF_ANGSTROM)
    if interface.contact_count == 0 or interface.cdr_interface_count == 0 or interface.antigen_interface_count == 0:
        raise ValueError("No valid 5 Å CDR-to-antigen side-chain interface was found.")
    representation = build_interaction_representation(complex_data, cutoff=CUTOFF_ANGSTROM)
    if representation.antibody_intramolecular.total_contacts == 0:
        raise ValueError("No antibody CDR internal residue contacts; matrix cannot represent this partner.")
    if representation.antigen_intramolecular.total_contacts == 0:
        raise ValueError("No antigen interface internal residue contacts; matrix cannot represent this partner.")

    suffix = cif_path.suffix.lower()
    parser = PDBParser(QUIET=True) if suffix in {".pdb", ".ent"} else MMCIFParser(QUIET=True)
    bio_structure = parser.get_structure(pdb_id, str(cif_path))
    bio_model = list(bio_structure.get_models())[0]
    antibody_chain_ids = [
        chain for chain in (complex_data.antibody.heavy_chain_id, complex_data.antibody.light_chain_id) if chain
    ]
    antigen_chain_ids = list(complex_data.antigen_chain_ids)
    complex_asa, antibody_asa = _bio_residue_sasa(bio_model, antibody_chain_ids)
    _complex_asa_again, antigen_asa = _bio_residue_sasa(bio_model, antigen_chain_ids)
    isolated_partner_asa = {**antibody_asa, **antigen_asa}
    sasa_by_residue = {}
    for chain in bio_model:
        for residue in chain:
            if residue.id[0] != " " or residue.resname not in MAX_ASA:
                continue
            key = _residue_key(chain.id, residue.id[1], residue.id[2])
            absolute = complex_asa.get(key)
            if absolute is None:
                continue
            relative = float(absolute / MAX_ASA[residue.resname])
            partner_asa = float(isolated_partner_asa.get(key, absolute))
            sasa_by_residue[key] = {
                "absolute_sasa": float(absolute),
                "relative_sasa": float(np.clip(relative, 0.0, 1.0)),
                "buried_sasa": max(0.0, partner_asa - float(absolute)),
            }

    dssp_data = _dssp_assignments(bio_model, cif_path, pdb_id, dssp_executable)
    if dssp_data is None:
        dssp_status = "unavailable_or_failed"
    else:
        dssp_status = "available"

    features = np.zeros((20, 20, 8), dtype=np.float32)
    for row in range(20):
        for column in range(row, 20):
            antigen_value = representation.normalized_ag_triangle[row, column]
            antibody_value = representation.normalized_ab_triangle[row, column]
            features[row, column, 0] = 0.0 if not np.isfinite(antigen_value) else float(antigen_value)
            features[column, row, 0] = 0.0 if not np.isfinite(antibody_value) else float(antibody_value)

    local_density_by_partner = {}
    for direction, intra in (
        ("antigen", representation.antigen_intramolecular),
        ("antibody", representation.antibody_intramolecular),
    ):
        density: dict[tuple[str, int, str], int] = {}
        for residue_a, residue_b in intra.residue_pairs:
            key_a = _residue_key(residue_a.chain_id, residue_a.residue_number, residue_a.insertion_code)
            key_b = _residue_key(residue_b.chain_id, residue_b.residue_number, residue_b.insertion_code)
            density[key_a] = density.get(key_a, 0) + 1
            density[key_b] = density.get(key_b, 0) + 1
        local_density_by_partner[direction] = density
        result = _pair_distance_features(intra.residue_pairs, density, sasa_by_residue, dssp_data, direction)
        for (row, column), values in result["means"].items():
            target = (row, column) if direction == "antigen" else (column, row)
            features[target[0], target[1], 1:5] = values[:4]
            features[target[0], target[1], 5:8] = values[4:7]

    if not np.isfinite(features).all():
        raise ValueError("Generated structural feature matrix contains NaN or infinite values.")
    if features.shape != (20, 20, 8):
        raise ValueError(f"Expected source features shaped (20, 20, 8); got {features.shape}.")

    # Residue-level data includes all contacting interface residues, even when
    # the residue has no intrapartner contact and therefore no matrix cell.
    residue_summary = []
    interface_contact_counts: dict[str, dict] = {"antibody": {}, "antigen": {}}
    interface_minimum: dict[str, dict] = {"antibody": {}, "antigen": {}}
    for contact in interface.contacts:
        for partner, residue_id in (
            ("antibody", contact.antibody_res_id),
            ("antigen", contact.antigen_res_id),
        ):
            interface_contact_counts[partner][residue_id] = interface_contact_counts[partner].get(residue_id, 0) + 1
            previous = interface_minimum[partner].get(residue_id)
            interface_minimum[partner][residue_id] = contact.distance if previous is None else min(previous, contact.distance)
    for partner, residues in (("antibody", interface.cdr_interface_residues), ("antigen", interface.antigen_interface_residues)):
        for residue_key, residue in residues.items():
            key = _residue_key(residue.chain_id, residue.residue_number, residue.insertion_code)
            sasa_info = sasa_by_residue.get(key)
            if sasa_info is None:
                continue
            bio_id = residue.residue_id
            residue_summary.append({
                "source_instance": str(metadata_row["INSTANCE"]),
                "source_pdb_id": str(metadata_row["PDB_ID"]),
                "partner": partner,
                "chain_id": residue.chain_id,
                "residue_number": residue.residue_number,
                "insertion_code": residue.insertion_code.strip(),
                "amino_acid": residue.one_letter_code,
                "interface_region": "CDR" if partner == "antibody" else "antigen_interface",
                "absolute_sasa_angstrom2": sasa_info["absolute_sasa"],
                "relative_sasa": sasa_info["relative_sasa"],
                "buried_or_exposed": "buried" if sasa_info["relative_sasa"] <= 0.20 else "exposed",
                "buried_sasa_angstrom2": sasa_info["buried_sasa"],
                "interpartner_atom_contact_count": interface_contact_counts[partner].get(bio_id, 0),
                "minimum_interpartner_distance_angstrom": interface_minimum[partner].get(bio_id),
                "intrachain_local_contact_density": local_density_by_partner[partner].get(key, 0),
                "secondary_structure": dssp_data.get(key, "coil") if dssp_data is not None else "unavailable",
            })

    metadata = {
        "source_instance": str(metadata_row["INSTANCE"]),
        "pdb_id": str(metadata_row["PDB_ID"]),
        "antibody_chains": [chain for chain in (complex_data.antibody.heavy_chain_id, complex_data.antibody.light_chain_id) if chain],
        "antigen_chains": list(complex_data.antigen_chain_ids),
        "interpartner_atom_contacts": int(interface.contact_count),
        "cdr_interface_residues": int(interface.cdr_interface_count),
        "antigen_interface_residues": int(interface.antigen_interface_count),
        "antibody_internal_residue_contacts": int(representation.antibody_intramolecular.total_contacts),
        "antigen_internal_residue_contacts": int(representation.antigen_intramolecular.total_contacts),
        "sasa_status": "calculated_with_biopython_shrake_rupley",
        "dssp_status": dssp_status,
        "feature_status": "accepted",
        "error": "",
    }
    return features, residue_summary, metadata


def _load_checkpoint(checkpoint_path: Path, matrix_path: Path, fingerprint: str, source_ids: list[str]):
    shape = (len(source_ids), 20, 20, 8)
    reusable = {}
    if checkpoint_path.exists() and matrix_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        old_ids = checkpoint.get("source_ids", [])
        old_matrices = np.load(matrix_path, mmap_mode="r")
        if checkpoint.get("fingerprint") == fingerprint and old_ids == source_ids and old_matrices.shape == shape:
            return checkpoint, np.load(matrix_path, mmap_mode="r+")
        if old_matrices.shape == (len(old_ids), 20, 20, 8):
            old_index = {source_id: index for index, source_id in enumerate(old_ids)}
            for index, source_id in enumerate(source_ids):
                previous = old_index.get(source_id)
                if (previous is not None and checkpoint.get("statuses", {}).get(source_id) == "accepted"
                        and np.isfinite(old_matrices[previous]).all()):
                    reusable[source_id] = (
                        np.asarray(old_matrices[previous]).copy(),
                        checkpoint.get("metadata", {}).get(source_id, {}),
                        checkpoint.get("residue_features", {}).get(source_id, []),
                    )
        old_matrices._mmap.close()
    matrices = np.lib.format.open_memmap(matrix_path, mode="w+", dtype=np.float32, shape=shape)
    matrices[:] = np.nan
    checkpoint = {
        "fingerprint": fingerprint,
        "source_ids": source_ids,
        "statuses": {source_id: "pending" for source_id in source_ids},
        "errors": {},
        "metadata": {},
        "residue_features": {},
    }
    for index, source_id in enumerate(source_ids):
        if source_id in reusable:
            matrices[index] = reusable[source_id][0]
            checkpoint["statuses"][source_id] = "accepted"
            checkpoint["metadata"][source_id] = reusable[source_id][1]
            checkpoint["residue_features"][source_id] = reusable[source_id][2]
    matrices.flush()
    _save_checkpoint(checkpoint_path, checkpoint)
    return checkpoint, matrices


def _matrix_from_sources(antibody_matrix: np.ndarray, antigen_matrix: np.ndarray, real: bool) -> np.ndarray:
    if real:
        output = np.asarray(antigen_matrix, dtype=np.float32).copy()
        return output
    output = np.zeros_like(antibody_matrix, dtype=np.float32)
    upper = np.triu_indices(20)
    lower = np.tril_indices(20)
    output[upper] = antigen_matrix[upper]
    output[lower] = antibody_matrix[lower]
    return output


def build_test3_dataset(
    source_zip: Path,
    *,
    source_pair_csv: Path = SOURCE_PAIR_CSV,
    metadata_path: Path = DEFAULT_METADATA,
    output_dir: Path = DEFAULT_OUTPUT / "test3",
    cutoff_angstrom: float = CUTOFF_ANGSTROM,
) -> dict:
    """Build matrices, manifest, rejection report, and resumable source cache."""
    global CUTOFF_ANGSTROM
    CUTOFF_ANGSTROM = float(cutoff_angstrom)
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_csv = output_dir / "test3_pair_details.csv"
    if pair_csv.exists():
        # Keep any explicitly validated replacement curation when resuming.
        existing_pairs = pd.read_csv(pair_csv, dtype=str).fillna("")
        if len(existing_pairs) != 240 or set(existing_pairs["label"]) != {"0", "1"}:
            raise ValueError(f"Existing curated pair file is invalid: {pair_csv}")
    else:
        prepare_pair_details(source_pair_csv, pair_csv)
    pair_frame = pd.read_csv(pair_csv, dtype=str).fillna("")
    source_ids = sorted(set(pair_frame["antibody_source_instance"]) | set(pair_frame["antigen_source_instance"]))
    if len(source_ids) != 120:
        raise ValueError(f"Expected 120 unique source complexes, found {len(source_ids)}.")

    metadata_frame = pd.read_csv(metadata_path, usecols=METADATA_COLUMNS, dtype=str).fillna("")
    metadata_rows = {row["INSTANCE"]: row for _, row in metadata_frame.drop_duplicates("INSTANCE").iterrows()}
    missing_metadata = sorted(set(source_ids) - set(metadata_rows))
    if missing_metadata:
        raise ValueError(f"Missing SAbDab metadata for {len(missing_metadata)} source instances.")

    fingerprint = _metadata_fingerprint(metadata_path, pair_csv, source_zip, source_ids)
    checkpoint_path = output_dir / "test3_source_checkpoint.json"
    matrix_path = output_dir / "source_feature_matrices_checkpoint.npy"
    checkpoint, matrices = _load_checkpoint(checkpoint_path, matrix_path, fingerprint, source_ids)
    dssp_executable = shutil.which("mkdssp") or shutil.which("dssp")
    failures = []

    with zipfile.ZipFile(source_zip, "r") as archive, tempfile.TemporaryDirectory(prefix="test3_sources_") as temp_dir:
        for index, source_id in enumerate(source_ids):
            if checkpoint["statuses"].get(source_id) == "accepted" and np.isfinite(matrices[index]).all():
                print(f"Source {index + 1}/{len(source_ids)}: checkpointed {source_id}", flush=True)
                continue
            metadata_row = metadata_rows[source_id]
            entry_name = f"splits_final/{source_id}.cif"
            try:
                raw = archive.read(entry_name)
                if not raw:
                    raise ValueError("The CIF entry is empty.")
                cif_path = Path(temp_dir) / f"{source_id}.cif"
                cif_path.write_bytes(raw)
                feature_matrix, residue_rows, source_metadata = _source_features(
                    cif_path, metadata_row, str(metadata_row["PDB_ID"]), dssp_executable
                )
                matrices[index] = feature_matrix
                matrices.flush()
                checkpoint["statuses"][source_id] = "accepted"
                checkpoint["errors"].pop(source_id, None)
                checkpoint["metadata"][source_id] = source_metadata
                checkpoint["residue_features"][source_id] = residue_rows
                _save_checkpoint(checkpoint_path, checkpoint)
                print(
                    f"Source {index + 1}/{len(source_ids)}: accepted {source_id}; "
                    f"5 Å CDR contacts={source_metadata['interpartner_atom_contacts']}; "
                    f"DSSP={source_metadata['dssp_status']}", flush=True
                )
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                failures.append({"source_instance": source_id, "reason": reason})
                checkpoint["statuses"][source_id] = "rejected"
                checkpoint["errors"][source_id] = reason
                checkpoint["metadata"][source_id] = {
                    "source_instance": source_id,
                    "pdb_id": str(metadata_row["PDB_ID"]),
                    "feature_status": "rejected",
                    "error": reason,
                }
                checkpoint["residue_features"].pop(source_id, None)
                matrices[index] = np.nan
                matrices.flush()
                _save_checkpoint(checkpoint_path, checkpoint)
                print(f"Source {index + 1}/{len(source_ids)}: rejected {source_id}: {reason}", flush=True)

    source_manifest_rows = [checkpoint["metadata"].get(source_id, {
        "source_instance": source_id, "feature_status": checkpoint["statuses"].get(source_id, "pending"),
        "error": checkpoint["errors"].get(source_id, ""),
    }) for source_id in source_ids]
    pd.DataFrame(source_manifest_rows).to_csv(output_dir / "test3_source_validation.csv", index=False)
    residue_rows = [
        row for source_id in source_ids for row in checkpoint["residue_features"].get(source_id, [])
    ]
    pd.DataFrame(residue_rows).to_csv(output_dir / "test3_residue_features.csv", index=False)

    accepted_ids = {source_id for source_id in source_ids if checkpoint["statuses"].get(source_id) == "accepted"}
    if failures:
        print(f"Structure validation rejected {len(failures)} source(s); details saved in test3_source_validation.csv.", flush=True)
    if len(accepted_ids) != len(source_ids):
        raise ValueError(
            f"Only {len(accepted_ids)}/{len(source_ids)} source structures passed validation. "
            "No sample was silently skipped; review test3_source_validation.csv and curate replacements before training."
        )

    include_dssp = bool(source_ids) and all(
        checkpoint["metadata"][source_id].get("dssp_status") == "available" for source_id in source_ids
    )
    channel_count = 8 if include_dssp else 5
    channel_names = BASE_CHANNELS + (SS_CHANNELS if include_dssp else [])
    if not include_dssp:
        print("DSSP unavailable for at least one source; the three secondary-structure channels are excluded.", flush=True)

    source_index = {source_id: index for index, source_id in enumerate(source_ids)}
    rows = []
    feature_arrays = []
    labels = []
    group_ids = []
    split_names = []
    sample_ids = []
    for row in pair_frame.to_dict("records"):
        ab_source = row["antibody_source_instance"]
        ag_source = row["antigen_source_instance"]
        is_real = row["sample_type"] == "real"
        source_ab_matrix = np.asarray(matrices[source_index[ab_source]], dtype=np.float32)
        source_ag_matrix = np.asarray(matrices[source_index[ag_source]], dtype=np.float32)
        pair_features = _matrix_from_sources(source_ab_matrix, source_ag_matrix, is_real)
        pair_features = pair_features[:, :, :channel_count]
        if pair_features.shape != (20, 20, channel_count) or not np.isfinite(pair_features).all():
            raise ValueError(f"Invalid matrix for {row['sample_id']}: {pair_features.shape} or non-finite values.")
        if float(pair_features.min()) < -1e-6 or float(pair_features.max()) > 1.00001:
            raise ValueError(f"Matrix values for {row['sample_id']} are outside [0, 1].")
        feature_arrays.append(pair_features)
        labels.append(int(row["label"]))
        group_ids.append(row["pair_group_id"])
        split_names.append(row["split"])
        sample_ids.append(row["sample_id"])
        rows.append({
            **row,
            "matrix_file": "test3_dataset.npz",
            "matrix_index": len(rows),
            "matrix_shape": f"(20, 20, {channel_count})",
            "feature_channels": "|".join(channel_names),
            "feature_extraction_status": "accepted",
        })

    X = np.stack(feature_arrays).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(group_ids, dtype=str)
    splits = np.asarray(split_names, dtype=str)
    if len(X) < 200 or len(X) > 300 or int((y == 1).sum()) != int((y == 0).sum()):
        raise ValueError(f"Expected 200–300 balanced samples; got {len(X)} with labels {np.bincount(y, minlength=2).tolist()}.")
    for split_name in ("train", "validation", "test"):
        mask = splits == split_name
        if not mask.any() or len(np.unique(y[mask])) != 2:
            raise ValueError(f"Split {split_name} must contain both labels.")
    group_splits = {group: set(splits[groups == group]) for group in np.unique(groups)}
    if any(len(values) != 1 for values in group_splits.values()):
        raise ValueError("A source-pair group crosses train/validation/test splits.")
    npz_path = output_dir / "test3_dataset.npz"
    temp_npz = npz_path.with_suffix(".npz.tmp")
    with temp_npz.open("wb") as stream:
        np.savez_compressed(
            stream, X=X, y=y, groups=groups, splits=splits,
            sample_ids=np.asarray(sample_ids), source_ids=np.asarray(source_ids),
            source_matrices=np.asarray(matrices, dtype=np.float32)[:, :, :, :channel_count],
            channel_names=np.asarray(channel_names),
        )
    temp_npz.replace(npz_path)
    manifest_path = output_dir / "test3_dataset_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)

    summary = {
        "samples": int(len(y)),
        "real_positive": int(np.sum(y == 1)),
        "artificial_mismatched_negative": int(np.sum(y == 0)),
        "input_shape": list(X.shape[1:]),
        "channels": channel_names,
        "dssp_channels_included": include_dssp,
        "source_complexes": len(source_ids),
        "pair_groups": int(len(np.unique(groups))),
        "split_counts": {
            name: {"total": int(np.sum(splits == name)),
                  "real": int(np.sum((splits == name) & (y == 1))),
                  "mismatched": int(np.sum((splits == name) & (y == 0)))}
            for name in ("train", "validation", "test")
        },
        "group_split_strategy": "Each group contains two real complexes and two reciprocal mismatches; all source complexes in a group remain in one split and CV fold.",
        "source_archive": str(source_zip),
        "dataset_path": str(npz_path),
        "manifest_path": str(manifest_path),
        "checkpoint_path": str(checkpoint_path),
    }
    (output_dir / "test3_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Test 3 dataset ready: {summary['samples']} samples "
        f"(real={summary['real_positive']}, mismatched={summary['artificial_mismatched_negative']}), "
        f"shape={summary['input_shape']}.", flush=True
    )
    return summary
