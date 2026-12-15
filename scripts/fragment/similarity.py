#!/usr/bin/env python3
"""Score reference fragments against precomputed WuXi synthon features."""

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from . import arthor
from .features import (
    attachment_map_smiles,
    order_cfs_records,
    read_unique_synthons,
)


SYBYL_ORDER = ["0", "H", "R", "A", "D", "N", "P", "X"]
SYBYL_WEIGHTS = np.array([0, 1, 1, 2, 2, 2, 2, 1], dtype=float)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def molecule_from_smiles(smiles):
    try:
        smiles = attachment_map_smiles(smiles)
    except ValueError:
        pass
    return Chem.MolFromSmiles(smiles)


def read_cfs(path):
    records = []
    with Path(path).open("rb") as handle:
        while True:
            try:
                records.append(pickle.load(handle))
            except EOFError:
                break
    return records


def calculate_ecfp4(context, scores):
    return context["arthor_scores"][context["indices"]]


def calculate_sybyl(context, scores):
    query_counts = np.bincount(
        context["query_sybyl"], minlength=len(SYBYL_ORDER)
    )
    shared = np.minimum(context["sybyl_counts"][context["indices"]], query_counts)
    shared_weights = np.sum(shared * SYBYL_WEIGHTS, axis=1)
    total_weights = (
        context["sybyl_weights"][context["indices"]]
        + np.sum(query_counts * SYBYL_WEIGHTS)
    )
    return np.divide(
        2.0 * shared_weights,
        total_weights,
        out=np.zeros_like(shared_weights),
        where=total_weights != 0,
    )


def calculate_wecfp4(context, scores):
    return np.sqrt(scores["ecfp4"] * scores["sybyl"])


def calculate_chemsailor(context, scores):
    candidates = context["embeddings"][context["indices"]]
    query = context["query_embedding"]
    denominator = np.linalg.norm(candidates, axis=1) * np.linalg.norm(query)
    cosine = np.divide(
        candidates.dot(query),
        denominator,
        out=np.zeros(len(context["indices"]), dtype=float),
        where=denominator != 0,
    )
    return cosine * cosine


# Add a new component by defining a calculation function and registering its
# dependencies here. Functions receive the feature context and prior scores.
COMPONENTS = {
    "ecfp4": {"requires": (), "calculate": calculate_ecfp4},
    "sybyl": {"requires": (), "calculate": calculate_sybyl},
    "wecfp4": {"requires": ("ecfp4", "sybyl"), "calculate": calculate_wecfp4},
    "chemsailor": {"requires": (), "calculate": calculate_chemsailor},
}


class FragmentSimilarity(object):
    """Load candidate features once and calculate only reference features live."""

    def __init__(self, feature_db, model_path, reactants_path=None,
                 production_path="/opt/pharmenable/Production",
                 arthor_db=None, arthor_smiles=None,
                 arthor_dir=arthor.DEFAULT_ARTHOR_DIR, arthor_jobs=8):
        self.feature_db = Path(feature_db)
        self.model_path = str(model_path)
        self.production_path = production_path
        self.arthor_db = Path(arthor_db) if arthor_db else self.feature_db.parent / "reactants.atfp"
        self.arthor_smiles = (
            Path(arthor_smiles)
            if arthor_smiles
            else self.feature_db.parent / "reactants.arthor.smi"
        )
        self.arthor_dir = Path(arthor_dir)
        self.arthor_jobs = arthor_jobs
        self._model = None
        self._mol2sybylmap = None
        self._query_sybyl_features = {}
        self._query_embeddings = {}
        self._arthor_scores = {}
        self._load_database(reactants_path)

    def _load_database(self, reactants_path):
        if not self.feature_db.is_file():
            raise RuntimeError("Feature database not found: %s" % self.feature_db)
        records = read_cfs(self.feature_db)
        if reactants_path is not None:
            synthons = read_unique_synthons(Path(reactants_path))
            records = order_cfs_records(records, synthons)
        self.smiles = [str(record[1]) for record in records]
        self.embeddings = np.asarray([record[2] for record in records], dtype=np.float32)
        sybyl_path = self.feature_db.with_suffix(".sybyl.npy")
        if not sybyl_path.is_file():
            raise RuntimeError("Missing .sybyl.npy beside %s" % self.feature_db)
        if not self.arthor_db.is_file() or not self.arthor_smiles.is_file():
            raise RuntimeError("Missing Arthor ATFP database or source SMILES")
        self.sybyl = np.load(str(sybyl_path))
        size = len(self.smiles)
        if self.embeddings.shape != (size, 128):
            raise RuntimeError("Expected ChemSailor feature shape (%d, 128)" % size)
        if self.sybyl.shape != (size, 25):
            raise RuntimeError("Precomputed feature row counts are not aligned")
        self.sybyl_counts = np.asarray(
            [np.bincount(row, minlength=len(SYBYL_ORDER)) for row in self.sybyl]
        )
        self.sybyl_weights = np.sum(self.sybyl_counts * SYBYL_WEIGHTS, axis=1)

        metadata_path = self.feature_db.parent / "reactants.features.json"
        if not metadata_path.is_file():
            raise RuntimeError("Feature metadata not found: %s" % metadata_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("version") != 2:
            raise RuntimeError("Fragment features must be regenerated with Arthor support")
        if metadata.get("rows") != size:
            raise RuntimeError("Feature metadata row count does not match database")
        if metadata.get("arthor_bits") != 1024:
            raise RuntimeError("Expected a 1024-bit Arthor ECFP4 database")
        if file_sha256(self.arthor_smiles) != metadata.get("arthor_smiles_sha256"):
            raise RuntimeError("Arthor source SMILES has changed since ingestion")
        if file_sha256(self.arthor_db) != metadata.get("atfp_sha256"):
            raise RuntimeError("Arthor ATFP database has changed since ingestion")
        if reactants_path is not None:
            checksum = file_sha256(reactants_path)
            if checksum != metadata.get("reactants_sha256"):
                raise RuntimeError("reactants.tsv has changed since features were generated")

    def _load_sybyl(self):
        if self._mol2sybylmap is None:
            if self.production_path not in sys.path:
                sys.path.insert(0, self.production_path)
            try:
                from chemo_utils import mol2sybylmap
            except ImportError as error:
                raise RuntimeError("wECFP4 requires server chemo_utils.py") from error
            self._mol2sybylmap = mol2sybylmap

    def _load_model(self):
        if self._model is not None:
            return
        if not os.path.isfile(self.model_path):
            raise RuntimeError("ChemSailor model not found: %s" % self.model_path)
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        try:
            from tensorflow import logging as tf_logging
            tf_logging.set_verbosity(tf_logging.ERROR)
        except (ImportError, AttributeError):
            pass
        try:
            from keras.models import Model, load_model
        except ImportError as error:
            raise RuntimeError("ChemSailor requires the server Keras environment") from error
        model = load_model(self.model_path)
        self._model = Model(inputs=model.input, outputs=model.get_layer("dense_3").output)

    def _query_molecule(self, smiles):
        molecule = molecule_from_smiles(smiles)
        if molecule is None:
            raise ValueError("Invalid reference-fragment SMILES: %s" % smiles)
        return molecule

    def _sybyl_for_query(self, smiles):
        if smiles in self._query_sybyl_features:
            return self._query_sybyl_features[smiles]
        molecule = self._query_molecule(smiles)
        self._load_sybyl()
        features = list(self._mol2sybylmap(molecule, return_feats=True).values())
        codes = [SYBYL_ORDER.index(value) for value in features if value in SYBYL_ORDER]
        sybyl = np.asarray((codes + [0] * 25)[:25], dtype=np.int8)
        self._query_sybyl_features[smiles] = sybyl
        return sybyl

    def _embedding_for_query(self, smiles):
        if smiles in self._query_embeddings:
            return self._query_embeddings[smiles]
        molecule = self._query_molecule(smiles)
        self._load_model()
        hashed = np.zeros((1, 4096), dtype=np.float32)
        morgan = AllChem.GetHashedMorganFingerprint(molecule, 2, nBits=4096)
        DataStructs.ConvertToNumpyArray(morgan, hashed[0])
        try:
            embedding = self._model.predict(hashed, verbose=0)[0]
        except TypeError:
            embedding = self._model.predict(hashed)[0]
        embedding = np.asarray(embedding, dtype=np.float32)
        self._query_embeddings[smiles] = embedding
        return embedding

    def embedding_for_smiles(self, smiles):
        """Return a ChemSailor embedding for a full molecule or fragment."""
        return self._embedding_for_query(smiles)

    def _ecfp4_for_query(self, smiles):
        if smiles not in self._arthor_scores:
            self._arthor_scores[smiles] = arthor.search_all(
                attachment_map_smiles(smiles),
                self.arthor_db,
                self.arthor_smiles,
                len(self.smiles),
                jobs=self.arthor_jobs,
                arthor_dir=self.arthor_dir,
            )
        return self._arthor_scores[smiles]

    def score_components(self, query_smiles, feature_indices, component_names=None):
        """Calculate requested components and their registered dependencies."""
        requested = set(component_names or COMPONENTS)
        unknown = requested - set(COMPONENTS)
        if unknown:
            raise ValueError("Unknown score components: %s" % ", ".join(sorted(unknown)))
        required = set(requested)
        pending = list(requested)
        while pending:
            name = pending.pop()
            for dependency in COMPONENTS[name]["requires"]:
                if dependency not in required:
                    required.add(dependency)
                    pending.append(dependency)
        indices = np.asarray(feature_indices, dtype=np.int64)
        if indices.size == 0:
            return {name: np.asarray([], dtype=float)
                    for name in COMPONENTS if name in required}
        if indices.min() < 0 or indices.max() >= len(self.smiles):
            raise IndexError("feature_index is outside the precomputed database")
        context = {
            "indices": indices,
            "sybyl_counts": self.sybyl_counts,
            "sybyl_weights": self.sybyl_weights,
            "embeddings": self.embeddings,
        }
        if "ecfp4" in required:
            context["arthor_scores"] = self._ecfp4_for_query(query_smiles)
        if "sybyl" in required:
            context["query_sybyl"] = self._sybyl_for_query(query_smiles)
        if "chemsailor" in required:
            context["query_embedding"] = self._embedding_for_query(query_smiles)
        scores = {}
        remaining = {name: COMPONENTS[name] for name in required}
        while remaining:
            progressed = False
            for name, definition in list(remaining.items()):
                if not all(dependency in scores for dependency in definition["requires"]):
                    continue
                values = np.asarray(definition["calculate"](context, scores), dtype=float)
                if values.shape != (len(indices),):
                    raise RuntimeError("Component %s returned an invalid shape" % name)
                scores[name] = values
                del remaining[name]
                progressed = True
            if not progressed:
                raise RuntimeError(
                    "Circular component dependencies: %s" % ", ".join(sorted(remaining))
                )
        return scores
