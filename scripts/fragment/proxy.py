#!/usr/bin/env python3
"""Combination-level ChemSailor and bioML proxy scores."""

import pickle
from pathlib import Path

import numpy as np
from rdkit import Chem

from . import arthor


PROXY_COMPONENTS = {
    "proxy_sim",
    "proxy_bioml_probability",
    "proxy_bioml_activity",
    "proxy_bioml_similarity",
}

DEFAULT_BIOML_ROOT = Path(
    "/opt/pharmenable/Models/BIOmodels/MLmodels"
)


def squared_cosine(candidates, query):
    denominator = np.linalg.norm(candidates, axis=1) * np.linalg.norm(query)
    cosine = np.divide(
        candidates.dot(query),
        denominator,
        out=np.zeros(len(candidates), dtype=float),
        where=denominator != 0,
    )
    return cosine * cosine


def strip_attachment_atoms(smiles):
    """Remove dummy attachment atoms for a disconnected proxy product."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid synthon SMILES: %s" % smiles)
    editable = Chem.RWMol(molecule)
    for index in sorted(
        (atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0),
        reverse=True,
    ):
        editable.RemoveAtom(index)
    output = editable.GetMol()
    Chem.SanitizeMol(output)
    if not output.GetNumAtoms():
        raise ValueError("Synthon contains no atoms after attachments are removed")
    return Chem.MolToSmiles(output, canonical=True)


def disconnected_proxy_smiles(rows):
    return ".".join(strip_attachment_atoms(row["synthon"]) for row in rows)


class BioMLModel(object):
    """Load the classifier and regression ensemble used by vsBIOml.py."""

    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        name = self.model_dir.name
        model_path = self.model_dir / (name + ".model")
        if not model_path.is_file():
            raise RuntimeError("BIOml model not found: %s" % model_path)
        with model_path.open("rb") as handle:
            try:
                self.classifier, regression = pickle.load(handle)
            except UnicodeDecodeError:
                handle.seek(0)
                self.classifier, regression = pickle.load(handle, encoding="latin1")
        self.ensemble_regressor, self.regressors, self.mae = regression

    def predict(self, embeddings):
        embeddings = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
        probability = np.asarray(
            self.classifier.predict_proba(embeddings)[:, 1], dtype=float
        )
        if (isinstance(self.ensemble_regressor, str)
                and self.ensemble_regressor == "NoEnsemble"):
            activity = np.asarray(self.regressors.predict(embeddings), dtype=float)
        else:
            predictions = np.asarray(
                [model.predict(embeddings) for model in self.regressors],
                dtype=float,
            )
            activity = np.asarray([
                self.ensemble_regressor.predict(
                    predictions[:, index].reshape(1, -1)
                )[0]
                for index in range(predictions.shape[1])
            ], dtype=float)
        return probability, activity


class ProxyScorer(object):
    """Calculate only the requested combination-level components."""

    def __init__(self, fragment_engine, reference_smiles, uniprot=None,
                 bioml_root=DEFAULT_BIOML_ROOT,
                 arthor_dir=arthor.DEFAULT_ARTHOR_DIR, arthor_workers=8):
        self.fragment_engine = fragment_engine
        self.reference_smiles = reference_smiles
        self.uniprot = uniprot
        self.bioml_root = Path(bioml_root)
        self.arthor_dir = Path(arthor_dir)
        self.arthor_workers = arthor_workers
        self._bioml = None

    @property
    def model_dir(self):
        if not self.uniprot:
            raise ValueError("--uniprot is required for proxy_bioml components")
        return self.bioml_root / self.uniprot

    def _load_bioml(self):
        if self._bioml is None:
            self._bioml = BioMLModel(self.model_dir)
        return self._bioml

    def _summed_embeddings(self, combinations):
        indices = np.asarray([
            [row["feature_index"] for row in combination]
            for combination in combinations
        ], dtype=np.int64)
        return self.fragment_engine.embeddings[indices].sum(axis=1)

    def score(self, combinations, component_names):
        requested = set(component_names)
        unknown = requested - PROXY_COMPONENTS
        if unknown:
            raise ValueError("Unknown proxy components: %s" %
                             ", ".join(sorted(unknown)))
        if not combinations:
            return {name: np.asarray([], dtype=float) for name in requested}

        embeddings = self._summed_embeddings(combinations)
        output = {}
        if "proxy_sim" in requested:
            reference = self.fragment_engine.embedding_for_smiles(
                self.reference_smiles
            )
            output["proxy_sim"] = squared_cosine(embeddings, reference)

        bioml_predictions = requested & {
            "proxy_bioml_probability", "proxy_bioml_activity"
        }
        if bioml_predictions:
            probability, activity = self._load_bioml().predict(embeddings)
            # Prediction produces both values at the same cost. Return both so
            # diagnostics remain useful whichever one the profile filters on.
            output["proxy_bioml_probability"] = probability
            output["proxy_bioml_activity"] = activity

        if "proxy_bioml_similarity" in requested:
            atfp_path = self.model_dir / (self.uniprot + ".atfp")
            if not atfp_path.is_file():
                raise RuntimeError("BIOml Arthor database not found: %s" % atfp_path)
            queries = [disconnected_proxy_smiles(rows) for rows in combinations]
            output["proxy_bioml_similarity"] = arthor.nearest_similarities(
                queries,
                atfp_path,
                workers=self.arthor_workers,
                arthor_dir=self.arthor_dir,
            )
        return output
