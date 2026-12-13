"""Opcode-augmented classical preprocessing without changing frozen v1 objects."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from gpufault.data.classical_features import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS

OPCODE_COLUMNS = ("opcode_family", "opcode")
ALL_CATEGORICAL_COLUMNS = (*CATEGORICAL_COLUMNS, *OPCODE_COLUMNS)


class OpcodeFeaturePreprocessor:
    def __init__(self, instruction_mapping, *, include_instruction_site=True):
        self.instruction_mapping = dict(instruction_mapping)
        self.include_instruction_site = include_instruction_site
        self.categorical_columns = tuple(
            column for column in ALL_CATEGORICAL_COLUMNS
            if include_instruction_site or column != "instruction_site"
        )
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        self.scaler = StandardScaler()
        self._fitted = False

    def _augment(self, features: pd.DataFrame) -> pd.DataFrame:
        missing = sorted((set(CATEGORICAL_COLUMNS) | set(NUMERIC_COLUMNS)) - set(features.columns))
        if missing:
            raise ValueError(f"Missing prepared feature columns: {missing}")
        augmented = features.copy()
        # instruction_site is "full kernel name|normalized hex offset".
        sites = augmented["instruction_site"].str.split("|", n=1, regex=False)
        keys = list(zip(sites.str[0], sites.str[1]))
        opcodes = [self.instruction_mapping.get(key) for key in keys]
        if any(opcode is None for opcode in opcodes):
            examples = [key for key, opcode in zip(keys, opcodes) if opcode is None][:5]
            raise ValueError(f"Unmapped instruction sites: {examples}")
        augmented["opcode"] = opcodes
        augmented["opcode_family"] = [opcode.split(".", 1)[0] for opcode in opcodes]
        return augmented

    def fit(self, training_features: pd.DataFrame):
        augmented = self._augment(training_features)
        self.encoder.fit(augmented[list(self.categorical_columns)])
        self.scaler.fit(augmented[list(NUMERIC_COLUMNS)].to_numpy(dtype=np.float32))
        self._fitted = True
        return self

    def transform(self, features: pd.DataFrame, *, scaled_numeric: bool = False):
        if not self._fitted:
            raise ValueError("Fit on training inputs first")
        augmented = self._augment(features)
        encoded = self.encoder.transform(augmented[list(self.categorical_columns)])
        numeric = augmented[list(NUMERIC_COLUMNS)].to_numpy(dtype=np.float32)
        if scaled_numeric:
            numeric = self.scaler.transform(numeric).astype(np.float32)
        return sparse.hstack((encoded, sparse.csr_matrix(numeric)), format="csr", dtype=np.float32)

    def feature_names(self):
        if not self._fitted:
            raise ValueError("Fit on training inputs first")
        return [*self.encoder.get_feature_names_out(self.categorical_columns), *NUMERIC_COLUMNS]

    def unseen_counts(self, features: pd.DataFrame):
        if not self._fitted:
            raise ValueError("Fit on training inputs first")
        augmented = self._augment(features)
        return {column: int((~augmented[column].isin(set(categories))).sum())
                for column, categories in zip(self.categorical_columns, self.encoder.categories_)}
