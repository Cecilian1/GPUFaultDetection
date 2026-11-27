"""Train-only feature encoding for the Sera-DI classical baselines.

This is an available-field baseline inspired by G-SEPM, not a reproduction of
its instruction-type or propagation-slice features. A preprocessor must be fit
separately for each program, using that program's training inputs only.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder, StandardScaler


LABEL_NAMES = {0: "Masked", 1: "SDC", 2: "DUE"}
NUMERIC_COLUMNS = (
    "kernel_index", "instID", "regNo", "fip_pos", "flip_0_to_1",
    "blockID", "blockTID",
)
CATEGORICAL_COLUMNS = ("kernel_name", "instruction_site")
SOURCE_COLUMNS = (
    "input", "kernel_name", "kernel_index", "instID", "regNo",
    "fip_pos", "pcOffset", "fip_tp", "blockID", "blockTID",
    "inject_result",
)
_HEX_OFFSET = re.compile(r"0[xX][0-9a-fA-F]+\Z")
# Most published test CSVs serialized "01" as "1"; both mean 0 -> 1.
_DIRECTION = {"01": 1, "1": 1, "10": 0}


def load_split(path, program: str, expected_numbers: set[int]):
    """Load and validate a single frozen input-group split."""
    frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    features, labels, observed_inputs = prepare_rows(frame, path, program, expected_numbers)
    expected_inputs = {f"{program}_{number}" for number in expected_numbers}
    if observed_inputs != expected_inputs:
        raise ValueError(f"{path}: missing inputs {sorted(expected_inputs - observed_inputs)}")
    return features, labels, sorted(observed_inputs)


def prepare_rows(frame, path, program: str, allowed_numbers: set[int]):
    """Validate and encode a whole split or one streaming chunk identically."""
    missing_columns = sorted(set(SOURCE_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{path}: missing columns {missing_columns}")
    if frame.empty:
        raise ValueError(f"{path}: empty split")

    expected_inputs = {f"{program}_{number}" for number in allowed_numbers}
    observed_inputs = set(frame["input"])
    if observed_inputs - expected_inputs:
        raise ValueError(f"{path}: unexpected input IDs {sorted(observed_inputs - expected_inputs)}")

    for column in SOURCE_COLUMNS:
        if frame[column].isna().any() or frame[column].str.strip().eq("").any():
            raise ValueError(f"{path}: empty values in {column}")

    label_text = frame["inject_result"].str.strip()
    invalid_labels = sorted(set(label_text) - {"0", "1", "2"})
    if invalid_labels:
        raise ValueError(f"{path}: invalid inject_result labels {invalid_labels}")
    labels = label_text.astype(np.int8).to_numpy()

    direction = frame["fip_tp"].str.strip()
    invalid_directions = sorted(set(direction) - set(_DIRECTION))
    if invalid_directions:
        raise ValueError(f"{path}: invalid fip_tp values {invalid_directions}")

    kernel = frame["kernel_name"].str.strip()
    offsets = frame["pcOffset"].str.strip()
    invalid_offsets = offsets[~offsets.str.fullmatch(_HEX_OFFSET)]
    if not invalid_offsets.empty:
        raise ValueError(f"{path}: invalid pcOffset values {invalid_offsets.unique()[:5].tolist()}")
    normalized_offsets = offsets.map(lambda value: f"0x{int(value, 16):x}")

    features = pd.DataFrame(index=frame.index)
    features["kernel_name"] = kernel.astype(str)
    features["instruction_site"] = (kernel + "|" + normalized_offsets).astype(str)
    for column in NUMERIC_COLUMNS:
        if column == "flip_0_to_1":
            features[column] = direction.map(_DIRECTION).to_numpy(dtype=np.float32)
            continue
        try:
            values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=np.float64)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path}: nonnumeric values in {column}") from error
        if not np.isfinite(values).all() or not (values == np.floor(values)).all():
            raise ValueError(f"{path}: non-finite or non-integer values in {column}")
        if column == "fip_pos" and ((values < 0) | (values > 31)).any():
            raise ValueError(f"{path}: fip_pos must be between 0 and 31")
        features[column] = values.astype(np.float32)

    return features, labels, observed_inputs


class ClassicalFeaturePreprocessor:
    """Shared categorical encoding, with raw and SVM-scaled numeric variants."""

    def __init__(self):
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        self.scaler = StandardScaler()
        self._fitted = False

    def fit(self, training_features: pd.DataFrame):
        self._check_columns(training_features)
        self.encoder.fit(training_features[list(CATEGORICAL_COLUMNS)])
        self.scaler.fit(training_features[list(NUMERIC_COLUMNS)].to_numpy(dtype=np.float32))
        self._fitted = True
        return self

    def transform(self, features: pd.DataFrame, *, scaled_numeric: bool = False):
        if not self._fitted:
            raise ValueError("Fit the preprocessor on training inputs before transforming")
        self._check_columns(features)
        encoded = self.encoder.transform(features[list(CATEGORICAL_COLUMNS)])
        numeric = features[list(NUMERIC_COLUMNS)].to_numpy(dtype=np.float32)
        if scaled_numeric:
            numeric = self.scaler.transform(numeric).astype(np.float32)
        return sparse.hstack((encoded, sparse.csr_matrix(numeric)), format="csr", dtype=np.float32)

    def feature_names(self):
        if not self._fitted:
            raise ValueError("Fit the preprocessor first")
        return [*self.encoder.get_feature_names_out(CATEGORICAL_COLUMNS), *NUMERIC_COLUMNS]

    def unseen_counts(self, features: pd.DataFrame):
        """Count validation rows whose kernel or instruction site was unseen in training."""
        if not self._fitted:
            raise ValueError("Fit the preprocessor first")
        return {
            column: int((~features[column].isin(set(categories))).sum())
            for column, categories in zip(CATEGORICAL_COLUMNS, self.encoder.categories_)
        }

    @staticmethod
    def _check_columns(features):
        required = set(CATEGORICAL_COLUMNS) | set(NUMERIC_COLUMNS)
        missing = sorted(required - set(features.columns))
        if missing:
            raise ValueError(f"Missing prepared feature columns: {missing}")
