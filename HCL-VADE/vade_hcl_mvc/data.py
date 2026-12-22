from __future__ import annotations

from pathlib import Path
import re
from typing import Sequence

import numpy as np
from scipy import sparse
from scipy.io import loadmat


UCI6_DIMS = (240, 76, 216, 47, 64, 6)
CALTECH7_DIMS = (48, 40, 254, 1984, 512, 928)
_LABEL_KEYS = ("Y", "y", "gt", "truth", "labels", "label")
_CELL_VIEW_KEYS = ("X", "x", "views", "data", "fea")
_NUMBERED_VIEW = re.compile(
    r"^(?:x|view|fea)[_-]?(\d+)$", re.IGNORECASE)


def _minmax(
    x: np.ndarray,
    feature_range: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    low, high = x.min(axis=0, keepdims=True), x.max(axis=0, keepdims=True)
    scaled = (x - low) / np.maximum(high - low, 1e-12)
    target_low, target_high = feature_range
    return scaled * (target_high - target_low) + target_low


def _as_dense_matrix(value: object, name: str) -> np.ndarray:
    """Convert one MATLAB view to a finite two-dimensional float matrix."""
    if sparse.issparse(value):
        value = value.toarray()
    matrix = np.asarray(value).squeeze()
    if matrix.ndim != 2:
        raise ValueError(
            f"MATLAB variable '{name}' is not a two-dimensional view: "
            f"shape={matrix.shape}.")
    if not np.issubdtype(matrix.dtype, np.number):
        raise TypeError(f"MATLAB variable '{name}' is not numeric.")
    matrix = np.asarray(matrix, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"MATLAB variable '{name}' contains NaN or Inf.")
    return matrix


def _labels_from_mat(mat: dict[str, object]) -> np.ndarray | None:
    for key in _LABEL_KEYS:
        if key not in mat:
            continue
        raw = mat[key]
        if sparse.issparse(raw):
            raw = raw.toarray()
        labels = np.asarray(raw).squeeze()
        if labels.ndim != 1 or labels.size < 2:
            continue
        # Consecutive zero-based indices make evaluation independent of
        # whether a source file stores labels as 0..K-1 or 1..K.
        _, labels = np.unique(labels, return_inverse=True)
        return labels.astype(np.int64, copy=False)
    return None


def _cell_views(value: object, name: str) -> list[np.ndarray]:
    array = np.asarray(value)
    if array.dtype != object:
        return []
    return [
        _as_dense_matrix(cell, f"{name}{{{index}}}")
        for index, cell in enumerate(array.reshape(-1), start=1)
    ]


def _views_from_mat(mat: dict[str, object]) -> list[np.ndarray]:
    for key in _CELL_VIEW_KEYS:
        if key in mat:
            views = _cell_views(mat[key], key)
            if len(views) >= 2:
                return views

    numbered: list[tuple[int, str, np.ndarray]] = []
    for key, value in mat.items():
        match = _NUMBERED_VIEW.match(key)
        if match:
            numbered.append(
                (int(match.group(1)), key, _as_dense_matrix(value, key)))
    if len(numbered) >= 2:
        numbered.sort(key=lambda item: item[0])
        return [matrix for _, _, matrix in numbered]

    raise KeyError(
        "Could not find multiple views in the MATLAB file. Supported layouts "
        "are a cell array named X/views/data/fea or numbered matrices such as "
        "X1, X2, ....")


def _orient_views(
    views: list[np.ndarray],
    labels: np.ndarray | None,
    feature_range: tuple[float, float] = (0.0, 1.0),
) -> list[np.ndarray]:
    """Orient every view as samples x features without using class values."""
    if labels is not None:
        num_samples = int(labels.size)
    else:
        common = set(views[0].shape)
        for view in views[1:]:
            common.intersection_update(view.shape)
        if not common:
            raise ValueError(
                "Cannot infer the shared sample axis because the views have no "
                "common dimension and no label vector is present.")
        num_samples = max(common)

    oriented = []
    for index, view in enumerate(views, start=1):
        if view.shape[0] == num_samples:
            matrix = view
        elif view.shape[1] == num_samples:
            matrix = view.T
        else:
            raise ValueError(
                f"View {index} has shape {view.shape}, which has no axis equal "
                f"to the inferred sample count {num_samples}.")
        oriented.append(_minmax(
            np.asarray(matrix, dtype=np.float32), feature_range))
    if len({view.shape[0] for view in oriented}) != 1:
        raise ValueError("All views must have the same number of aligned rows.")
    return oriented


def _load_mat_multiview(
    path: Path,
    feature_range: tuple[float, float] = (0.0, 1.0),
) -> tuple[list[np.ndarray], np.ndarray | None]:
    try:
        mat = loadmat(path)
    except NotImplementedError as error:
        raise ValueError(
            f"{path} is a MATLAB v7.3/HDF5 file, which scipy.io.loadmat cannot "
            "read. Convert it to a standard MAT file before training.") from error
    labels = _labels_from_mat(mat)
    views = _orient_views(
        _views_from_mat(mat), labels, feature_range=feature_range)
    if labels is not None and labels.size != views[0].shape[0]:
        raise ValueError("Label length does not match the aligned views.")
    return views, labels


def load_uci6(path: str | Path) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Load UCI6 from DMVCVAE's MATLAB layout or UCI's raw text directory."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"UCI6 data not found: {path}. See data/README.md.")
    if path.is_dir():
        return _load_uci_text_directory(path)
    mat = loadmat(path)
    if "X" not in mat:
        raise KeyError("Expected MATLAB variable 'X' (a 1x6 cell array).")
    cells = np.asarray(mat["X"], dtype=object).reshape(-1)
    if len(cells) != 6:
        raise ValueError(f"UCI6 requires six views, found {len(cells)}.")
    views = [_minmax(np.asarray(cell, dtype=np.float32)) for cell in cells]
    if tuple(view.shape[1] for view in views) != UCI6_DIMS:
        raise ValueError(f"Unexpected UCI6 view dimensions: {[view.shape[1] for view in views]} (expected {UCI6_DIMS}).")
    if len({view.shape[0] for view in views}) != 1:
        raise ValueError("All UCI6 views must have the same sample count and aligned row order.")
    labels = np.asarray(mat["Y"]).reshape(-1).astype(np.int64) if "Y" in mat else None
    if labels is not None and labels.shape[0] != views[0].shape[0]:
        raise ValueError("Y length does not match the views.")
    return views, labels


def load_multiview_dataset(
    path: str | Path,
    dataset: str = "auto",
) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Load UCI6 or a conventional aligned multi-view MATLAB dataset.

    Ground-truth values are returned for reporting only. The caller must not
    pass them into model fitting, GMM initialization, or teacher construction.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"Multi-view dataset not found: {source}. See data/README.md.")
    kind = str(dataset).strip().lower().replace("-", "_")
    if kind in {"uci", "uci6", "mfeat", "multiple_features"}:
        return load_uci6(source)
    if kind == "auto" and source.is_dir():
        return load_uci6(source)
    if source.is_dir():
        raise ValueError(
            f"Dataset '{dataset}' expects a MATLAB file, not directory {source}.")
    feature_range = (-1.0, 1.0) if kind in {
        "caltech7", "caltech101_7"
    } else (0.0, 1.0)
    views, labels = _load_mat_multiview(
        source, feature_range=feature_range)
    if kind == "bdgp":
        if len(views) != 2:
            raise ValueError(f"BDGP requires two views; found {len(views)}.")
        if views[0].shape[0] != 2500:
            raise ValueError(
                "The standard BDGP benchmark has 2,500 aligned samples; "
                f"found {views[0].shape[0]}.")
        if labels is not None and np.unique(labels).size != 5:
            raise ValueError(
                "The standard BDGP benchmark has five classes; found "
                f"{np.unique(labels).size}.")
    if kind in {"caltech7", "caltech101_7"}:
        if len(views) != 6:
            raise ValueError(
                f"Caltech101-7 requires six views; found {len(views)}.")
        if views[0].shape[0] != 1474:
            raise ValueError(
                "The standard Caltech101-7 benchmark has 1,474 aligned "
                f"samples; found {views[0].shape[0]}.")
        dimensions = tuple(view.shape[1] for view in views)
        if dimensions != CALTECH7_DIMS:
            raise ValueError(
                "Unexpected Caltech101-7 view dimensions: "
                f"{dimensions} (expected {CALTECH7_DIMS}).")
        if labels is not None and np.unique(labels).size != 7:
            raise ValueError(
                "The standard Caltech101-7 benchmark has seven classes; "
                f"found {np.unique(labels).size}.")
    return views, labels

def _validate_views(views: list[np.ndarray]) -> list[np.ndarray]:
    if tuple(view.shape[1] for view in views) != UCI6_DIMS:
        raise ValueError(f"Unexpected UCI6 view dimensions: {[view.shape[1] for view in views]} (expected {UCI6_DIMS}).")
    if len({view.shape[0] for view in views}) != 1:
        raise ValueError("All UCI6 views must have the same sample count and aligned row order.")
    return views


def _load_uci_text_directory(path: Path) -> tuple[list[np.ndarray], np.ndarray]:
    source_files = {"pix": "mfeat-pix", "fou": "mfeat-fou", "fac": "mfeat-fac", "zer": "mfeat-zer", "kar": "mfeat-kar", "mor": "mfeat-mor"}
    missing = [filename for filename in source_files.values() if not (path / filename).is_file()]
    if missing:
        raise FileNotFoundError(f"UCI text dataset directory is missing: {', '.join(missing)}")
    views = [_minmax(np.loadtxt(path / source_files[name], dtype=np.float32)) for name in ("pix", "fou", "fac", "zer", "kar", "mor")]
    _validate_views(views)
    if views[0].shape[0] != 2000:
        raise ValueError(f"The original UCI Multiple Features dataset has 2,000 rows; found {views[0].shape[0]}.")
    # UCI stores 200 samples each for digits 0 through 9, in that order.
    return views, np.repeat(np.arange(10, dtype=np.int64), 200)
