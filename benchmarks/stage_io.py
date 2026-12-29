"""Hardened Stage-A/B IO, parsing, and provenance utilities."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> Path:
    """Atomically write UTF-8 text via a temporary file in the same directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def atomic_savez_compressed(path: Path, **arrays: Any) -> Path:
    """Atomically write a compressed NPZ archive via a `.tmp.<pid>.npz` staging file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}.npz")
    try:
        with tmp_path.open("wb") as fh:
            np.savez_compressed(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        return target
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def fetch_with_retry(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    max_retries: int = 3,
    timeout: int = 90,
) -> tuple[Path, str]:
    """Download `url` atomically to `dest` with exponential backoff and SHA-256 verification."""
    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")
    if timeout <= 0:
        raise ValueError(f"timeout must be > 0, got {timeout}")

    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_norm = expected_sha256.strip().lower() if expected_sha256 is not None else None

    if target.exists():
        digest = sha256_file(target)
        if expected_norm is not None and digest != expected_norm:
            raise RuntimeError(
                f"Existing file {target} SHA-256 mismatch: {digest} != {expected_norm}"
            )
        return target, digest

    part = target.with_name(f"{target.name}.part")
    last_err: Exception | None = None
    try:
        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "CellduoReplay/1.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as fh:
                    while chunk := resp.read(1 << 20):
                        fh.write(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                part.unlink(missing_ok=True)
                if attempt >= max_retries - 1:
                    raise
                time.sleep(float(2**attempt))
        else:  # pragma: no cover - defensive
            if last_err is not None:
                raise last_err

        actual = sha256_file(part)
        if expected_norm is not None and actual != expected_norm:
            raise RuntimeError(
                f"Downloaded {url} SHA-256 mismatch: {actual} != {expected_norm}"
            )
        os.replace(part, target)
        return target, actual
    finally:
        part.unlink(missing_ok=True)


def _is_ensembl_gene_id(s: str) -> bool:
    return s.startswith("ENSG") or s.startswith("ENSMUSG")


def _is_ensembl_tx_id(s: str) -> bool:
    return s.startswith("ENST") or s.startswith("ENSMUST")


def normalize_gene_id(
    raw_id: str,
    *,
    ens_to_sym: Mapping[str, str] | None = None,
    tx2gene: Mapping[str, str] | None = None,
) -> str | None:
    """Normalize a raw gene/transcript identifier with GENCODE `_PAR_Y` and pipe stripping.

    Handles GENCODE pipe-delimited headers (`ENST...|ENSG...|...`), `_PAR_Y` pseudoautosomal
    suffixes (`ENSG00000182378.14_PAR_Y`), `SYMBOL_ENSG...` / `ENSG..._SYMBOL` hybrids, and
    human/mouse Ensembl gene (`ENSG*`, `ENSMUSG*`) or transcript (`ENST*`, `ENSMUST*`) lookups
    via `ens_to_sym` / `tx2gene`.
    """
    invalid_tokens = ("", "NA", "NAN", "NONE", "-")
    s = str(raw_id).strip().strip('"').strip("'").upper()
    if s in invalid_tokens or s.startswith("__"):
        return None
    if "|" in s:
        s = s.split("|", 1)[0].strip()
        if s in invalid_tokens or s.startswith("__"):
            return None
    if s.endswith("_PAR_Y"):
        s = s[:-6]

    def _clean_mapped(val: str | None) -> str | None:
        if val is None:
            return None
        v = str(val).strip().strip('"').strip("'").upper()
        return None if (v in invalid_tokens or v.startswith("__")) else v

    for ens_tag in ("_ENSMUSG", "_ENSG"):
        if ens_tag in s:
            left, right_rest = s.split(ens_tag, 1)
            left = left.strip()
            if left and left not in invalid_tokens and not _is_ensembl_gene_id(left):
                return left
            right_full = ens_tag[1:] + right_rest
            if ens_to_sym is None:
                return None
            return _clean_mapped(ens_to_sym.get(right_full) or ens_to_sym.get(right_full.split(".", 1)[0]))

    if _is_ensembl_gene_id(s) and "_" in s:
        parts = s.split("_", 1)
        rhs = parts[1].strip()
        if (
            rhs
            and rhs not in invalid_tokens
            and rhs != "PAR_Y"
            and not rhs.isdigit()
            and not _is_ensembl_gene_id(rhs)
        ):
            return rhs
        if ens_to_sym is None:
            return None
        return _clean_mapped(ens_to_sym.get(parts[0]) or ens_to_sym.get(parts[0].split(".", 1)[0]))

    if _is_ensembl_gene_id(s):
        if ens_to_sym is None:
            return None
        return _clean_mapped(ens_to_sym.get(s) or ens_to_sym.get(s.split(".", 1)[0]))

    if _is_ensembl_tx_id(s):
        if tx2gene is None:
            return None
        return _clean_mapped(tx2gene.get(s) or tx2gene.get(s.split(".", 1)[0]))

    return s


def load_tx2gene(path: Path) -> dict[str, str]:
    """Load transcript-to-gene map indexing both versioned (`ENST*.ver`) and stripped (`ENST*`) keys.

    Strips GENCODE `_PAR_Y` suffixes before indexing so pseudoautosomal transcripts map cleanly.
    """
    p = Path(path)
    opener = gzip.open if p.suffix.lower() == ".gz" else Path.open
    pairs: list[tuple[str, str]] = []
    with opener(p, "rt", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            stripped_line = line.strip()
            if not stripped_line or stripped_line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            tx = parts[0].strip().strip('"').strip("'").upper()
            if tx.endswith("_PAR_Y"):
                tx = tx[:-6]
            gene = parts[1].strip().strip('"').strip("'").upper()
            if not tx or not gene or gene in ("NA", "-", "NAN", "NONE"):
                continue
            pairs.append((tx, gene))

    if not pairs:
        raise ValueError(f"Empty tx2gene mapping in {p.name}")

    # Deterministic two-pass indexing: exact keys first (so explicit versioned/unversioned keys
    # take precedence), then stripped keys if absent.
    sorted_pairs = sorted(pairs)
    mapping: dict[str, str] = {}
    for tx, gene in sorted_pairs:
        if tx not in mapping:
            mapping[tx] = gene

    for tx, gene in sorted_pairs:
        stripped = tx.split(".", 1)[0]
        if stripped != tx and stripped not in mapping:
            mapping[stripped] = gene

    return mapping


def assert_expression_qc(
    values: np.ndarray,
    *,
    mapped_counts: float | None = None,
    total_counts: float | None = None,
    min_mapped_fraction: float = 0.90,
    require_non_negative: bool = True,
    name: str = "expression",
) -> dict[str, Any]:
    """Fail-closed expression QC: `n_nans == 0`, `min_val >= 0`, `mapped_count_frac >= 0.90`."""
    if isinstance(min_mapped_fraction, bool) or not math.isfinite(float(min_mapped_fraction)):
        raise ValueError(f"QC FAIL ({name}): min_mapped_fraction must be finite, got {min_mapped_fraction!r}")
    min_mf = float(min_mapped_fraction)
    if min_mf < 0.0 or min_mf > 1.0:
        raise ValueError(f"QC FAIL ({name}): min_mapped_fraction must be in [0, 1], got {min_mf!r}")

    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError(f"QC FAIL ({name}): empty expression array")

    n_nans = int(np.isnan(arr).sum())
    n_inf = int(np.isinf(arr).sum())
    if n_nans != 0:
        raise ValueError(f"QC FAIL ({name}): n_nans={n_nans} (required == 0)")
    if n_inf != 0:
        raise ValueError(f"QC FAIL ({name}): n_inf={n_inf} (required == 0)")

    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if require_non_negative and min_val < 0.0:
        raise ValueError(f"QC FAIL ({name}): min_val={min_val:.6g} < 0.0")

    mapped_frac: float | None = None
    if (mapped_counts is None) != (total_counts is None):
        raise ValueError(f"QC FAIL ({name}): supply both mapped_counts and total_counts, or neither")
    if mapped_counts is not None and total_counts is not None:
        if isinstance(mapped_counts, bool) or isinstance(total_counts, bool):
            raise ValueError(f"QC FAIL ({name}): mapped_counts and total_counts must be numeric, not bool")
        mc = float(mapped_counts)
        tc = float(total_counts)
        if not math.isfinite(mc) or mc < 0.0:
            raise ValueError(f"QC FAIL ({name}): mapped_counts={mapped_counts!r} must be finite and >= 0")
        if not math.isfinite(tc) or tc <= 0.0:
            raise ValueError(f"QC FAIL ({name}): total_counts={total_counts!r} must be finite and > 0")
        if mc > tc * (1.0 + 1e-9):
            raise ValueError(
                f"QC FAIL ({name}): mapped_counts={mc} > total_counts={tc}"
            )
        mapped_frac = min(1.0, mc / tc)
        if mapped_frac < min_mf:
            raise ValueError(
                f"QC FAIL ({name}): mapped_count_frac={mapped_frac:.4f} < {min_mf:.4f}"
            )

    return {
        "n_nans": n_nans,
        "n_inf": n_inf,
        "min_val": min_val,
        "max_val": max_val,
        "mapped_count_frac": mapped_frac,
        "qc_pass": True,
    }


def parse_count_table_fail_closed(
    path: Path,
    *,
    id_col_candidates: Sequence[str] = ("gene_id", "name", "gene", "gene_symbol", "symbol", "target_id"),
    val_col_candidates: Sequence[str] = ("expected_count", "numreads", "counts", "count", "est_counts", "read_count"),
    ens_to_sym: Mapping[str, str] | None = None,
    tx2gene: Mapping[str, str] | None = None,
    min_mapped_fraction: float = 0.90,
    delimiter: str | None = None,
    compressed: bool | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Fail-closed single-sample count table parser with zero silent column fallbacks.

    Requires BOTH the identifier column and the value column to match explicit header candidates
    unambiguously (never silently falls back to column 0 or another index, and rejects headers
    where multiple distinct candidates match), uses `csv.reader` with `utf-8-sig` BOM handling,
    strips `_PAR_Y` via `normalize_gene_id`, sums duplicate mapped symbols, and enforces
    fail-closed QC assertions (`n_nans == 0`, `min_val >= 0`, `mapped_count_frac >= min_mapped_fraction`).
    """
    p = Path(path)
    use_gzip = (p.suffix.lower() == ".gz") if compressed is None else bool(compressed)
    opener = gzip.open if use_gzip else Path.open

    with opener(p, "rt", encoding="utf-8-sig", errors="replace", newline="") as fh:
        first_line = fh.readline()
        if not first_line or not first_line.strip():
            raise ValueError(f"Empty or missing header in {p.name}")
        if delimiter is None:
            delim = "\t" if "\t" in first_line else ","
        else:
            delim = delimiter
        header = [c.strip() for c in next(csv.reader([first_line], delimiter=delim))]
        hl = [c.lower() for c in header]

        def _resolve_required_col(candidates: Sequence[str], kind: str) -> int:
            cand_lower = [c.strip().lower() for c in candidates]
            matched_cols: list[tuple[str, int]] = []
            for cand in cand_lower:
                matches = [i for i, col in enumerate(hl) if col == cand]
                if len(matches) > 1:
                    raise ValueError(
                        f"Ambiguous {kind} column {cand!r} appears {len(matches)} times in {p.name}: {header}"
                    )
                if len(matches) == 1:
                    matched_cols.append((cand, matches[0]))
            if not matched_cols:
                raise ValueError(
                    f"No matching {kind} column in {p.name} (no silent fallback allowed). "
                    f"Expected one of {list(candidates)}, got header {header}"
                )
            if len(matched_cols) > 1:
                raise ValueError(
                    f"Ambiguous {kind} columns in {p.name}: multiple candidates matched "
                    f"{[c for c, _ in matched_cols]} in header {header}"
                )
            return matched_cols[0][1]

        id_col = _resolve_required_col(id_col_candidates, "ID")
        val_col = _resolve_required_col(val_col_candidates, "count/value")
        if id_col == val_col:
            raise ValueError(f"ID column and value column resolved to the same index {id_col} in {p.name}")
        expected_ncols = len(header)

        acc: dict[str, float] = {}
        raw_vals: list[float] = []
        total_counts = 0.0
        mapped_counts = 0.0
        n_rows = 0
        n_unmapped_rows = 0

        reader = csv.reader(fh, delimiter=delim)
        for line_no, parts in enumerate(reader, start=2):
            if not parts or not any(cell.strip() for cell in parts):
                continue
            if len(parts) != expected_ncols:
                raise ValueError(
                    f"Column count mismatch in {p.name} line {line_no}: "
                    f"expected {expected_ncols}, got {len(parts)}"
                )
            raw_val_str = parts[val_col].strip()
            try:
                val = float(raw_val_str)
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric value {raw_val_str!r} in {p.name} line {line_no}"
                ) from exc
            if not math.isfinite(val):
                raise ValueError(f"Non-finite value {raw_val_str!r} in {p.name} line {line_no}")
            if val < 0.0:
                raise ValueError(f"Negative count value {val} in {p.name} line {line_no}")

            n_rows += 1
            raw_vals.append(val)
            total_counts += val
            sym = normalize_gene_id(parts[id_col], ens_to_sym=ens_to_sym, tx2gene=tx2gene)
            if sym:
                acc[sym] = acc.get(sym, 0.0) + val
                mapped_counts += val
            else:
                n_unmapped_rows += 1

    if n_rows == 0:
        raise ValueError(f"No data rows found in {p.name}")

    qc = assert_expression_qc(
        np.asarray(raw_vals, dtype=np.float64),
        mapped_counts=mapped_counts,
        total_counts=total_counts,
        min_mapped_fraction=min_mapped_fraction,
        require_non_negative=True,
        name=p.name,
    )
    qc["n_rows"] = n_rows
    qc["n_mapped_genes"] = len(acc)
    qc["n_unmapped_rows"] = n_unmapped_rows
    qc["id_col"] = header[id_col]
    qc["val_col"] = header[val_col]
    return acc, qc


def validate_tx2gene_mapping(
    mapped_counts: float,
    total_counts: float,
    genes: Sequence[str],
    *,
    required_markers: Sequence[str] = ("CD3D", "CD3E", "CD3G", "CD247", "B2M", "ICAM1"),
    min_mapped_fraction: float = 0.90,
) -> float:
    """Fail-closed validation of transcript-to-gene mapping yield and required markers."""
    if not math.isfinite(mapped_counts) or mapped_counts < 0.0:
        raise ValueError(f"mapped_counts must be finite and >= 0, got {mapped_counts!r}")
    if not math.isfinite(total_counts) or total_counts <= 0.0:
        raise ValueError(f"total_counts must be finite and > 0, got {total_counts!r}")

    mapped_fraction = float(mapped_counts) / float(total_counts)
    if mapped_fraction < float(min_mapped_fraction):
        raise ValueError(
            f"Mapped count fraction {mapped_fraction:.4f} < required {min_mapped_fraction:.4f}"
        )

    gene_set = {str(g).strip().upper() for g in genes}
    missing = [str(m).strip().upper() for m in required_markers if str(m).strip().upper() not in gene_set]
    if missing:
        raise ValueError(f"Required marker(s) missing from mapped genes: {missing}")

    return mapped_fraction


def build_stage_a_provenance(
    repo_root: Path,
    script_path: Path,
    prior_paths: Mapping[str, Path],
    *,
    tx2gene_path: Path | None = None,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Capture git commit, cleanliness, script hash, and basename-keyed prior hashes."""
    repo = Path(repo_root)
    script = Path(script_path)

    commit_res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    git_commit = commit_res.stdout.strip()

    status_res = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    git_dirty = bool(status_res.stdout.strip())
    if git_dirty and not allow_dirty:
        raise RuntimeError(
            "FAIL-CLOSED: Git working tree is dirty; commit changes before Stage-A freeze "
            "or pass allow_dirty=True."
        )

    prior_sha256: dict[str, str] = {}
    for _, raw_prior in prior_paths.items():
        p = Path(raw_prior)
        bname = p.name
        if bname in prior_sha256:
            raise ValueError(f"Duplicate prior filename in prior_paths: {bname!r}")
        prior_sha256[bname] = sha256_file(p)

    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "code_sha256": sha256_file(script),
        "prior_sha256": prior_sha256,
        "tx2gene_sha256": sha256_file(Path(tx2gene_path)) if tx2gene_path is not None else None,
    }


def _validate_bundle_filename(npz_name: Any, bundle_dir: Path) -> Path:
    if not isinstance(npz_name, str) or not npz_name:
        raise ValueError(f"Invalid bundle npz filename: {npz_name!r}")
    if (
        ".." in npz_name
        or "/" in npz_name
        or "\\" in npz_name
        or ":" in npz_name
        or os.path.isabs(npz_name)
        or Path(npz_name).name != npz_name
    ):
        raise ValueError(f"Bundle filename escapes containment: {npz_name!r}")

    resolved_dir = bundle_dir.resolve()
    candidate = (bundle_dir / npz_name).resolve()
    if candidate.parent != resolved_dir:
        raise ValueError(f"Resolved bundle path {candidate} escapes {resolved_dir}")
    return candidate


def verify_stage_b_envelope(
    manifest_path: Path,
    expected_manifest_sha256: str,
    bundle_dir: Path,
    raw_paths: Mapping[str, Path] | Path,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Verify Stage-A manifest, raw input hashes, strict bundle containment, and NPZ digests."""
    m_path = Path(manifest_path)
    b_dir = Path(bundle_dir)

    actual_manifest_sha = sha256_file(m_path)
    expected_m_norm = expected_manifest_sha256.strip().lower()
    if actual_manifest_sha != expected_m_norm:
        raise RuntimeError(
            f"Stage-A manifest SHA-256 mismatch: {actual_manifest_sha} != {expected_m_norm}"
        )

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Stage-A manifest must be a JSON object")

    if isinstance(raw_paths, Mapping):
        raw_sha_map = manifest.get("raw_sha256s")
        if raw_sha_map is None:
            raw_sha_map = manifest.get("raw_sha256")
        if isinstance(raw_sha_map, Mapping):
            if set(raw_sha_map.keys()) != set(raw_paths.keys()):
                raise ValueError(
                    f"Raw file key mismatch: expected {sorted(raw_sha_map.keys())}, "
                    f"got {sorted(raw_paths.keys())}"
                )
            for key, rpath in raw_paths.items():
                actual_raw = sha256_file(Path(rpath))
                exp_raw = str(raw_sha_map[key]).strip().lower()
                if actual_raw != exp_raw:
                    raise RuntimeError(
                        f"Raw file {key!r} SHA-256 mismatch: {actual_raw} != {exp_raw}"
                    )
        elif isinstance(raw_sha_map, str) and len(raw_paths) == 1:
            only_path = next(iter(raw_paths.values()))
            actual_raw = sha256_file(Path(only_path))
            exp_raw = raw_sha_map.strip().lower()
            if actual_raw != exp_raw:
                raise RuntimeError(
                    f"Raw file SHA-256 mismatch: {actual_raw} != {exp_raw}"
                )
        else:
            raise ValueError("Manifest missing matching raw_sha256 mapping")
    else:
        exp_raw_val = manifest.get("raw_sha256")
        if not isinstance(exp_raw_val, str):
            raise ValueError("Manifest missing string raw_sha256")
        actual_raw = sha256_file(Path(raw_paths))
        if actual_raw != exp_raw_val.strip().lower():
            raise RuntimeError(
                f"Raw file SHA-256 mismatch: {actual_raw} != {exp_raw_val.strip().lower()}"
            )

    manifest_bundles = manifest.get("bundles")
    if not isinstance(manifest_bundles, Mapping) or not manifest_bundles:
        raise ValueError("Manifest missing non-empty 'bundles' mapping")

    bundles: dict[str, dict[str, np.ndarray]] = {}
    for arm_name, binfo in manifest_bundles.items():
        if not isinstance(binfo, Mapping):
            raise ValueError(f"Invalid bundle entry for {arm_name!r}")
        npz_path = _validate_bundle_filename(binfo.get("npz"), b_dir)
        exp_b_sha = str(binfo.get("sha256", "")).strip().lower()
        actual_b_sha = sha256_file(npz_path)
        if actual_b_sha != exp_b_sha:
            raise RuntimeError(
                f"Bundle {arm_name!r} SHA-256 mismatch: {actual_b_sha} != {exp_b_sha}"
            )
        with np.load(npz_path, allow_pickle=False) as z:
            bundles[str(arm_name)] = {k: np.asarray(z[k]) for k in z.files}

    return manifest, bundles


def parse_delimited_sum_duplicates(
    path: Path,
    *,
    gene_col_name: str | None,
    selected_cols: Sequence[str],
    delimiter: str = ",",
    compressed: bool | None = None,
    require_non_negative: bool = False,
) -> tuple[list[str], np.ndarray]:
    """Parse delimited expression table with exact column whitelist and duplicate-row summation.

    Returns `(genes, matrix)` where `genes` is sorted ascending and `matrix` has shape
    `(len(selected_cols), len(genes))` with `dtype=np.float64`.
    """
    if not selected_cols:
        raise ValueError("selected_cols must be non-empty")
    if len(set(selected_cols)) != len(selected_cols):
        raise ValueError("Duplicate column names in selected_cols")

    p = Path(path)
    use_gzip = (p.suffix.lower() == ".gz") if compressed is None else bool(compressed)
    opener = gzip.open if use_gzip else Path.open

    with opener(p, "rt", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        header = next(reader, None)
        if header is None or not any(cell.strip() for cell in header):
            raise ValueError(f"Empty or missing header in {p}")
        header = [h.strip() for h in header]

        first_data_row: list[str] | None = None
        for row in reader:
            if row and any(cell.strip() for cell in row):
                first_data_row = row
                break
        if first_data_row is None:
            raise ValueError(f"No data rows found in {p}")

        if gene_col_name is None:
            gene_col = 0
            if len(first_data_row) == len(header) + 1:
                header = ["__row_id__"] + header
            expected_ncols = len(header)
            if len(first_data_row) != expected_ncols:
                raise ValueError(
                    f"Column count mismatch on first data row: "
                    f"expected {expected_ncols}, got {len(first_data_row)}"
                )
        else:
            gene_matches = [i for i, h in enumerate(header) if h == gene_col_name]
            if not gene_matches:
                raise ValueError(f"Missing gene column {gene_col_name!r} in header")
            if len(gene_matches) > 1:
                raise ValueError(f"Duplicate gene column {gene_col_name!r} in header")
            gene_col = gene_matches[0]
            expected_ncols = len(header)

        header_idx: dict[str, list[int]] = {}
        for idx, name in enumerate(header):
            header_idx.setdefault(name, []).append(idx)

        selected_indices: list[int] = []
        for col in selected_cols:
            matches = header_idx.get(col, [])
            if not matches:
                raise ValueError(f"Missing selected column {col!r} in header")
            if len(matches) > 1:
                raise ValueError(f"Duplicate selected column {col!r} in header")
            if matches[0] == gene_col:
                raise ValueError(f"Selected column {col!r} collides with gene column")
            selected_indices.append(matches[0])

        gene_sums: dict[str, np.ndarray] = {}
        n_sel = len(selected_indices)

        def _process_row(row: list[str]) -> None:
            if len(row) != expected_ncols:
                raise ValueError(
                    f"Column count mismatch: expected {expected_ncols}, got {len(row)}"
                )
            gene = row[gene_col].strip().upper()
            if gene.endswith("_PAR_Y"):
                gene = gene[:-6]
            if not gene:
                raise ValueError("Empty gene identifier in data row")
            vals = np.empty(n_sel, dtype=np.float64)
            for pos, ci in enumerate(selected_indices):
                raw_val = row[ci].strip()
                val = float(raw_val)
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite value {raw_val!r} for gene {gene!r}")
                if require_non_negative and val < 0.0:
                    raise ValueError(f"Negative value {val} for gene {gene!r} (require_non_negative=True)")
                vals[pos] = val
            if gene in gene_sums:
                gene_sums[gene] += vals
            else:
                gene_sums[gene] = vals

        _process_row(first_data_row)
        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                continue
            _process_row(row)

    genes = sorted(gene_sums.keys())
    mat = np.stack([gene_sums[g] for g in genes], axis=1).astype(np.float64, copy=False)
    return genes, mat
