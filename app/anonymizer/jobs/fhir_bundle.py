"""The FHIR job: NER-clean the free text of FHIR Bundles, writing bundles back as bundles.

    run(config_path, root) -> summary dict        (CLI: app/batch_pipeline.py, chosen
                                                   when the config asks for fhir_bundle)

SKALD's fhir_bundle flow releases the paths of its free_text bucket as they
are, trusting that they were cleaned upstream. This is that upstream step:

  read     find + validate the config; the bundles (fhir_bundle.input_path, or
           every .json in data/); in each, the string leaves matching
           free_text_anonymization.paths, and the bundle's own personal data
           (fhir/context.py)
  run      every matched leaf -> pipeline.anonymize(), all bundles in one model
           pass; narrative divs as their text nodes (fhir/xhtml.py), plain
           strings as they are; the bundle's own names / IDs / phones are added
           to the rule detections of its leaves
  write    per input bundle, output/<same file name>: the input with only the
           changed leaves rewritten (fhir/rawjson.py) — never CSV, never
           flattened; the audit JSON (one record per changed leaf); and the
           artifact manifest that tells the enclave which data/ file each
           cleaned bundle replaces

Every input bundle gets an output file, changed or not, so the enclave can
replace data/ wholesale.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..cleanup import normalize_source_text
from ..config import (
    BatchError,
    DetectionSettings,
    load_config_file,
    resolve_config_file,
    resolve_path,
)
from ..debug import reports as debug_reports
from ..fhir import context as bundle_context
from ..fhir import rawjson, xhtml
from ..fhir.paths import Leaf, PathPatternError, compile_pattern, iter_string_leaves, pattern_matches
from ..ner import models
from ..pipeline import anonymize
from ..redaction import REDACTED, SALTS_FILE_ENV, FHIR_SALTS_FILE_NAME

MODE = "fhir_bundle"
MANIFEST_VERSION = 1

# What redaction hashes text-found IDs under when no bundle field names them
# (redaction.ColumnSalts falls back to this key, then ANON_HASH_SALT, then a run salt).
FREE_TEXT_SALT_COLUMN = "free_text"

# output/ names the enclave reserves for itself and SKALD (P3DX_SDK
# _FTA_RESERVED_OUTPUT_NAMES), plus SKALD's FHIR key file: a bundle may not be
# staged over any of them.
RESERVED_OUTPUT_NAMES = {
    "status.json", "pipeline.log", "manifest.json",
    "generalized.csv", "generalized.json", "generalized.xlsx", "generalized.xls",
    FHIR_SALTS_FILE_NAME,
}

DEFAULT_AUDIT = "output/free_text_audit.json"
DEFAULT_MANIFEST = "output/free_text_artifacts.json"
DEFAULT_STAGED_DIR = "output"


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────


def _truthy_block(value: Any) -> bool:
    """fhir_bundle: true, or an object without enabled: false."""
    if isinstance(value, dict):
        return value.get("enabled", True) is not False
    return value is True


def find_blocks(config: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """(dataset, free_text_anonymization block, fhir_bundle block) of a config.

    The dataset is config[data_type] when that is an object, else the config
    itself. Each block is looked up in the dataset first, then at the top
    level — the same places the enclave looks (P3DX_SDK _find_free_text_block).
    A fhir_bundle given as true becomes {}.
    """
    data_type = config.get("data_type")
    dataset = config.get(data_type) if isinstance(data_type, str) and isinstance(config.get(data_type), dict) else config
    free_text = dataset.get("free_text_anonymization", config.get("free_text_anonymization", {}))
    if not isinstance(free_text, dict):
        raise BatchError("free_text_anonymization must be an object")
    fhir = dataset.get("fhir_bundle", config.get("fhir_bundle"))
    if fhir is None and data_type == MODE:
        fhir = dataset
    return dataset, free_text, (fhir if isinstance(fhir, dict) else {})


def is_fhir_config(config: Dict[str, Any]) -> bool:
    """True when the config asks for the FHIR job: a fhir_bundle that is true / enabled,
    data_type "fhir_bundle", or free_text_anonymization.input_format "fhir_bundle"."""
    data_type = config.get("data_type")
    dataset = config.get(data_type) if isinstance(data_type, str) and isinstance(config.get(data_type), dict) else {}
    free_text = dataset.get("free_text_anonymization", config.get("free_text_anonymization"))
    if isinstance(free_text, dict) and free_text.get("input_format") == MODE:
        return True
    if data_type == MODE:
        return True
    return _truthy_block(dataset.get("fhir_bundle")) or _truthy_block(config.get("fhir_bundle"))


@dataclass
class FhirJobSettings:
    """Validated free_text_anonymization settings of the FHIR job.

    paths               FHIR path patterns whose string leaves are cleaned
    staged_dir          where cleaned bundles go, under their input file names
    audit_output_path   JSON audit, one record per changed leaf
    manifest_path       artifact manifest for the enclave (which file replaces which)
    on_failure          "fail" aborts on a leaf error; "continue" suppresses that leaf
    context_pii         also redact the bundle's own names / IDs / phones (default on)
    detection           cutoff, allow/deny lists... (DetectionSettings)
    """

    paths: List[str]
    staged_dir: str = DEFAULT_STAGED_DIR
    audit_output_path: str = DEFAULT_AUDIT
    manifest_path: str = DEFAULT_MANIFEST
    on_failure: str = "fail"
    context_pii: bool = True
    detection: DetectionSettings = field(default_factory=DetectionSettings)

    @classmethod
    def from_blocks(cls, block: Dict[str, Any], dataset: Dict[str, Any], fhir: Dict[str, Any]) -> "FhirJobSettings":
        """Validate up front, so a bad config fails before any model work.

        The paths come from free_text_anonymization.paths; without it, from
        SKALD's own free_text bucket (fhir_bundle.free_text, or the dataset's
        free_text list) — the same patterns SKALD releases unchanged.
        """
        paths = block.get("paths")
        origin = "free_text_anonymization.paths"
        if paths is None:
            for origin, candidate in (("fhir_bundle.free_text", fhir.get("free_text")), ("free_text", dataset.get("free_text"))):
                if candidate is not None:
                    paths = candidate
                    break
        if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
            raise BatchError(
                "free_text_anonymization.paths must be a non-empty list of FHIR path patterns "
                "(e.g. \"Condition.note[].text\"); without it, fhir_bundle.free_text is used"
            )
        for pattern in paths:
            try:
                compile_pattern(pattern)
            except PathPatternError as exc:
                raise BatchError(f"{origin}: {exc}") from None
        on_failure = block.get("on_failure", "fail")
        if on_failure not in {"fail", "continue"}:
            raise BatchError("free_text_anonymization.on_failure must be 'fail' or 'continue'")
        context_pii = block.get("context_pii", True)
        if not isinstance(context_pii, bool):
            raise BatchError("free_text_anonymization.context_pii must be true or false")
        settings = cls(
            paths=list(paths),
            staged_dir=block.get("staged_output_dir") or DEFAULT_STAGED_DIR,
            audit_output_path=block.get("audit_output_path") or DEFAULT_AUDIT,
            manifest_path=block.get("artifact_manifest_path") or DEFAULT_MANIFEST,
            on_failure=on_failure,
            context_pii=context_pii,
            detection=DetectionSettings.from_block(block),
        )
        for key, value in (("audit_output_path", settings.audit_output_path), ("artifact_manifest_path", settings.manifest_path)):
            if Path(value).suffix.lower() != ".json":
                raise BatchError(f"free_text_anonymization.{key} must end with '.json'")
        return settings


# ─────────────────────────────────────────────────────────────────────────────
# The job
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class _Target:
    """One leaf to clean: where it is, what kind it is, and the text detection runs on."""

    leaf: Leaf
    pattern: str
    kind: str                                  # "text" or "xhtml"
    text: str                                  # what goes to the pipeline ("" = nothing to scan)
    narrative: Optional[xhtml.Narrative] = None


@dataclass
class _Bundle:
    path: Path
    raw: str
    bom: str
    data: Any
    is_bundle: bool
    targets: List[_Target] = field(default_factory=list)
    context: bundle_context.BundleContext = field(default_factory=bundle_context.BundleContext)
    leaves_seen: int = 0


def run(config_path: str, root: Optional[str] = None) -> Dict[str, Any]:
    """Clean the configured free-text paths of every input bundle; return a short summary."""
    # ── read ──────────────────────────────────────────────────────────────
    config_arg = Path(config_path).resolve()
    config_file = resolve_config_file(config_arg)
    config_dir = config_arg if config_arg.is_dir() else config_file.parent
    work_root = Path(root).resolve() if root else config_dir.parent
    config = load_config_file(config_file)
    dataset, block, fhir = find_blocks(config)

    if block.get("enabled") is not True:
        print("[FHIR] free_text_anonymization.enabled is false; nothing written.")
        return {"status": "disabled"}
    if not models.TRANSFORMERS_AVAILABLE:
        raise BatchError(
            "NER dependencies are not installed. Run 'pip install -r requirements.txt' "
            "and 'python app/model_setup.py' before running the FHIR job."
        )
    settings = FhirJobSettings.from_blocks(block, dataset, fhir)
    debug = debug_reports.debug_settings(block)
    include_values = debug["enabled"] and debug["include_values"]
    staged_dir = resolve_path(settings.staged_dir, work_root)
    inputs = resolve_inputs(dataset, block, fhir, work_root)
    _check_output_names(inputs, staged_dir, settings, work_root)
    _use_skald_salts(staged_dir)

    started = time.time()
    bundles = [_read_bundle(path, settings) for path in inputs]
    targets = sum(len(b.targets) for b in bundles)
    print(
        f"[FHIR] {len(bundles)} bundle(s); {targets} free-text leaves match {len(settings.paths)} path pattern(s).",
        flush=True,
    )
    for b in bundles:
        if b.context:
            print(f"[FHIR] {b.path.name}: bundle context {bundle_context.describe(b.context)}", flush=True)

    # ── run ───────────────────────────────────────────────────────────────
    # The "column" of a leaf is its bundle's index: it picks the bundle context
    # (extra_hits); every leaf hashes under the free_text salt unless a context
    # hit names its own column.
    detection = replace(settings.detection, normalize_source_text=False)  # done per leaf in _read_bundle
    results = anonymize(
        ((str(i), t.text) for i, b in enumerate(bundles) for t in b.targets if t.text),
        detection,
        include_values=include_values,
        extra_hits=lambda column, text: bundles[int(column)].context.hits(text),
        salt_column=lambda column: FREE_TEXT_SALT_COLUMN,
    )
    model_seconds = time.time() - started

    # ── write ─────────────────────────────────────────────────────────────
    changes: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    staged: List[Dict[str, Any]] = []
    per_bundle: List[Dict[str, Any]] = []
    for i, b in enumerate(bundles):
        new_values: Dict[Tuple, str] = {}
        for target in b.targets:
            result = results.get((str(i), target.text)) if target.text else None
            new_value, record = _clean_leaf(b, target, result, settings, failures)
            if record is not None:
                new_values[target.leaf.location] = new_value
                changes.append(record)
        out_text = _rewrite_bundle(b, new_values)
        out_path = staged_dir / b.path.name
        _write_atomically(out_path, (b.bom + out_text).encode("utf-8"))
        digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
        staged.append(
            {
                "output": _relative(out_path, work_root),
                "replaces": _relative(b.path, work_root),
                "sha256": digest,
                "changed": bool(new_values),
            }
        )
        per_bundle.append(
            {
                "bundle": b.path.name,
                "is_bundle": b.is_bundle,
                "string_leaves": b.leaves_seen,
                "free_text_leaves": len(b.targets),
                "leaves_changed": len(new_values),
            }
        )

    elapsed = time.time() - started
    audit_path = resolve_path(settings.audit_output_path, work_root)
    _write_json(
        audit_path,
        {
            "mode": MODE,
            "paths": settings.paths,
            "bundles": per_bundle,
            "changes": changes,
            "failures": failures,
            "timing": {"seconds": round(elapsed, 2), "leaves": targets,
                       "leaves_per_second": round(targets / elapsed, 2) if elapsed > 0 else None},
        },
    )
    manifest_path = resolve_path(settings.manifest_path, work_root)
    _write_json(
        manifest_path,
        {
            "version": MANIFEST_VERSION,
            "mode": MODE,
            # The enclave copies each "output" over its "replaces" (same file
            # name, in place) after checking the sha256, instead of writing
            # data/<stem>.csv as it does for the table job.
            "staged": staged,
            "audit": _relative(audit_path, work_root),
        },
    )
    print(
        f"[FHIR] Wrote {len(staged)} bundle(s) to {staged_dir}; changed leaves: {len(changes)}; "
        f"failures: {len(failures)}; {elapsed:.1f}s ({model_seconds:.1f}s detection, "
        f"{targets / elapsed if elapsed else 0:.1f} leaves/s)",
        flush=True,
    )
    print(f"[FHIR] Artifact manifest: {manifest_path}", flush=True)
    return {
        "status": "completed",
        "bundles": len(staged),
        "leaves": targets,
        "changed": len(changes),
        "failures": len(failures),
        "seconds": elapsed,
        "manifest_path": str(manifest_path),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Reading
# ─────────────────────────────────────────────────────────────────────────────


def resolve_inputs(dataset: Dict[str, Any], block: Dict[str, Any], fhir: Dict[str, Any], work_root: Path) -> List[Path]:
    """The bundle files: fhir_bundle.input_path (SKALD's own key; a file or a directory),
    else source_input_path, else every .json in data/ — never recursing, and
    skipping SKALD's salts file the way SKALD does."""
    configured = fhir.get("input_path") or block.get("source_input_path") or dataset.get("source_input_path")
    target = resolve_path(configured, work_root) if configured else work_root / "data"
    if not target.exists():
        raise BatchError(f"FHIR input not found: {target}")
    if target.is_file():
        return [target]
    files = sorted(
        p for p in target.iterdir()
        if p.is_file() and p.suffix.lower() == ".json" and p.name != FHIR_SALTS_FILE_NAME
    )
    if not files:
        raise BatchError(f"No .json bundle found in {target}")
    return files


def _check_output_names(inputs: List[Path], staged_dir: Path, settings: FhirJobSettings, work_root: Path) -> None:
    own = {resolve_path(settings.audit_output_path, work_root).resolve(), resolve_path(settings.manifest_path, work_root).resolve()}
    names = [p.name for p in inputs]
    if len(set(names)) != len(names):
        raise BatchError("Two input bundles share a file name; their cleaned copies would overwrite each other")
    for path in inputs:
        out = (staged_dir / path.name).resolve()
        if path.name in RESERVED_OUTPUT_NAMES:
            raise BatchError(f"Input bundle {path.name!r} has a name reserved for the pipeline's own output files")
        if out == path.resolve():
            raise BatchError(f"Input bundle {path} is inside the output directory; it would be overwritten")
        if out in own:
            raise BatchError(f"Input bundle {path.name!r} has the name of the audit or manifest file")


def _use_skald_salts(staged_dir: Path) -> None:
    """Hash with SKALD's fhir_bundle_salts.json when the run did not name a salts file.

    It is looked for in the output directory, where SKALD keeps it between runs
    so their pseudonyms match. Read only: this job never creates or changes it.
    """
    if os.environ.get(SALTS_FILE_ENV, "").strip():
        return
    candidate = staged_dir / FHIR_SALTS_FILE_NAME
    if candidate.is_file():
        os.environ[SALTS_FILE_ENV] = str(candidate)
        print(f"[FHIR] Hashing with SKALD's {FHIR_SALTS_FILE_NAME} from {staged_dir}", flush=True)


def _read_bundle(path: Path, settings: FhirJobSettings) -> _Bundle:
    try:
        raw = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise BatchError(f"Could not read {path} as UTF-8: {exc}") from exc
    bom = "﻿" if raw.startswith("﻿") else ""
    raw = raw[len(bom):]
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise BatchError(f"{path.name} is not valid JSON: {exc}") from exc
    is_bundle = isinstance(data, dict) and data.get("resourceType") == "Bundle"
    bundle = _Bundle(path, raw, bom, data, is_bundle)
    if not is_bundle:
        # SKALD skips it too ("not a FHIR Bundle"); staged unchanged so data/ is swapped whole.
        print(f"[FHIR][WARN] {path.name} is not a FHIR Bundle (resourceType != \"Bundle\"); copied unchanged.", flush=True)
        return bundle
    clean = normalize_source_text if settings.detection.normalize_source_text else (lambda text: text)
    for leaf in iter_string_leaves(data):
        bundle.leaves_seen += 1
        pattern = next((p for p in settings.paths if pattern_matches(p, leaf.path)), None)
        if pattern is None or not leaf.value.strip():
            continue
        if leaf.location and leaf.location[-1] == "div":
            narrative = xhtml.parse(leaf.value)
            bundle.targets.append(_Target(leaf, pattern, "xhtml", narrative.text if narrative else "", narrative))
        else:
            bundle.targets.append(_Target(leaf, pattern, "text", clean(leaf.value)))
    if settings.context_pii:
        bundle.context = bundle_context.collect(data)
    return bundle


# ─────────────────────────────────────────────────────────────────────────────
# Writing
# ─────────────────────────────────────────────────────────────────────────────


def _clean_leaf(b: _Bundle, target: _Target, result, settings: FhirJobSettings, failures: List[Dict[str, Any]]):
    """(new value, audit record) for one leaf, or (None, None) when it stays as it is."""
    leaf = target.leaf
    record = {
        "bundle": b.path.name,
        "json_path": leaf.json_path,
        "fhir_path": leaf.indexed_path,
        "pattern": target.pattern,
        "resource_type": leaf.resource_type,
        "resource_id": leaf.resource_id,
        "kind": target.kind,
        # start/end offsets of the detections count characters of this text:
        "offsets_in": "narrative_text" if target.kind == "xhtml" else "value",
    }
    if target.kind == "xhtml" and target.narrative is None:
        # Not well-formed: it cannot be scanned, so it is not released.
        return xhtml.PLACEHOLDER_DIV, {**record, "action": "narrative_replaced", "reason": "div is not well-formed XHTML",
                                       "detections": []}
    if result is not None and result.error is not None:
        failures.append({**record, "error": result.error})
        if settings.on_failure == "fail":
            raise BatchError(f"Anonymization failed in {b.path.name} at {leaf.indexed_path}: {result.error}")
        # Never release a value that could not be scanned.
        suppressed = xhtml.PLACEHOLDER_DIV if target.kind == "xhtml" else REDACTED
        return suppressed, {**record, "action": "suppressed_after_error", "detections": []}

    detections = [] if result is None else result.audit
    if target.kind == "xhtml":
        narrative = target.narrative
        if not detections and not narrative.comments:
            return None, None
        new_value = xhtml.rewrite(narrative, result.spans if result is not None else [])
        action = "redacted" if detections else "comments_removed"
        if not xhtml.is_valid_div(new_value):
            new_value, action = xhtml.PLACEHOLDER_DIV, "narrative_replaced"
    else:
        if not detections:
            return None, None
        new_value, action = result.text, "redacted"
    if new_value == leaf.value:  # e.g. only an Age, which is kept
        return None, None
    entries = []
    for entry in detections:
        item = {k: entry[k] for k in ("label", "source", "technique", "confidence", "start_offset", "end_offset")}
        if "detected_text" in entry:  # debug.include_values only — personal data
            item["detected_text"] = entry["detected_text"]
        entries.append(item)
    return new_value, {**record, "action": action, "detections": entries}


def _rewrite_bundle(b: _Bundle, new_values: Dict[Tuple, str]) -> str:
    """The bundle text with the changed leaves rewritten; checked to differ in nothing else."""
    if not new_values:
        return b.raw
    out = rawjson.replace_strings(b.raw, new_values)
    expected = json.loads(b.raw)
    for location, value in new_values.items():
        node = expected
        for step in location[:-1]:
            node = node[step]
        node[location[-1]] = value
    if json.loads(out) != expected or expected.get("resourceType") != "Bundle":
        raise BatchError(f"{b.path.name}: the rewritten bundle differs from the input beyond the cleaned leaves")
    return out


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _write_atomically(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".fta-", suffix=path.suffix, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    _write_atomically(path, json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"))
