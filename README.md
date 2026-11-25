# Grievance Data PII Anonymization

Removes personal data from free-text grievance records written in English, Hindi
(Devanagari) and romanised Hindi, before the data is handed to SKALD. Two kinds of
detector work together:

* **Rules (regex)** for structured identifiers: Aadhaar, PAN, phone numbers (+91),
  Haryana family IDs (PPP), FIR / case / land-record numbers, dates, e-mail, bank
  accounts, and a catch-all for ID-shaped codes.
* **NER models** for names, places and organisations: `ai4bharat/IndicNER` and
  `Davlan/xlm-roberta-base-ner-hrl`, merged per line, with filters that keep
  everyday words ("ATR", "complainant", "Sir") from being hidden as names.

Everything runs locally on CPU. No text is sent to any external service.

---

## How the code is organised

The code has three layers. Entry scripts only parse the command line. A **job**
handles one input shape: it reads the input into `(column, text)` pairs, hands
them to the **pipeline**, and writes each result back where it came from. The
pipeline (`anonymizer/pipeline.py`) is the one place where the flow is written
out, and each of its four steps is one module. Region-specific knowledge is kept
in separate rule files.

```text
app/
├── batch_pipeline.py        Entry: anonymize table columns (Docker ENTRYPOINT) -> jobs/table.py
├── json_remarks.py          Entry: anonymize "remarks" fields of nested JSON  -> jobs/nested_json.py
├── ner_report.py            Entry: NER comparison report (Excel + JSON), redacts nothing
├── model_setup.py           Entry: download the NER models into the HF cache (Docker build)
│
├── anonymizer/
│   ├── jobs/                JOBS — one per input shape
│   │   ├── table.py            table columns -> staged CSV for SKALD + audit JSON
│   │   └── nested_json.py      *remark* fields of nested JSON -> same JSON + report
│   ├── config.py            find / validate the dataset config (DetectionSettings, TableJobSettings)
│   │
│   ├── pipeline.py          PIPELINE — the flow, steps 1-4, once per distinct value
│   ├── cleanup.py           1. clean source text (HTML entities, broken legacy-font Hindi)
│   ├── rules/               2. WHAT the regex detectors look for
│   │   ├── generic.py          e-mail, card, IP, numeric dates, user/patient IDs, age, deny list
│   │   ├── india.py            Aadhaar, PAN, DL, vehicle, voter ID, passport, bank, IFSC, UPI,
│   │   │                       GSTIN, ABHA, phones, Hindi dates, reference numbers, catch-all IDs,
│   │   │                       PIN codes, Hindi word lists
│   │   ├── haryana.py          PPP family ID, complaint number, Haryana record words,
│   │   │                       NER exemptions, review fixes: names next to S/o, posts, "Ke House"
│   │   └── __init__.py         the order the rules run in (it decides ties)
│   ├── scanner.py           2. HOW: run the rules over each line
│   ├── ner/                 3. model detection
│   │   ├── models.py           model registry, loading, runtime knobs
│   │   ├── inference.py        batching, long-line chunking, whole-corpus passes
│   │   ├── spans.py            whole-word snapping, cleanup, merging both models
│   │   ├── filters.py          clear titles, grammar words, everyday vocabulary, allow-lists
│   │   └── index.py            infer each distinct line once, map entities back onto cells
│   ├── redaction.py         4. pool rule + model detections, apply the per-type policy
│   ├── text.py                 shared helpers (word positions, Indic word characters, scripts)
│   └── debug/                  profiling.py (step timing, peak memory), reports.py (debug reports)
│
└── report/                  The NER comparison report (reuses steps 2 and 3)
    ├── readers.py           TXT / DOCX / HTML / JSON / CSV -> text
    ├── parallel_ner.py      one worker thread per model
    ├── writers.py           4-sheet Excel workbook + per-model JSON
    ├── records.py           report data model
    └── cli.py               command line

config/grievance/            Haryana grievance dataset configs (one per table) + order.txt
tests/                       unittest suite: every rule's documented examples, and the pipeline steps
```

Every regex rule carries a comment with what it matches, an example it catches,
what it deliberately leaves alone, and why it exists. `#NN` in a comment refers to
the issue number in the reviewer's sheet (`data/ner_issues/ner_issues.xlsx`) that
motivated it.

### What happens to a cell

1. **Cleanup** (`cleanup.py`) — `&#039;` becomes `'`; invalid Devanagari sign
   sequences from legacy-font conversion are repaired (`शिक्ष़्ाा` → `शिक्षा`).
2. **Rules** (`scanner.py`, `rules/`) — every rule runs on every line, in a fixed
   order. Devanagari digits are read as ASCII digits.
3. **Models** (`ner/`) — each *distinct* line of the dataset is run through both
   models once. Spans are grown to whole words (Hindi vowel signs included), cleaned,
   merged across models, and filtered for false positives.
4. **Redaction** (`redaction.py`) — rule and model detections are pooled; overlapping
   ones become one replacement. Its policy comes from a detection that covers the whole
   span (rules before models, specific rules before broad ones); if none does, the span
   becomes `*`, so a partial mask is never applied to text it was not made for.

| Detected type | Replacement |
| :--- | :--- |
| Person, location, organisation, phone | `*` |
| Aadhaar | `XXXX XXXX 0124` |
| PAN | `ABCDE****F` |
| Bank account | `******0000` |
| Card | `XXXX-XXXX-XXXX-1111` |
| E-mail | `ra****@gmail.com` |
| Date | `XX-XX-2025` (4-digit year kept); `XX-XX` when the year is not written in full |
| PIN code | `132XXX` |
| Age | kept |
| Everything else (complaint number / PPP / Voter ID / reference and ID numbers / IFSC / UPI …) | HMAC-SHA256 keyed by the salt, as SKALD 4's `hashing_with_salt`. Salt: `ANON_HASH_SALTS_FILE` when set — SKALD's own key file, so a value hashes as in SKALD's column: `tabular_hash_salts.json` (complaint number → `regno` salt, PPP ID → `pppid`, phone → `mobile`, anything else → `free_text`, which the file must hold) or `nested_json_salt.json` (its one `hash_salt`). Else `ANON_HASH_SALT` (one salt everywhere), else a random salt per column and run. Never put a salt in a config, and keep the key file outside this repository: it is public. |

---

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export HF_TOKEN=...                # needed once to download the gated ai4bharat/IndicNER
python app/model_setup.py          # caches both models

# Anonymize a table (see "Table job" for the config)
python app/batch_pipeline.py --config config/config.json

# FHIR Bundles: same entrypoint, config with fhir_bundle (see "FHIR job")
python app/batch_pipeline.py --config config/fhir/config.json

# Remarks fields of nested JSON records
python app/json_remarks.py data/ --out output/json_remarks \
    --config config/grievance/jan_samvaad_reminders.json

# Compare what each model finds (Excel + JSON report)
python app/ner_report.py --input path/to/documents/ --output output/report.xlsx
python app/ner_report.py --text "Shri Ramesh Kumar, Aadhaar 2345 6789 0123" --output output/inline.xlsx

# Tests (no models needed, a few seconds)
python -m unittest discover -s tests
```

### Docker

```bash
DOCKER_BUILDKIT=1 docker build --secret id=hf_token,env=HF_TOKEN -t grievance-anonymizer .
docker run --rm -v $(pwd)/config:/app/config:ro -v $(pwd)/data:/app/data \
    -v $(pwd)/output:/app/output grievance-anonymizer
# or: docker compose up --build
```

The container runs the table job on the config it finds in `/app/config`.

---

## Table job (`app/batch_pipeline.py` → `anonymizer/jobs/table.py`)

Anonymizes configured columns of a CSV / XLSX / JSON table. Settings live in the
`free_text_anonymization` object of the dataset config:

| Config key | Default | Description |
| :--- | :---: | :--- |
| `enabled` | — | Must be `true` for the job to write a staged file. |
| `columns` | — | Columns to anonymize. All must exist in the input. |
| `staged_input_path` | — | Where the anonymized CSV is written (must end in `.csv`). |
| `audit_output_path` | — | Optional JSON audit of every replacement. |
| `minimum_confidence` | `0.0` | Model detections below this are ignored (the grievance configs use `0.75`). |
| `on_failure` | `"fail"` | `"fail"` aborts on a cell error; `"continue"` records it. |
| `ner_batch_size` | `256` | Lines per inference call — progress granularity only. |
| `normalize_source_text` | `true` | Run the cleanup step. The staged CSV carries the cleaned text. |
| `reference_keywords` | built-in | Regexes for record labels that are also ordinary words ("Case No. 45", "मकान नं. 1919"): a "No." marker or a number/year shape (`45/2025`) must follow. The number, and further numbers of a list ("No. 140 & 141"), are hashed. Replaces the default list (India + Haryana, see `rules/`); `[]` turns it off. |
| `strong_reference_keywords` | built-in | Labels always followed by their number (FIR, मुकदमा, अभियोग, खसरा, ID…): the marker is optional ("FIR 140"). |
| `ner_allow_terms` | `[]` | Local terms the models tag that are never personal ("ATR", "Jan Samvaad"). Matched against the whole entity, ignoring case, spacing and common spelling variants. They also clear the same text when the context rule takes it for a name ("hamare" in "hamare ke ghar"); the deny and official-post lists still win. Build it from the debug `debug_ner_terms.json` report — but never add officials' names, which also rank high there. |
| `ner_deny_terms` | `[]` | Names a reviewer confirmed the models miss; always redacted as PERSON wherever they appear as whole words. Real names belong here, in the config next to the data, never in code. |
| `ner_redact_labels` | `["PERSON", "LOCATION", "ORGANIZATION"]` | Model entity types to redact. `["PERSON"]` leaves place and organisation names in the text; a name the models merged into a place ("Ramesh Kumar Nagar" typed LOCATION) is still redacted when its PERSON score reaches `minimum_confidence`. Regex rules (phones, PIN codes, IDs …) are not affected. |
| `official_post_terms` | `[]` | An official's post with its place or office ("ACP City Sonipat", "SDO(PR) Hisar-2"), which points to one person. Always redacted as ORGANIZATION, as whole words in any case and spacing, longest term first — also when `ner_redact_labels` keeps organisations. The grievance configs list the posts the models found in each table's earlier runs. |
| `keep_rule_labels` | `[]` | Rule labels whose detections are left in the text. The grievance configs set `["Reference_Number", "ID_Number"]`: labelled numbers (FIR, khasra, house, plot …) and unlabelled IDs stay visible, while complaint numbers (`Complaint_ID`) and identity numbers (Aadhaar, PAN, PPP, phone, bank, voter ID, DL, vehicle, passport, e-mail) keep their own rules. |

`source_input_path` (in the dataset object) points at the input; without it the job
uses the single data file in `data/`, as SKALD does.

> **Hardcoded exemptions (temporary).** `NER_ALLOW_TERMS` in
> `app/anonymizer/rules/haryana.py` exempts "Milk", "Mark" and "kindly undetake" in
> every dataset. The models tag "Milk" as a place ("the said Milk Booth") and the verb
> "Mark" as a name ("Complaint is Mark to CIA-3"); the general filters deliberately
> leave both alone because they never clear locations ("Model Town" is plain English)
> or capitalised names ("Lucky", "Sunny"). "kindly undetake" carries a typo no
> dictionary knows. The cost: a person or place called just "Mark" or "Milk" is not
> redacted. Remove an entry once a general rule covers it.

### How it scales

NER runs **once over the whole job**, not once per cell: every distinct line across
the configured columns is inferred exactly once in real mini-batches and projected
back onto every cell containing it. On a real grievance export roughly four in five
complaint bodies are duplicates, so deduplication removes most of the work. Models
load one at a time and are released after their pass, so peak memory is about one
model (~1 GB).

### Debug instrumentation

Set `debug.enabled` in the `free_text_anonymization` block (or `ANON_DEBUG=1`).
Off by default and free when off.

| Debug key | Default | Description |
| :--- | :---: | :--- |
| `enabled` | `false` | Step profiling, per-row attribution and the NER-term report. |
| `include_values` | `true` | Write the detected PII text into the reports. **This writes unredacted personal data to disk** — set it to `false`, or leave debugging off, anywhere that matters, such as in the TEE. |
| `max_rows` | `0` (all) | Cap the rows listed in the attribution report. |
| `profile_output_path` | `<audit>.debug_profile.json` | Per-step and per-model time and peak RSS. |
| `attribution_output_path` | `<audit>.debug_detections.json` | Per-row detections, machine-readable. |
| `attribution_text_path` | `<audit>.debug_detections.txt` | Per-row detections, human-readable. |
| `ner_terms_path` | `<audit>.debug_ner_terms.json` | Most-redacted model strings with their allow-list key (needs `include_values`). |

`<audit>` is `audit_output_path` without its extension. Example attribution lines:

```
Row 2
    [remarks] PERSON 'Amit Sharma'  <- XLM-RoBERTa, IndicNER  (conf 1.00, suppress)
    [remarks] Phone_Number '98765 43210'  <- Regex  (conf 1.00, suppress)
```

A model hit names the model(s) whose raw span overlaps the merged entity.

### Environment variables

| Variable | Default | Description |
| :--- | :---: | :--- |
| `HF_TOKEN` | `""` | Needed to download the gated `ai4bharat/IndicNER`. Without it the model is skipped and the job runs with XLM-RoBERTa alone — check the log. |
| `NER_CORPUS_BATCH_SIZE` | `256` | Lines per inference call (progress granularity); `ner_batch_size` overrides it. |
| `NER_TENSOR_BATCH_SIZE` | `0` (auto) | Sequences per forward pass. They pad to the batch's longest, so bigger is not better; auto picks `max(8, 4 × threads)`. Measured at 2 threads: 43 ms/line at 8, 52 at 16, 63 unbatched, 64 at 32. `1` disables batching. |
| `NER_TORCH_THREADS` | `0` (keep 4) | Torch CPU threads. Benchmark before raising it — on a hybrid-core laptop CPU more threads measured slower. |
| `NER_QUANTIZE` | unset | Dynamic INT8 quantization. **Not for production anonymization**: ~1.5× faster but it found 386 entities where fp32 found 481 (only 290 shared) — a fifth of names and places unmasked. |
| `ANON_DEBUG` | unset | `1` turns on debug instrumentation without editing the config. |

### Performance

Measured on a reference grievance export (6,000 rows, 17,913 cells, 7,833 distinct
lines), CPU only: per-cell NER took 2,032 s, corpus NER **1,035 s**, with identical
detections. The gain grows with the data: on the full 181,430-row export, 544,193
cells reduce to 172,804 distinct lines (3.15×). Inference is the floor — about 43 ms
per distinct line per model at 2 threads — and line-level inference parallelises
almost perfectly, so more vCPUs convert directly into wall time.

---

## FHIR job (`app/batch_pipeline.py` → `anonymizer/jobs/fhir_bundle.py`)

Same entrypoint and NER pipeline as the table job; chosen when the config asks for
SKALD's `fhir_bundle` flow (`"fhir_bundle": true`, or an `fhir_bundle` object without
`"enabled": false`, in the dataset object or at the top level). SKALD releases the
paths of its `free_text` bucket unchanged, trusting they were cleaned upstream: this
job is that upstream step. It never writes CSV and never flattens a bundle.

```json
{
  "data_type": "clinical",
  "clinical": {
    "fhir_bundle": { "enabled": true, "input_path": "data", "...": "SKALD's own keys" },
    "free_text_anonymization": {
      "enabled": true,
      "paths": ["Condition.note[].text", "DiagnosticReport.conclusion", "Composition.section[].text.div"],
      "minimum_confidence": 0.75
    }
  }
}
```

| Config key (`free_text_anonymization`) | Default | Description |
| :--- | :---: | :--- |
| `enabled` | — | Must be `true`. |
| `paths` | SKALD's `fhir_bundle.free_text` | FHIR path patterns whose string leaves are cleaned — the same patterns as SKALD's free_text bucket. A path starts at the resourceType and restarts at every nested resource (`Bundle.entry[].resource`, `contained[]`); `[]` marks an array (optional when matching); `*` is one field, `**` any depth (`**.text.div`); case-insensitive. Leaves not matched are never touched. |
| `context_pii` | `true` | Also redact the bundle's own personal data where its free text repeats it (below). |
| `audit_output_path` | `output/free_text_audit.json` | One record per changed leaf. |
| `artifact_manifest_path` | `output/free_text_artifacts.json` | Which cleaned file replaces which input — read by the enclave. |
| `staged_output_dir` | `output` | Where the cleaned bundles go, under their input file names. |
| `on_failure` | `"fail"` | `"fail"` aborts on a leaf error; `"continue"` suppresses that leaf (`"*"`, or the placeholder div) and records it. |
| detection keys | as the table job | `minimum_confidence`, `ner_redact_labels`, `ner_allow_terms`, `ner_deny_terms`, `official_post_terms`, `keep_rule_labels`, `reference_keywords`, `normalize_source_text`, `debug` … |

`columns` and `staged_input_path` are not used in FHIR mode. Input: SKALD's
`fhir_bundle.input_path` (a bundle or a directory of them), else `source_input_path`,
else every `.json` in `data/` (not recursive; `fhir_bundle_salts.json` skipped). A
JSON file that is not a Bundle is copied through unchanged, as SKALD skips it.

**Output.** `output/<input file name>` for every input bundle, changed or not: the
input with only the changed string literals rewritten, so every other byte —
indentation, `\u` escapes, decimals such as `1.50` — is identical; the job re-parses
the result and fails if anything beyond the cleaned leaves differs. The manifest:

```json
{"version": 1, "mode": "fhir_bundle",
 "staged": [{"output": "output/b.json", "replaces": "data/b.json", "sha256": "…", "changed": true}],
 "audit": "output/free_text_audit.json"}
```

The enclave (P3DX-SE-manager `_swap_fhir_bundles_into_data`) copies each `output`
over its `replaces` after checking the sha256 — data/<bundle>.json is replaced in
place, never data/<stem>.csv — and refuses to start SKALD if any other `.json` is left
in `data/`.

**Narratives** (`*.text.div`). Detection runs over the text nodes only, joined in
document order (a newline where a block element separates them, nothing between
inline ones, so `<b>Ram</b>esh` reads as "Ramesh"). Replacements are written back into
the text nodes they cover; tags, attributes and the `xmlns` declaration are kept
byte for byte. Comments are removed (released but never scanned). Attribute values
(`title`, `alt`) are not scanned. HTML entities such as `&nbsp;` become numeric
references. A div that is not well-formed XML, or would not be after rewriting, is
replaced by `<div xmlns="http://www.w3.org/1999/xhtml"><p>[narrative withheld]</p></div>`.

**Bundle context.** Personal data the bundle states in its structured fields is
redacted wherever its own free text repeats it, even when the models miss it:
`name` (whole name and each given/family part of 3+ letters that is not a title or a
generic word), `identifier[].value`, `telecom` (phones by their last 10 digits, with or
without +91/0 and separators; e-mails), `address` (text, each line, PIN) of Patient,
RelatedPerson, Practitioner, Person and Patient.contact, and Organization name / alias.
Matching is exact or normalised only (case, spacing, separators), whole words — never
fuzzy. Identifiers typed as Aadhaar (by system/type) keep the Aadhaar mask; others are
hashed as `Bundle_Identifier`.

**Hashing.** As the table job (HMAC-SHA256, SKALD's `hashing_with_salt`). With
`ANON_HASH_SALTS_FILE` pointing at SKALD's `fhir_bundle_salts.json` (or, when the
variable is unset, that file found in `output/`), an identifier found through the
bundle context hashes under the salt of the field it came from
(`Patient.identifier[].value`; a key matches exactly or as a path pattern), so the
token in the note equals SKALD's token for the field. Other hashed values use the
file's `free_text` salt if present, else `ANON_HASH_SALT`, else one random salt per run.
The job reads that file; it never creates or changes it.

**Audit.** One record per changed leaf: bundle, `json_path`, `fhir_path`
(`Condition.note[0].text`), matched pattern, resource type and id, action and the
detections (label, source, technique, confidence, offsets into the value or, for a
narrative, into its joined text). The detected text itself only with
`debug.include_values` in a debug run, as for the table job.

**Throughput.** A synthetic bundle with 100 free-text leaves (notes of 1–3
sentences, 10 narrative divs) took 19.4 s inside the job, ~17 s of it the two models,
and 25 s wall clock with interpreter start, on 4 vCPUs and 1.1 GB peak RSS. All
bundles of a run share one model pass, so a run is bounded by its number of distinct
lines (see the table job's Performance). The enclave's limit is `timeout_seconds` in
the `free_text_anonymization` block of P3DX-SE-manager's `config.yml` (default 3600).

---

## NER comparison report (`app/ner_report.py`)

An evaluation tool: it runs the rules and each model separately and writes an Excel
workbook (Summary, PII Detection, NER Comparison, Anonymization sheets) plus
`<output>.json`, `<output>_IndicNER.json`, `<output>_XLM_RoBERTa.json` and
`<output>_Hybrid.json`. It redacts nothing.

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--input`, `-i` | — | A `.txt` / `.docx` / `.doc` / `.html` / `.json` / `.csv` file, or a folder of them. |
| `--text`, `-t` | — | Inline text instead of files (`\n` escapes honoured). One of `--input` / `--text` is required. |
| `--output`, `-o` | `pii_ner_report.xlsx` | Workbook path; the JSON files are written next to it. |
| `--ner-batch-size` | `24` | Lines per worker mini-batch. |
| `--queue-size` | `64` | Bound on each worker queue. |
| `--hf_token` | `$HF_TOKEN` | HuggingFace token. |

## anamika_ner (library for Spark and Ray workers)

`app/anamika_ner` exposes the engine as a library: `load(dir_or_blob_url, expected_sha256)`
verifies every model file against a pinned manifest digest (`model-manifest.json`),
`spans(texts)` returns character spans, `redact(texts, Policy())` replaces them.
Inference is offline and nothing logs input text. Adapters: `anamika_ner.actor.NerActor`
(Ray) and `anamika_ner.spark.ner_map_in_arrow`. Install with `pip install .[engine,spark]`;
tests: `pytest` (a fake engine; set `ANAMIKA_NER_REAL_MODEL_DIR` and
`ANAMIKA_NER_REAL_SHA256` for the optional real-model test).
