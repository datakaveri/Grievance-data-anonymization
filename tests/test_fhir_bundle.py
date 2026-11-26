"""Checks for the FHIR job: path patterns, XHTML narratives, bundle context, salts, output.

Run from the repository root:  python -m unittest discover -s tests
Every bundle here is synthetic: the names, numbers and addresses are made up
(the Aadhaar numbers are Verhoeff-valid test values, not real ones). No models
are loaded: model output is simulated, as in test_pipeline_steps.py.
"""

import hashlib
import hmac
import json
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import batch_pipeline  # noqa: E402
from anonymizer import pipeline  # noqa: E402
from anonymizer.config import BatchError  # noqa: E402
from anonymizer.fhir import context as bundle_context  # noqa: E402
from anonymizer.fhir import rawjson, xhtml  # noqa: E402
from anonymizer.fhir.paths import iter_string_leaves, pattern_matches  # noqa: E402
from anonymizer.jobs import fhir_bundle, table  # noqa: E402
from anonymizer.ner import models  # noqa: E402
from anonymizer import redaction  # noqa: E402

XHTML = "http://www.w3.org/1999/xhtml"
AADHAAR = "234567890124"  # passes the Verhoeff check; synthetic
PATHS = [
    "Condition.note[].text",
    "DiagnosticReport.conclusion",
    "Composition.section[].text.div",
    "Patient.text.div",
]


def synthetic_bundle():
    """A small bundle: one patient, a relative, a doctor, a hospital, and free text that repeats them."""
    return {
        "resourceType": "Bundle",
        "id": "bundle-1",
        "type": "document",
        "entry": [
            {
                "fullUrl": "urn:uuid:pat-1",
                "resource": {
                    "resourceType": "Patient",
                    "id": "pat-1",
                    "text": {
                        "status": "generated",
                        "div": f'<div xmlns="{XHTML}"><p>Patient <b>Ramesh</b> Kumar Yadav, '
                               f'Aadhaar 2345 6789 0124</p></div>',
                    },
                    "identifier": [
                        {"system": "https://uidai.gov.in/aadhaar", "value": "2345 6789 0124"},
                        {"system": "https://hospital.example/mrn", "value": "MRN-77812"},
                    ],
                    "name": [{"use": "official", "given": ["Ramesh", "Kumar"], "family": "Yadav"}],
                    "telecom": [{"system": "phone", "value": "+91 98765 43210"}],
                    "gender": "male",
                    "birthDate": "1970-01-01",
                    "address": [{"line": ["H.No. 12, Gali Number 4, Shanti Vihar"], "city": "Rohtak",
                                 "postalCode": "124001"}],
                },
            },
            {
                "resource": {
                    "resourceType": "RelatedPerson",
                    "id": "rel-1",
                    "patient": {"reference": "Patient/pat-1"},
                    "name": [{"text": "Savitri Devi"}],
                    "telecom": [{"system": "phone", "value": "9812345678"}],
                }
            },
            {"resource": {"resourceType": "Practitioner", "id": "dr-1", "name": [{"given": ["Anjali"], "family": "Mehra"}]}},
            {"resource": {"resourceType": "Organization", "id": "org-1", "name": "Shanti Seva Hospital"}},
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "cond-1",
                    "code": {"coding": [{"system": "http://snomed.info/sct", "code": "38341003",
                                         "display": "Hypertensive disorder"}], "text": "Hypertension"},
                    "subject": {"reference": "Patient/pat-1"},
                    "note": [
                        {"text": "Ramesh Kumar Yadav seen with wife Savitri Devi. Call 98765 43210 or "
                                 "+91-98123-45678. Aadhaar 2345  6789  0124 (also 2345   6789   0124). "
                                 "Lives at H.No. 12, Gali Number 4, Shanti Vihar, PIN 124001. MRN 77812."},
                        {"text": "BP 150/95 mmHg, review in 2 weeks by Dr. Mehra at Shanti Seva Hospital."},
                    ],
                },
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": "obs-1",
                    "status": "final",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "8480-6", "display": "Systolic BP"}]},
                    "valueQuantity": {"value": 150.0, "unit": "mmHg"},
                    "note": [{"text": "Ramesh says he is fine"}],  # not a configured path
                }
            },
            {
                "resource": {
                    "resourceType": "DiagnosticReport",
                    "id": "dr-report",
                    "status": "final",
                    "code": {"text": "ECG"},
                    "conclusion": "Normal sinus rhythm. Discussed with Mr Yadav.",
                }
            },
            {
                "resource": {
                    "resourceType": "Composition",
                    "id": "comp-1",
                    "status": "final",
                    "type": {"text": "Discharge summary"},
                    "title": "Discharge summary for Ramesh Kumar Yadav",
                    "section": [
                        {
                            "title": "History",
                            "text": {
                                "status": "generated",
                                "div": f'<div xmlns="{XHTML}"><p>Brought by <i>Savitri</i> Devi '
                                       f'(ph. 98123&#160;45678).</p><!-- internal: Ramesh --><ul>'
                                       f'<li>BP &lt; 160</li></ul></div>',
                            },
                        },
                        {"title": "Plan", "text": {"status": "generated", "div": "<div><p>Broken <b>markup</div>"}},
                    ],
                }
            },
        ],
    }


def write_bundle(directory: Path, name: str, bundle, indent=2) -> Path:
    path = directory / name
    path.write_text(json.dumps(bundle, indent=indent, ensure_ascii=False), encoding="utf-8")
    return path


def no_ner(texts, *args, **kwargs):
    return {t: [] for t in texts}


class Job:
    """A temp /app-like tree with config/, data/ and output/, and a run() helper."""

    def __init__(self, test: unittest.TestCase, bundles, block=None, config_extra=None):
        self.tmp = tempfile.TemporaryDirectory()
        test.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for sub in ("config", "data", "output"):
            (self.root / sub).mkdir()
        self.inputs = {name: write_bundle(self.root / "data", name, b) for name, b in bundles.items()}
        block = {"enabled": True, "paths": PATHS, **(block or {})}
        config = {"data_type": "clinical", "clinical": {"fhir_bundle": {"enabled": True, "input_path": "data"},
                                                         "free_text_anonymization": block}}
        config.update(config_extra or {})
        (self.root / "config" / "config.json").write_text(json.dumps(config), encoding="utf-8")

    def run(self, ner=no_ner, env=None):
        environment = {k: v for k, v in os.environ.items() if k not in (redaction.SALTS_FILE_ENV, redaction.SALT_ENV)}
        environment.update(env or {})
        with mock.patch.object(pipeline, "build_ner_index", side_effect=ner), \
                mock.patch.object(models, "TRANSFORMERS_AVAILABLE", True), \
                mock.patch.dict(os.environ, environment, clear=True):
            return batch_pipeline.run(str(self.root / "config"))

    def output(self, name="bundle.json") -> str:
        return (self.root / "output" / name).read_text(encoding="utf-8")

    def json(self, relative: str):
        return json.loads((self.root / relative).read_text(encoding="utf-8"))


def leaf(bundle, *location):
    node = bundle
    for step in location:
        node = node[step]
    return node


class PathPatterns(unittest.TestCase):
    def test_skald_semantics(self):
        cases = [
            ("Condition.note[].text", "Condition.note[].text", True),
            ("condition.NOTE[].Text", "Condition.note[].text", True),       # any case
            ("Condition.note.text", "Condition.note[].text", True),         # [] optional
            ("Condition.note[].text", "Condition.code.text", False),
            ("**.text.div", "Composition.section[].text.div", True),        # ** = any depth
            ("**.text.div", "Patient.text.div", True),
            ("Composition.**.div", "Composition.section[].section[].text.div", True),
            ("*.conclusion", "DiagnosticReport.conclusion", True),
            ("Composition.section[].text.div", "Composition.section[].section[].text.div", False),
            ("DiagnosticReport.conclusion", "Observation.conclusion", False),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(pattern_matches(pattern, path), expected)

    def test_paths_restart_at_each_resource(self):
        bundle = {"resourceType": "Bundle", "entry": [{"resource": {
            "resourceType": "Condition", "note": [{"text": "x"}],
            "contained": [{"resourceType": "Observation", "note": [{"text": "y"}]}]}}]}
        paths = {lf.value: (lf.path, lf.indexed_path, lf.json_path) for lf in iter_string_leaves(bundle)}
        self.assertEqual(paths["x"], ("Condition.note[].text", "Condition.note[0].text", "$.entry[0].resource.note[0].text"))
        self.assertEqual(paths["y"][0], "Observation.note[].text")

    def test_bad_pattern_is_a_config_error(self):
        with self.assertRaisesRegex(BatchError, "not a field name"):
            fhir_bundle.FhirJobSettings.from_blocks({"paths": ["Condition..text"]}, {}, {})

    def test_paths_default_to_skalds_free_text_bucket(self):
        settings = fhir_bundle.FhirJobSettings.from_blocks({}, {}, {"free_text": ["Condition.note[].text"]})
        self.assertEqual(settings.paths, ["Condition.note[].text"])
        with self.assertRaisesRegex(BatchError, "non-empty list"):
            fhir_bundle.FhirJobSettings.from_blocks({}, {}, {})


class RawJson(unittest.TestCase):
    def test_only_the_named_literal_changes(self):
        text = '{"a": 1.50, "b" :[ "x", {"c":"caf\\u00e9"} ],"d":"keep"}'
        out = rawjson.replace_strings(text, {("b", 1, "c"): "caf*"})
        self.assertEqual(out, '{"a": 1.50, "b" :[ "x", {"c":"caf*"} ],"d":"keep"}')
        out = rawjson.replace_strings(text, {("b", 1, "c"): "thé"})
        self.assertIn('"th\\u00e9"', out)  # an escaped literal stays escaped


class Narrative(unittest.TestCase):
    def test_text_nodes_only_markup_kept(self):
        div = f'<div xmlns="{XHTML}" class="x"><p>Seen <b>Ram</b>esh Yadav</p><table><tr><td>A</td><td>B</td></tr></table></div>'
        narrative = xhtml.parse(div)
        self.assertEqual(narrative.text, "Seen Ramesh Yadav\nA\nB")
        start = narrative.text.index("Ramesh")
        out = xhtml.rewrite(narrative, [(start, start + len("Ramesh Yadav"), "*")])
        self.assertEqual(out, f'<div xmlns="{XHTML}" class="x"><p>Seen <b>*</b></p><table><tr><td>A</td><td>B</td></tr></table></div>')
        self.assertTrue(xhtml.is_valid_div(out))

    def test_replacement_is_escaped_and_comments_dropped(self):
        narrative = xhtml.parse(f'<div xmlns="{XHTML}">a &amp; b<!-- Ramesh --></div>')
        self.assertEqual(narrative.text, "a & b")
        self.assertEqual(xhtml.rewrite(narrative, [(0, 1, "<&>")]), f'<div xmlns="{XHTML}">&lt;&amp;&gt; &amp; b</div>')

    def test_html_entities_and_malformed(self):
        self.assertEqual(xhtml.parse(f'<div xmlns="{XHTML}">a&nbsp;b</div>').text, "a\xa0b")
        self.assertIsNone(xhtml.parse("<div><p>open</div>"))
        self.assertIsNone(xhtml.parse("<p>not a div</p>"))
        self.assertTrue(xhtml.is_valid_div(xhtml.PLACEHOLDER_DIV))


class BundleContext(unittest.TestCase):
    def setUp(self):
        self.context = bundle_context.collect(synthetic_bundle())

    def found(self, text):
        return sorted({(h["label"], h["value"]) for h in self.context.hits(text)})

    def test_names_exact_and_normalised(self):
        self.assertIn(("PERSON", "ramesh  KUMAR yadav"), self.found("ramesh  KUMAR yadav came"))
        self.assertIn(("PERSON", "Mehra"), self.found("Dr. Mehra"))
        self.assertEqual(self.found("Rameshwar Yadavendra"), [])  # whole words only

    def test_generic_name_parts_are_not_matched_alone(self):
        context = bundle_context.collect({"resourceType": "Patient", "name": [{"text": "Smt Kumari Patient"}]})
        self.assertEqual([h["value"] for h in context.hits("the patient is smt")], [])

    def test_identifiers_phones_spacing(self):
        found = self.found("ids 234567890124, 2345-6789-0124, 2345   6789  0124, mrn77812, MRN 77812")
        self.assertEqual({v for _, v in found if _ == "Aadhaar"}, {"234567890124", "2345-6789-0124", "2345   6789  0124"})
        self.assertEqual({v for lab, v in found if lab == "Bundle_Identifier"}, {"mrn77812", "MRN 77812"})
        phones = {v for lab, v in self.found("call 098123 45678, +91 9876543210, 9876-543-210") if lab == "Phone_Number"}
        self.assertEqual(phones, {"098123 45678", "+91 9876543210", "9876-543-210"})
        self.assertEqual(self.found("serial 198765432101"), [])  # digits glued on: not the phone

    def test_identifier_hits_hash_under_their_field(self):
        hit = next(h for h in self.context.hits("MRN 77812") if h["label"] == "Bundle_Identifier")
        self.assertEqual(hit["salt_column"], "Patient.identifier[].value")


class FhirJob(unittest.TestCase):
    def setUp(self):
        self.bundle = synthetic_bundle()
        self.job = Job(self, {"bundle.json": self.bundle})

    def test_notes_are_redacted(self):
        summary = self.job.run()
        self.assertEqual(summary["status"], "completed")
        out = json.loads(self.job.output())
        note = leaf(out, "entry", 4, "resource", "note", 0, "text")
        for secret in ("Ramesh", "Yadav", "Savitri", "98765", "43210", "98123", "45678", "6789", "Shanti Vihar",
                       "Gali Number 4", "77812"):
            self.assertNotIn(secret, note)
        self.assertEqual(note.count("XXXX XXXX 0124"), 2)  # Aadhaar with 2 and 3 spaces: masked
        self.assertIn("124XXX", note)                     # PIN code: district digits kept
        second = leaf(out, "entry", 4, "resource", "note", 1, "text")
        self.assertEqual(second, "BP 150/95 mmHg, review in 2 weeks by Dr. * at *.")
        self.assertEqual(leaf(out, "entry", 6, "resource", "conclusion"), "Normal sinus rhythm. Discussed with Mr *.")

    def test_without_bundle_context_rules_still_catch_numbers(self):
        job = Job(self, {"bundle.json": synthetic_bundle()}, block={"context_pii": False})
        job.run()
        note = leaf(json.loads(job.output()), "entry", 4, "resource", "note", 0, "text")
        self.assertEqual(note.count("XXXX XXXX 0124"), 2)  # Aadhaar rule, 2- and 3-space spacing
        self.assertNotIn("98765 43210", note)              # mobile rule
        self.assertIn("Ramesh Kumar Yadav", note)          # names need the models or the context

    def test_model_hits_are_used_too(self):
        def ner(texts, *args, **kwargs):
            out = {}
            for t in texts:
                hits = []
                if "BP 150/95" in t:
                    i = t.index("2 weeks")
                    hits.append({"start": i, "end": i + 7, "label": "PERSON", "source": "Hybrid NER",
                                 "confidence": 0.9, "value": "2 weeks", "categories": {"PERSON": 0.9}})
                out[t] = hits
            return out

        self.job.run(ner=ner)
        out = json.loads(self.job.output())
        self.assertIn("review in * by", leaf(out, "entry", 4, "resource", "note", 1, "text"))

    def test_everything_else_is_byte_identical(self):
        self.job.run()
        raw_in = self.job.inputs["bundle.json"].read_text(encoding="utf-8")
        raw_out = self.job.output()
        audit = self.job.json("output/free_text_audit.json")
        changed = {tuple(_location(c["json_path"])) for c in audit["changes"]}
        self.assertTrue(changed)
        blank = {loc: "" for loc in changed}
        self.assertEqual(rawjson.replace_strings(raw_in, blank), rawjson.replace_strings(raw_out, blank))
        out = json.loads(raw_out)
        # Not configured: left alone even though it names the patient.
        self.assertEqual(leaf(out, "entry", 5, "resource", "note", 0, "text"), "Ramesh says he is fine")
        self.assertEqual(leaf(out, "entry", 7, "resource", "title"), "Discharge summary for Ramesh Kumar Yadav")
        self.assertEqual(leaf(out, "entry", 4, "resource", "code"), leaf(self.bundle, "entry", 4, "resource", "code"))
        self.assertIn('"value": 150.0', raw_out)

    def test_divs_stay_valid_xhtml(self):
        self.job.run()
        out = json.loads(self.job.output())
        divs = [lf.value for lf in iter_string_leaves(out) if lf.location[-1] == "div"]
        self.assertEqual(len(divs), 3)
        for div in divs:
            root = ET.fromstring(div)  # well-formed
            self.assertTrue(xhtml.is_valid_div(div))
            if root.tag != "div":
                self.assertEqual(root.tag, f"{{{XHTML}}}div")
        patient_div = leaf(out, "entry", 0, "resource", "text", "div")
        self.assertEqual(patient_div, f'<div xmlns="{XHTML}"><p>Patient <b>*</b>, Aadhaar XXXX XXXX 0124</p></div>')
        history = leaf(out, "entry", 7, "resource", "section", 0, "text", "div")
        self.assertEqual(history, f'<div xmlns="{XHTML}"><p>Brought by <i>*</i> (ph. *).</p><ul><li>BP &lt; 160</li></ul></div>')
        self.assertEqual(leaf(out, "entry", 7, "resource", "section", 1, "text", "div"), xhtml.PLACEHOLDER_DIV)

    def test_output_is_a_bundle_with_the_same_shape(self):
        self.job.run()
        out = json.loads(self.job.output())
        self.assertEqual(out["resourceType"], "Bundle")
        self.assertEqual(_shape(out), _shape(self.bundle))
        self.assertEqual([e["resource"]["id"] for e in out["entry"]], [e["resource"]["id"] for e in self.bundle["entry"]])

    def test_audit_and_manifest(self):
        self.job.run()
        audit = self.job.json("output/free_text_audit.json")
        record = next(c for c in audit["changes"] if c["fhir_path"] == "Condition.note[0].text")
        self.assertEqual((record["bundle"], record["pattern"], record["resource_id"], record["action"]),
                         ("bundle.json", "Condition.note[].text", "cond-1", "redacted"))
        labels = {d["label"] for d in record["detections"]}
        self.assertTrue({"PERSON", "Phone_Number", "Aadhaar", "Pincode"} <= labels)
        self.assertTrue(all({"start_offset", "end_offset", "technique"} <= set(d) for d in record["detections"]))
        self.assertNotIn("detected_text", json.dumps(audit))  # values only in debug runs
        self.assertNotIn("Ramesh", json.dumps(audit))
        manifest = self.job.json("output/free_text_artifacts.json")
        self.assertEqual(manifest["mode"], "fhir_bundle")
        [entry] = manifest["staged"]
        self.assertEqual((entry["output"], entry["replaces"], entry["changed"]), ("output/bundle.json", "data/bundle.json", True))
        self.assertEqual(entry["sha256"], hashlib.sha256((self.job.root / "output/bundle.json").read_bytes()).hexdigest())
        self.assertFalse(list((self.job.root / "output").glob("*.csv")))
        self.assertFalse(list((self.job.root / "data").glob("*.csv")))

    def test_debug_audit_holds_values(self):
        job = Job(self, {"bundle.json": synthetic_bundle()}, block={"debug": {"enabled": True}})
        job.run()
        self.assertIn("detected_text", json.dumps(job.json("output/free_text_audit.json")))

    def test_identifier_hashes_with_skalds_fhir_salt(self):
        bundle = synthetic_bundle()
        leaf(bundle, "entry", 4, "resource", "note")[1]["text"] = "Old file MRN-77812 found"
        job = Job(self, {"bundle.json": bundle})
        salt = "ab" * 32
        (job.root / "output" / "fhir_bundle_salts.json").write_text(json.dumps({"Patient.identifier[].value": salt}))
        job.run()
        expected = hmac.new(bytes.fromhex(salt), b"MRN-77812", hashlib.sha256).hexdigest()
        out = json.loads(job.output())
        self.assertEqual(leaf(out, "entry", 4, "resource", "note", 1, "text"), f"Old file {expected} found")

    def test_several_bundles_and_a_non_bundle(self):
        other = synthetic_bundle()
        other["id"] = "bundle-2"
        job = Job(self, {"a.json": synthetic_bundle(), "b.json": other, "c.json": {"resourceType": "Patient"}})
        summary = job.run()
        self.assertEqual(summary["bundles"], 3)
        names = sorted(e["output"] for e in job.json("output/free_text_artifacts.json")["staged"])
        self.assertEqual(names, ["output/a.json", "output/b.json", "output/c.json"])
        self.assertEqual(job.output("c.json"), job.inputs["c.json"].read_text(encoding="utf-8"))

    def test_failure_policy(self):
        with mock.patch.object(pipeline, "scan_cell", side_effect=ValueError("boom")):
            with self.assertRaisesRegex(BatchError, "boom"):
                self.job.run()
        job = Job(self, {"bundle.json": synthetic_bundle()}, block={"on_failure": "continue"})
        with mock.patch.object(pipeline, "scan_cell", side_effect=ValueError("boom")):
            job.run()
        out = json.loads(job.output())
        self.assertEqual(leaf(out, "entry", 4, "resource", "note", 0, "text"), "*")
        self.assertEqual(leaf(out, "entry", 0, "resource", "text", "div"), xhtml.PLACEHOLDER_DIV)

    def test_reserved_output_names_refused(self):
        job = Job(self, {"status.json": synthetic_bundle()})
        with self.assertRaisesRegex(BatchError, "reserved"):
            job.run()

    def test_disabled(self):
        job = Job(self, {"bundle.json": synthetic_bundle()}, block={"enabled": False})
        self.assertEqual(job.run()["status"], "disabled")
        self.assertFalse((job.root / "output" / "bundle.json").exists())


class ModeChoice(unittest.TestCase):
    def test_fhir_flag_forms(self):
        self.assertTrue(fhir_bundle.is_fhir_config({"data_type": "x", "x": {"fhir_bundle": True}}))
        self.assertTrue(fhir_bundle.is_fhir_config({"data_type": "x", "x": {"fhir_bundle": {"input_path": "data"}}}))
        self.assertTrue(fhir_bundle.is_fhir_config({"data_type": "x", "x": {}, "fhir_bundle": True}))
        self.assertFalse(fhir_bundle.is_fhir_config({"data_type": "x", "x": {"fhir_bundle": {"enabled": False}}}))
        self.assertFalse(fhir_bundle.is_fhir_config({"data_type": "x", "x": {"free_text_anonymization": {}}}))

    def test_table_configs_still_go_to_the_table_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text(json.dumps({"data_type": "x", "x": {"free_text_anonymization": {"enabled": False}}}))
            with mock.patch.object(table, "run", return_value={"status": "table"}) as table_run:
                self.assertEqual(batch_pipeline.run(str(config)), {"status": "table"})
            table_run.assert_called_once()


def _location(json_path: str):
    import re
    return [int(m.group(1)) if m.group(1) else m.group(2) for m in re.finditer(r"\[(\d+)\]|\.([^.\[]+)", json_path[1:])]


def _shape(node):
    """The bundle with every string replaced by a marker: its structure without its text."""
    if isinstance(node, dict):
        return {k: _shape(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_shape(v) for v in node]
    return "<str>" if isinstance(node, str) else node


if __name__ == "__main__":
    unittest.main()
