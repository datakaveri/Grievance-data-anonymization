"""Per-bundle context (anamika_ner.bundlecontext): port of skald-fta 1.5.0 tests/test_fhir_bundle.py::BundleContext
plus the Ray-facing mask() step. Fake data only. The parity test runs against the skald-fta checkout when present."""

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

from anamika_ner import bundlecontext
from anamika_ner.bundlecontext import collect, mask

SKALD_APP = Path.home() / "Downloads/anamika-compute/skald-fta-release/app"
XHTML = "http://www.w3.org/1999/xhtml"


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



@pytest.fixture()
def context():
    return collect(synthetic_bundle())


def found(context, text):
    return sorted({(h["label"], h["value"]) for h in context.hits(text)})


def test_names_exact_and_normalised(context):
    assert ("PERSON", "ramesh  KUMAR yadav") in found(context, "ramesh  KUMAR yadav came")
    assert ("PERSON", "Mehra") in found(context, "Dr. Mehra")
    assert found(context, "Rameshwar Yadavendra") == []  # whole words only


def test_generic_name_parts_are_not_matched_alone():
    c = collect({"resourceType": "Patient", "name": [{"text": "Smt Kumari Patient"}]})
    assert [h["value"] for h in c.hits("the patient is smt")] == []


def test_identifiers_phones_spacing(context):
    f = found(context, "ids 234567890124, 2345-6789-0124, 2345   6789  0124, mrn77812, MRN 77812")
    assert {v for lab, v in f if lab == "Aadhaar"} == {"234567890124", "2345-6789-0124", "2345   6789  0124"}
    assert {v for lab, v in f if lab == "Bundle_Identifier"} == {"mrn77812", "MRN 77812"}
    phones = {v for lab, v in found(context, "call 098123 45678, +91 9876543210, 9876-543-210") if lab == "Phone_Number"}
    assert phones == {"098123 45678", "+91 9876543210", "9876-543-210"}
    assert found(context, "serial 198765432101") == []  # digits glued on: not the phone


def test_identifier_hits_hash_under_their_field(context):
    hit = next(h for h in context.hits("MRN 77812") if h["label"] == "Bundle_Identifier")
    assert hit["salt_column"] == "Patient.identifier[].value"


def test_email_pincode_organisation_and_contained():
    c = collect({"resourceType": "Bundle", "entry": [{"resource": {
        "resourceType": "Patient", "name": [{"text": "Test Person"}],
        "telecom": [{"system": "email", "value": "Test.Person@example.com"}],
        "address": [{"postalCode": "132001"}],
        "contained": [{"resourceType": "Organization", "name": "Testville Care Centre"}]}}]})
    got = {(h["label"], h["value"]) for h in c.hits("mail test.person@EXAMPLE.com, 132 001, at testville care centre")}
    assert got == {("Email", "test.person@EXAMPLE.com"), ("Pincode", "132 001"), ("ORGANIZATION", "testville care centre")}


def test_empty_and_unrelated_bundles_have_no_needles():
    assert len(collect({"resourceType": "Observation", "status": "final"})) == 0
    assert len(collect("not a bundle")) == 0
    assert mask(["Ramesh"], collect({})) == ["Ramesh"]


def test_describe_counts_never_values(context):
    counts = bundlecontext.describe(context)
    assert counts["PERSON"] > 0 and all(isinstance(v, int) for v in counts.values())


# ── mask(): the Ray step after NER ─────────────────────────────────────────────────────────────────
def pooja_bundle():
    return {"resourceType": "Bundle", "entry": [{"resource": {
        "resourceType": "Patient", "name": [{"text": "Pooja Verma"}],
        "telecom": [{"system": "phone", "value": "9000037081"}],
        "identifier": [{"system": "https://uidai.gov.in/aadhaar", "value": "2345 6789 0124"}]}}]}


def test_pooja_verma_case_is_masked_after_ner_missed_it():
    # what NER returned: it caught the doctor and the phone but not the patient's own name
    cleaned = "Pooja Verma: haemoglobin low, follow up with Dr [PERSON] on [ID_Number]."
    assert mask([cleaned], collect(pooja_bundle())) == ["*: haemoglobin low, follow up with Dr [PERSON] on [ID_Number]."]
    # the raw line: name and phone both come from the bundle (live policy: names and phones suppressed to *)
    raw = "Pooja Verma: haemoglobin low, follow up with Dr Menon on 9000037081."
    assert mask([raw], collect(pooja_bundle())) == ["*: haemoglobin low, follow up with Dr Menon on *."]


def test_mask_uses_the_label_policy_and_keeps_order_and_count():
    texts = ["Aadhaar 2345 6789 0124 of pooja", "", "nothing here", "VERMA, Pooja"]
    out = mask(texts, collect(pooja_bundle()))
    assert out == ["Aadhaar XXXX XXXX 0124 of *", "", "nothing here", "*, *"]


def test_mask_does_not_touch_other_bundles_names():
    assert mask(["Meera Rao called"], collect(pooja_bundle())) == ["Meera Rao called"]


def test_mask_is_idempotent_on_its_own_output():
    c = collect(pooja_bundle())
    once = mask(["Pooja Verma 9000037081"], c)
    assert mask(once, c) == once


def test_bundle_identifier_is_suppressed_without_a_salt_and_hashed_with_one():
    b = {"resourceType": "Patient", "identifier": [{"system": "https://hospital.example/mrn", "value": "MRN-77812"}]}
    assert mask(["see MRN 77812"], collect(b)) == ["see *"]
    hashed = mask(["see MRN 77812"], collect(b), salt=bytes(range(32)))[0]
    assert hashed.startswith("see ") and len(hashed) == 4 + 64


def test_head_import_needs_no_torch():
    import subprocess

    code = ("import sys\n"
            "class B:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in ('torch', 'transformers'): raise ImportError('blocked ' + name)\n"
            "sys.meta_path.insert(0, B())\n"
            "from anamika_ner.bundlecontext import collect, mask\n"
            "assert mask(['Ram Lal'], collect({'resourceType': 'Patient', 'name': [{'text': 'Ram Lal'}]})) == ['*']\n"
            "assert 'torch' not in sys.modules\n")
    subprocess.run([sys.executable, "-c", code], check=True)


def _skald_context():
    if not (SKALD_APP / "anonymizer" / "fhir" / "context.py").exists():
        pytest.skip("skald-fta checkout not present")
    pkg_dir = SKALD_APP / "anonymizer"
    try:
        spec = importlib.util.spec_from_file_location(
            "skald_fta_anonymizer", pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["skald_fta_anonymizer"] = pkg
        spec.loader.exec_module(pkg)
        return importlib.import_module("skald_fta_anonymizer.fhir.context")
    except Exception as exc:  # optional deps missing in this interpreter
        pytest.skip(f"skald-fta context not importable: {exc.__class__.__name__}")


def test_parity_with_skald_fta_context(context):
    theirs = _skald_context().collect(synthetic_bundle())
    texts = ["ramesh  KUMAR yadav came", "Dr. Mehra at Shanti Seva Hospital", "Rameshwar Yadavendra",
             "ids 234567890124, 2345-6789-0124, 2345   6789  0124, mrn77812, MRN 77812",
             "call 098123 45678, +91 9876543210, 9876-543-210, serial 198765432101",
             "H.No. 12, Gali Number 4, Shanti Vihar, PIN 124 001", "Savitri, Devi Savitri", "रमेश यादव"]
    assert len(context) == len(theirs)
    for t in texts:
        assert context.hits(t) == theirs.hits(t), t
