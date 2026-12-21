"""Live-policy replacement: parity with skald-fta 1.5.0 and the Ray-facing wiring. Fake values only."""

import hashlib
import hmac
import sys
from pathlib import Path

import pytest

import anamika_ner
from anamika_ner import LIVE, Policy, Span, apply_policy, livepolicy
from anamika_ner.actor import NerActor

SKALD_APP = Path.home() / "Downloads/anamika-compute/skald-fta-release/app"

SAMPLES = {
    "Age": ["45", "45 years"],
    "Aadhaar": ["1234 5678 9012", "123456789012", "1234 5678"],
    "PAN": ["ABCDE1234F", "ABCDE 1234 F", "ABCDE12"],
    "Phone_Number": ["9000012345", "+91 90000 12345"],
    "Police_Number": ["PC 1234"],
    "Email": ["test.person@example.com", "ab@example.com", "a@example.com", "noatsign"],
    "Bank_Account": ["000011112222", "123", "00001234"],
    "Credit_Card": ["4111 1111 1111 1111", "4111 1111"],
    "Date": ["25.03.2025", "7-5-16", "1 Jan 1999"],
    "Pincode": ["132001", "13200"],
    "PERSON": ["Test Person"],
    "LOCATION": ["Testville"],
    "ORGANIZATION": ["Test Org Ltd"],
}


def _skald():
    if not (SKALD_APP / "anonymizer" / "redaction.py").exists():
        pytest.skip("skald-fta checkout not present")
    # Load under a private package name: this repo has its own `anonymizer` package.
    import importlib.util

    pkg_dir = SKALD_APP / "anonymizer"
    try:
        spec = importlib.util.spec_from_file_location(
            "skald_fta_anonymizer", pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["skald_fta_anonymizer"] = pkg
        spec.loader.exec_module(pkg)
        import importlib

        redaction = importlib.import_module("skald_fta_anonymizer.redaction")
    except Exception as exc:  # missing optional deps in this interpreter
        pytest.skip(f"skald-fta redaction not importable: {exc.__class__.__name__}")
    return redaction


def test_parity_with_skald_fta_for_every_non_hash_label():
    redaction = _skald()
    assert set(livepolicy.POLICY_BY_LABEL) == set(redaction.POLICY_BY_LABEL)
    assert set(SAMPLES) == set(redaction.POLICY_BY_LABEL)
    for label, values in SAMPLES.items():
        for v in values:
            assert livepolicy.replacement_for(label, v) == redaction.replacement_for(label, v, "col", {})[0], (label, v)


def test_parity_for_hash_labels_with_a_salt():
    redaction = _skald()
    salt = bytes(range(32))
    for label, v in [("Complaint_ID", "CMOFF/J/2025 /000111"), ("Voter_ID", " ABC1234567 "), ("IFSC", "TEST0000001")]:
        # skald-fta takes its salt from ANON_HASH_SALT
        import os
        os.environ["ANON_HASH_SALT"] = salt.hex()
        try:
            expect = redaction.replacement_for(label, v, "col", {})[0]
        finally:
            del os.environ["ANON_HASH_SALT"]
        assert livepolicy.replacement_for(label, v, salt) == expect


def test_hash_labels_suppressed_without_salt_and_stable_with_one():
    assert livepolicy.replacement_for("Voter_ID", "ABC1234567") == "*"
    salt = b"\x01" * 32
    a = livepolicy.replacement_for("Voter_ID", "ABC1234567", salt)
    assert len(a) == 64 and int(a, 16) >= 0
    assert a == livepolicy.replacement_for("Voter_ID", " ABC1234567 ", salt)
    assert a == hmac.new(salt, b"ABC1234567", hashlib.sha256).hexdigest()
    c1 = livepolicy.replacement_for("Complaint_ID", "cmoff/j/2025 /000111", salt)
    assert c1 == livepolicy.replacement_for("Complaint_ID", "CMOFF/J/2025/000111", salt)


def test_apply_policy_live_overlaps_and_default_unchanged():
    text = "Call 9000012345 now, Test Person"
    live = Policy(replacement=LIVE)
    s = [Span(5, 15, "Phone_Number"), Span(5, 9, "PERSON"), Span(21, 32, "PERSON")]
    assert apply_policy(text, s, live) == "Call * now, *"
    # partial overlap: no span covers the union -> suppressed
    assert apply_policy("ABCDE1234F x", [Span(0, 7, "PAN"), Span(5, 10, "PERSON")], live) == "* x"
    # own label and original text per span
    t = "id ABCDE1234F, 1234 5678 9012"
    assert apply_policy(t, [Span(3, 13, "PAN"), Span(15, 29, "Aadhaar")], live) == "id ABCDE****F, XXXX XXXX 9012"
    # Age never lends its policy to a mixed span
    assert apply_policy("45 9000012345", [Span(0, 13, "Age"), Span(3, 13, "Phone_Number")], live) == "*"
    # default mode unchanged
    assert apply_policy(text, [Span(5, 15, "Phone_Number")], Policy()) == "Call [Phone_Number] now, Test Person"


def test_actor_redact_live():
    class Eng:
        def detect(self, texts, min_confidence):
            return [[Span(0, 11, "PERSON", "f", 0.9)] for _ in texts]

    class NoFiles(NerActor):
        def __init__(self):
            self._engine = Eng()

    assert NoFiles().redact(["Test Person x"], None, 0.0, "live") == ["* x"]
    assert NoFiles().redact(["Test Person x"]) == ["[PERSON] x"]
