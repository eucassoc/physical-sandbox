"""The shared cases of the task rules (tests/conformance/task-rules.json): what every implementation must answer."""
import json
import re
from pathlib import Path

import pytest

from physical_sandbox.task import TaskError, check, load_task

ROOT = Path(__file__).parent.parent
BUNDLE = json.loads((Path(__file__).parent / "conformance" / "task-rules.json").read_text())
CASES = BUNDLE["cases"]
DOC = (ROOT / "docs" / "task-rules.md").read_text()


def test_every_conformance_case_has_a_unique_name_and_either_a_result_or_a_refusal():
    assert BUNDLE["format"] == "physical-sandbox.task-conformance/1"
    names = [c["name"] for c in CASES]
    assert len(names) == len(set(names))
    for c in CASES:
        assert ("result" in c) != ("refused" in c), c["name"]
        assert "task" in c and ("record" in c or "refused" in c), c["name"]


def test_every_case_record_is_a_version_3_record_with_traces():
    for c in CASES:
        if "record" in c:
            assert c["record"]["schemaVersion"] == 3 and c["record"]["traces"], c["name"]


def test_every_reason_key_in_the_cases_is_listed_in_the_format_document():
    keys = {r["reason"] for c in CASES for r in c.get("result", {}).get("rules", []) if "reason" in r}
    keys |= {c["refused"]["reason"] for c in CASES if "refused" in c}
    keys |= {n for c in CASES for n in c.get("result", {}).get("notes", [])}
    listed = set(re.findall(r"`([a-zA-Z]+)`", DOC))
    assert keys <= listed, sorted(keys - listed)


@pytest.mark.parametrize("case", [c for c in CASES if "result" in c], ids=lambda c: c["name"])
def test_the_conformance_cases_all_give_their_result_exactly(case):
    assert check(case["task"], case["record"], sizes=case.get("sizes"), events=case.get("events")) == case["result"]


@pytest.mark.parametrize("case", [c for c in CASES if "refused" in c], ids=lambda c: c["name"])
def test_the_conformance_refusals_name_the_json_pointer_and_the_reason(case):
    with pytest.raises(TaskError) as e:
        task = load_task(case["task"])
        check(task, case["record"])  # only the cases refused against a record get here
    assert {"pointer": e.value.pointer, "reason": e.value.reason} == case["refused"]
