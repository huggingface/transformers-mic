"""A known_failures value listing one entry per bug of a target (gemma-3n in the vLLM fleet: three bugs)."""

import json
import sys
from pathlib import Path

import pytest

from transformers_mic import fleet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "example"))

import run  # noqa: E402

CATALOG = ROOT / "example/transformers/tests/contracts/fleet.lock"

# Three unrelated bugs of one target, each in its own runs: one merged entry could not say which run has which bug,
# nor match B's error, and fixing one bug would turn all the entry's runs into "remove it".
A = {"issue": "(A) image prompts differ", "integrations": ["vllm/transformers"], "cases": ["image", "text_image"]}
B = {
    "issue": "(B) stride error",
    "integrations": ["vllm/transformers"],
    "cases": ["audio", "text_audio"],
    "match": "stride",
}
C = {
    "issue": "(C) beyond top-5",
    "integrations": ["vllm/vllm"],
    "cases": ["image", "text_image", "audio", "text_audio"],
}
GEMMA = {"gemma-3n/gemma-3n-mic": [A, B, C]}


def issue(integration, case, known=GEMMA, contract="gemma-3n"):
    target = f"{contract}-mic"
    entry = run.known_entry(known, contract, target, "default", "cpu-x86_64", case, integration=integration)
    return entry and entry["issue"]


def test_each_run_gets_the_entry_of_its_own_bug():
    assert issue("vllm/transformers", "image") == A["issue"]
    assert issue("vllm/transformers", "text_audio") == B["issue"]
    assert issue("vllm/vllm", "image") == C["issue"]
    assert issue("vllm/vllm", "audio") == C["issue"]
    # runs no entry covers are ordinary runs
    assert issue("vllm/transformers", "text") is None
    assert issue("vllm/vllm", "text") is None
    assert issue(None, "image") is None


def test_one_entry_per_bug_publishes_a_target_no_single_entry_can_cover():
    # granite-vision: vllm/transformers fails on text, image, text_image; vllm/vllm only on image, text_image.
    known = {
        "granite/granite-mic": [
            {"issue": "T", "integrations": ["vllm/transformers"], "cases": ["text", "image", "text_image"]},
            {"issue": "V", "integrations": ["vllm/vllm"], "cases": ["image", "text_image"]},
        ]
    }
    assert issue("vllm/transformers", "text", known, "granite") == "T"
    assert issue("vllm/vllm", "image", known, "granite") == "V"
    assert issue("vllm/vllm", "text", known, "granite") is None


@pytest.mark.parametrize(
    "first, second, overlap",
    [
        (A, B, False),  # same integration, disjoint cases
        (A, C, False),  # same cases, disjoint integrations
        (A, {**C, "integrations": ["vllm/transformers"]}, True),  # both cover vllm/transformers x image
        ({"issue": "x", "variants": ["eager"]}, A, True),  # a scope only one declares does not separate them
        ({"issue": "x", "platforms": ["cuda"]}, {"issue": "y", "platforms": ["cpu-x86_64"]}, False),
        ({"issue": "x", "match": "stride"}, {"issue": "y", "match": "top-5"}, True),  # match does not separate runs
    ],
)
def test_entries_of_one_target_must_not_cover_the_same_run(first, second, overlap):
    known = {"gemma-3n/gemma-3n-mic": [first, second]}
    assert bool(run.overlapping_known_failures(known)) == overlap
    assert run.overlapping_known_failures({"gemma-3n/gemma-3n-mic": [first]}) is None


def test_the_lock_validates_a_list_and_refuses_overlaps():
    pytest.importorskip("jsonschema")
    lock = run.load(CATALOG, "fleet-lock")
    lock["known_failures"] = dict(GEMMA)
    run.validate(lock, "fleet-lock", "catalog")
    lock["known_failures"]["gemma-3n/gemma-3n-mic"] = [A, {**C, "integrations": ["vllm/transformers"]}]
    with pytest.raises(SystemExit, match=r"known_failures\[gemma-3n/gemma-3n-mic\] lists two entries"):
        run.validate(lock, "fleet-lock", "catalog")


@pytest.mark.parametrize("value", [[], ["a plain string covers every run"], [{"issue": "x", "cases": []}]])
def test_the_schema_refuses_a_list_without_proper_entries(value):
    pytest.importorskip("jsonschema")
    lock = run.load(CATALOG, "fleet-lock")
    lock["known_failures"] = {"gemma-3n/gemma-3n-mic": value}
    with pytest.raises(SystemExit, match="known_failures"):
        run.validate(lock, "fleet-lock", "catalog")


def test_the_fleet_tables_refuse_a_list():
    lock = {"contracts": {}, "environment": {}, "known_failures": dict(GEMMA)}
    with pytest.raises(ValueError, match="cannot be stored in the fleet tables"):
        fleet.to_tables(lock)


@pytest.mark.requires_runtime
def test_fixing_one_bug_asks_to_remove_only_its_entry(tmp_path, monkeypatch, capsys):
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    root = tmp_path / "contract"
    integration = {
        "format": "runnable-markdown",
        "targets": ["fixtures"],
        "variants": {"default": {}},
        "training": False,
    }
    names = ("vllm/transformers", "vllm/vllm")
    write(
        root / "integration.json",
        {
            "mic": "0.3",
            "name": "Two vLLM integrations",
            "usage": "test",
            "checkpoints": {"org/model": {"fixture": "org/model-mic"}},
            "fixtures": {},
            "integrations": {n: {**integration, "entry_point": f"integrations/{n}/usage.md"} for n in names},
            "outputs": {"runtime": {"compare": "exact"}},
        },
    )
    for name in names:
        write(root / f"integrations/{name}/usage.md", "usage")
    lock = tmp_path / "fleet.lock"
    entries = [
        {"issue": "(A) backend bug", "integrations": ["vllm/transformers"], "match": "stride"},
        {"issue": "(C) vLLM's own model bug, fixed since", "integrations": ["vllm/vllm"]},
    ]
    contracts = {
        "Two": {
            "integration": {"repo": "org/model-mic", "revision": "unpublished", "path": str(root)},
            "fixtures": {},
            "checkpoints": {"org/model": "a" * 40},
        }
    }
    write(
        lock,
        {
            "framework": "transformers",
            "environment": {},
            "contracts": contracts,
            "known_failures": {"Two/model-mic": entries},
        },
    )
    monkeypatch.setattr(run, "contract_folder", lambda *a: (root, "local"))
    monkeypatch.setattr(run, "targets", lambda *a: iter([("model-mic", "fixture", "/fixture", "a" * 40, None)]))
    monkeypatch.setattr(__import__("template_date"), "freeze", lambda *a: None)
    passes = {"vllm/transformers": False, "vllm/vllm": True}
    framework = []

    class Executor:
        def __init__(self, *a):
            pass

        def environment(self):
            return {"python": "3.11"}

        def run(self, *a, **kw):
            if passes[framework[0]]:
                return True, json.dumps({"runtime": {"device": "cpu", "dtype": "float32"}}), ""
            return False, "", "RuntimeError: Expected a.stride(-1) == 1"

    monkeypatch.setattr(run, "Executor", Executor)

    def check(name):
        framework[:] = [name]
        monkeypatch.setattr(sys, "argv", ["run", "--framework", name, "--lock", str(lock), "--no-baseline"])
        code = run.main()
        (record,) = [
            json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{"contract"')
        ]
        return code, record["status"], record.get("known_failure"), record.get("failures")

    assert check("vllm/transformers") == (0, "xfail", "(A) backend bug", ["RuntimeError: Expected a.stride(-1) == 1"])
    code, status, _, failures = check("vllm/vllm")
    assert (code, status) == (1, "fail")
    assert failures == ["listed in known_failures but passes; remove it: (C) vLLM's own model bug, fixed since"]
