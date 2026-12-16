import json

from agent_harness.methods import MethodLibrary


def test_methods_are_saved_as_separate_versions(tmp_path):
    library = MethodLibrary(tmp_path / "methods")

    first = library.save("Input validation", "Check required fields.")
    second = library.save("Input validation", "Also normalize whitespace.")

    assert first.name == "input-validation.v1.json"
    assert second.name == "input-validation.v2.json"

    latest = library.list_methods()
    assert len(latest) == 1
    assert latest[0]["version"] == 2
    assert "normalize whitespace" in latest[0]["content"]


def test_method_names_must_be_valid(tmp_path):
    library = MethodLibrary(tmp_path / "methods")

    try:
        library.save("!!!", "No usable name")
    except ValueError as exc:
        assert "Method name" in str(exc)
    else:
        raise AssertionError("Expected invalid method name to fail.")


def test_version_number_uses_highest_existing_version(tmp_path):
    library = MethodLibrary(tmp_path / "methods")
    first = library.save("Reliable process", "Version one.")
    second = library.save("Reliable process", "Version two.")
    first.unlink()

    next_version = library.save("Reliable process", "Next saved version.")
    payload = json.loads(next_version.read_text(encoding="utf-8"))

    assert second.exists()
    assert payload["version"] == 3
