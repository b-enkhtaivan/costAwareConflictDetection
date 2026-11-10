"""Only fabricated records; no benchmark data, credentials, or network access."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from bigdata2026.scripts import download_sources as download
from bigdata2026.scripts import fetch_datasets as prepare


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_wiki_conversion(tmp_path):
    src, out = tmp_path / "raw.json", tmp_path / "out.jsonl"
    src.write_text(json.dumps([{"title": "Fabricated example", "annotationResult": {
        "paragraphA_information_standalone": "The fictional box is blue.",
        "paragraphB_information_standalone": "The fictional box is not blue."}}]))
    prepare.convert_wiki(src, out)
    rows = list(prepare.read_jsonl(out))
    assert len(rows) == 2
    assert rows[0]["contradicts"] == [rows[1]["id"]]
    assert rows[1]["contradicts"] == [rows[0]["id"]]


def test_contradoc_conversion(tmp_path):
    src, out = tmp_path / "raw.json", tmp_path / "out.jsonl"
    src.write_text(json.dumps({"pos": {"fake1": {"text": "Imaginary document.",
                                                "evidence": "Imaginary conflicting statement."}},
                               "neg": {"fake2": {"text": "Another imaginary document."}}}))
    prepare.convert_contradoc(src, out)
    rows = list(prepare.read_jsonl(out))
    assert len(rows) == 3
    assert rows[0]["contradicts"] == ["cd:pos:fake1:ev"]
    assert rows[2]["contradicts"] == []


def test_vitaminc_preserves_ids_and_labels(tmp_path):
    src = write_rows(tmp_path / "raw.jsonl", [
        {"unique_id": "fabricated-id", "claim": "The toy is red.", "evidence": "The toy is blue.",
         "label": "REFUTES", "page": "Fabricated page"},
        {"claim": "Another toy.", "label": "NOT ENOUGH INFO"}])
    out = tmp_path / "out.jsonl"
    prepare.convert_vitaminc(src, out)
    rows = list(prepare.read_jsonl(out))
    assert rows[0]["id"] == "fabricated-id"
    assert rows[0]["label"] == "REFUTES"
    assert rows[1]["id"] == "v:1" and rows[1]["evidence"] == ""


def test_conflicts_weak_pair_conversion(tmp_path):
    src = write_rows(tmp_path / "raw.jsonl", [{
        "question": "A fabricated question?", "conflict_type": "Conflict due to misinformation",
        "search_results": [{"short_text": "The toy is red."}, {"short_text": "The toy is blue."}]}])
    out = tmp_path / "out.jsonl"
    prepare.convert(src, out)
    rows = list(prepare.read_jsonl(out))
    assert len(rows) == 3 and len(rows[0]["_gold"]) == 1


def test_jqara_links_only_supplied_variants(tmp_path):
    src = write_rows(tmp_path / "raw.jsonl", [
        {"passage_row_id": "fake1", "text": "An invented passage."},
        {"passage_row_id": "fake1", "text": "Duplicate ignored."},
        {"passage_row_id": "fake2", "text": "Another invented passage."}])
    variants = write_rows(tmp_path / "variants.jsonl", [
        {"passage_row_id": "fake1", "text": "An invented alteration."}])
    out = tmp_path / "out.jsonl"
    prepare.prepare_jqara(src, out, n_orig=2, perturbations=variants)
    rows = list(prepare.read_jsonl(out))
    assert len(rows) == 3
    assert rows[-1]["orig_id"] == "o:fake1"
    assert len(prepare.sample_jqara(src, 2, 0)) == 2


def test_jqara_rejects_unknown_variant(tmp_path):
    src = write_rows(tmp_path / "raw.jsonl", [{"passage_row_id": "fake1", "text": "Invented."}])
    variants = write_rows(tmp_path / "variants.jsonl", [{"passage_row_id": "other", "text": "Altered."}])
    with pytest.raises(ValueError, match="must belong"):
        prepare.prepare_jqara(src, tmp_path / "out.jsonl", perturbations=variants)


def test_preparation_refuses_overwrite(tmp_path, monkeypatch):
    src = write_rows(tmp_path / "source.jsonl", [{"claim": "Invented."}])
    out = tmp_path / "existing.jsonl"
    out.write_text("retain this local file")
    monkeypatch.setattr(sys, "argv", ["prepare", "--dataset", "vitaminc", "--source", str(src), "--output", str(out)])
    with pytest.raises(SystemExit):
        prepare.main()
    assert out.read_text() == "retain this local file"


def test_reference_mismatch_does_not_install_output(tmp_path, monkeypatch):
    src = write_rows(tmp_path / "source.jsonl", [{"claim": "Invented."}])
    out, manifest = tmp_path / "out.jsonl", tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"vitaminc": {"sha256": "deliberately-mismatched"}}))
    monkeypatch.setattr(sys, "argv", ["prepare", "--dataset", "vitaminc", "--source", str(src),
                                     "--output", str(out), "--check-reference", "--manifest", str(manifest)])
    with pytest.raises(SystemExit, match="differs"):
        prepare.main()
    assert not out.exists()


def test_zip_member_cannot_escape_destination(tmp_path):
    archive = tmp_path / "input.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("../../outside/ContraDoc.json", '{"pos": {}, "neg": {}}')
    out = tmp_path / "out.json"
    download.copy_payload(archive, out, "ContraDoc.json")
    assert json.loads(out.read_text()) == {"pos": {}, "neg": {}}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["input.zip", "out.json"]


def test_ambiguous_zip_member_rejected(tmp_path):
    archive = tmp_path / "input.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("a/ContraDoc.json", "{}")
        z.writestr("b/ContraDoc.json", "{}")
    with pytest.raises(ValueError, match="exactly one"):
        download.copy_payload(archive, tmp_path / "out.json", "ContraDoc.json")


def test_acquisition_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["download", "--dataset", "contradoc"])
    monkeypatch.setattr(download, "urlopen", lambda *a, **kw: pytest.fail("Network must not be called"))
    with pytest.raises(SystemExit):
        download.main()


def test_hub_export_without_network(tmp_path, monkeypatch):
    received = {}
    def load_dataset(name, **kwargs):
        received.update(name=name, **kwargs)
        return [{"unique_id": "fabricated", "claim": "An invented claim."}]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    out = tmp_path / "export.jsonl"
    monkeypatch.setattr(sys, "argv", ["download", "--dataset", "vitaminc", "--accept-upstream-terms",
                                     "--revision", "test-revision", "--output", str(out)])
    download.main()
    assert received == {"name": "tals/vitaminc", "split": "test", "revision": "test-revision"}
    assert list(prepare.read_jsonl(out))[0]["unique_id"] == "fabricated"


@pytest.mark.parametrize("relative", ["data/private.jsonl", "runs/summary.json", "models/lgbm.txt",
                                     "accidental.csv", "paper_figures/plot.pdf", ".env", "private_notes.md"])
def test_publication_policy_rejects_data_and_artifacts(tmp_path, relative):
    path = Path(__file__).resolve().parents[1] / "scripts/publication_policy.py"
    spec = importlib.util.spec_from_file_location("test_publication_policy", path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    forbidden = tmp_path / relative
    forbidden.parent.mkdir(parents=True, exist_ok=True)
    forbidden.write_text("fabricated test content")
    with pytest.raises(ValueError, match="code-only"):
        policy.publication_files(tmp_path)


def test_publication_policy_excludes_local_checklist(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts/publication_policy.py"
    spec = importlib.util.spec_from_file_location("test_publication_policy", path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    (tmp_path / "RELEASE_CHECKLIST.ja.md").write_text("local-only test note")
    (tmp_path / "README.md").write_text("Public documentation")
    assert [p.name for p in policy.publication_files(tmp_path)] == ["README.md"]
