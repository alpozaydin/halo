"""push_folder: a rows folder goes to the Hub as it is, and what it refuses. The Hub client is a stand-in."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from inek3.ecg import push_folder


class FakeApi:
    def __init__(self, held=None):
        self.held, self.created, self.uploaded, self.files = held or {}, None, None, []

    def create_repo(self, repo, repo_type, private, exist_ok):
        self.created = {"repo": repo, "repo_type": repo_type, "private": private, "exist_ok": exist_ok}

    def list_repo_tree(self, repo, repo_type):
        return [SimpleNamespace(path=path, size=size, lfs=None) for path, size in self.held.items()]

    def upload_folder(self, **kwargs):
        self.uploaded = kwargs
        return SimpleNamespace(oid="c0ffee")

    def upload_file(self, **kwargs):
        self.files.append(kwargs)
        return SimpleNamespace(oid="beef")


@pytest.fixture
def rows_folder(tmp_path):
    folder = tmp_path / "final"
    (folder / "images" / "test" / "full" / "clean").mkdir(parents=True)
    (folder / ".cache").mkdir()
    (folder / ".cache" / "state").write_text("left by another tool")
    for i in range(3):
        (folder / "images" / "test" / "full" / "clean" / f"{i}.jpg").write_bytes(b"jpeg" * (i + 1))
    (folder / "test.jsonl").write_text("".join(json.dumps({"ecg_id": i}) + "\n" for i in range(3)) + "\n")
    (folder / "test-controls.jsonl").write_text(json.dumps({"ecg_id": -1}) + "\n")
    return folder


def test_survey_counts_rows_and_leaves_hidden_files_out(rows_folder):
    found = push_folder.survey(rows_folder)
    assert {name: info["rows"] for name, info in found["rows_files"].items()} == {"test-controls.jsonl": 1, "test.jsonl": 3}
    assert found["files"] == 5  # three images and two rows files; .cache/state is not counted
    assert found["rows_files"]["test.jsonl"]["sha256"] == push_folder.sha256_file(rows_folder / "test.jsonl")
    assert set(found["root_sizes"]) == {"test.jsonl", "test-controls.jsonl"}


def test_uploads_private_in_place_and_adds_a_readme(rows_folder):
    api = FakeApi()
    result = push_folder.push(rows_folder, "me/eval", api=api)
    assert api.created == {"repo": "me/eval", "repo_type": "dataset", "private": True, "exist_ok": True}
    assert api.uploaded["folder_path"] == str(rows_folder) and api.uploaded["repo_type"] == "dataset"
    assert ".*" in api.uploaded["ignore_patterns"]
    assert [f["path_in_repo"] for f in api.files] == ["README.md"]
    text = api.files[0]["path_or_fileobj"].decode()
    assert text.startswith("---\nviewer: false\n---") and "`test.jsonl`: 3 rows" in text
    assert result["commit"] == "beef" and result["files"] == 5 and result["private"] is True


def test_same_sizes_may_be_sent_again_other_sizes_are_refused(rows_folder):
    size = (rows_folder / "test.jsonl").stat().st_size
    api = FakeApi({"test.jsonl": size, "README.md": 10})
    assert push_folder.push(rows_folder, "me/eval", api=api)["commit"] == "c0ffee"
    assert api.files == []  # the repo's README is kept
    with pytest.raises(RuntimeError, match="refusing to replace"):
        push_folder.push(rows_folder, "me/eval", api=FakeApi({"test.jsonl": size + 1}))


def test_refuses_what_is_not_a_rows_folder_and_a_missing_token(rows_folder, tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="not a folder"):
        push_folder.survey(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="no .jsonl file"):
        push_folder.survey(tmp_path / "empty")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        push_folder.push(rows_folder, "me/eval")
