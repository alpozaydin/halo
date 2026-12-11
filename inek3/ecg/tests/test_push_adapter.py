"""push_adapter: which files of a checkpoint go to the Hub, and what it refuses. The Hub client is a stand-in."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from inek3.ecg import push_adapter


class FakeApi:
    def __init__(self, held=None):
        self.held, self.created, self.uploaded = held or {}, None, None

    def create_repo(self, repo, repo_type, private, exist_ok):
        self.created = {"repo": repo, "repo_type": repo_type, "private": private, "exist_ok": exist_ok}

    def list_repo_tree(self, repo, repo_type):
        return [SimpleNamespace(path=path, lfs=SimpleNamespace(sha256=sha) if sha else None)
                for path, sha in self.held.items()]

    def upload_folder(self, **kwargs):
        self.uploaded = kwargs
        return SimpleNamespace(oid="c0ffee")


@pytest.fixture
def checkpoint(tmp_path):
    folder = tmp_path / "checkpoint-1640"
    folder.mkdir()
    (folder / "adapter_model.safetensors").write_bytes(b"weights")
    (folder / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/base", "r": 64}))
    for name in ("README.md", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
                 "processor_config.json", "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (folder / name).write_text("x")
    return folder


def test_uploads_the_adapter_files_and_leaves_the_resume_state(checkpoint):
    api = FakeApi()
    result = push_adapter.push(checkpoint, "me/adapter", api=api)
    assert api.created == {"repo": "me/adapter", "repo_type": "model", "private": True, "exist_ok": True}
    sent = api.uploaded["allow_patterns"]
    assert "adapter_model.safetensors" in sent and "adapter_config.json" in sent and "trainer_state.json" in sent
    assert not {"optimizer.pt", "scheduler.pt", "rng_state.pth"} & set(sent)
    assert "special_tokens_map.json" not in sent  # not in this checkpoint, so not named
    assert result["weights_sha256"] == push_adapter.sha256_file(checkpoint / "adapter_model.safetensors")
    assert result["commit"] == "c0ffee" and result["private"] is True


def test_same_weights_may_be_sent_again_other_weights_are_refused(checkpoint):
    sha = push_adapter.sha256_file(checkpoint / "adapter_model.safetensors")
    push_adapter.push(checkpoint, "me/adapter", api=FakeApi({"adapter_model.safetensors": sha}))
    with pytest.raises(RuntimeError, match="other adapter weights"):
        push_adapter.push(checkpoint, "me/adapter", api=FakeApi({"adapter_model.safetensors": "0" * 64}))


def test_refuses_a_folder_that_is_not_a_checkpoint_or_names_a_local_base(checkpoint, tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="not an adapter checkpoint"):
        push_adapter.files_to_upload(tmp_path)
    (checkpoint / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "/mnt/halo/merged/base"}))
    with pytest.raises(ValueError, match="not a Hub id"):
        push_adapter.files_to_upload(checkpoint)
    (checkpoint / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/base"}))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        push_adapter.push(checkpoint, "me/adapter")
