"""CPU test for mask-turn-start-route.patch (NOT run: needs torch + the Halo env). Copy to tests/cpu/data/ on a branch
with the patch applied. Token ids are Glimmer's (rev 1297fd7), measured in inek3/ege/research/round3/forgetting/render_out.txt."""
import torch

from halo.data.completion_spans import LABEL_IGNORE_INDEX, mask_turn_start_route

EOT, START, ASSISTANT, TO, USER, SELF, EQ, MSG, EOM, PATCH = 200008, 200022, 140680, 328, 76976, 19669, 41, 200023, 200007, 200092
ANSWER = [19663, 38, 19690]  # "SR: yes"


def _row(*ids):
    t = torch.tensor([list(ids)])
    return t, t.clone()


def test_image_row_drops_only_the_turn_start_user_route(monkeypatch):
    monkeypatch.setenv("HALO_MASK_TURN_START_ROUTE", str(USER))
    ids, labels = _row(START, 1556, MSG, PATCH, 3668, EOT, START, ASSISTANT, TO, USER, MSG, *ANSWER, EOT)
    mask_turn_start_route(ids, labels)
    masked = (labels[0] == LABEL_IGNORE_INDEX).nonzero().flatten().tolist()
    assert masked == [9]  # the =user after <|eot|><|start|>assistant " to", nothing else


def test_user_route_after_reasoning_and_text_rows_still_train(monkeypatch):
    monkeypatch.setenv("HALO_MASK_TURN_START_ROUTE", str(USER))
    reasoning = (PATCH, EOT, START, ASSISTANT, TO, SELF, MSG, 30, EOM, START, ASSISTANT, TO, USER, MSG, *ANSWER, EOT)
    ids, labels = _row(*reasoning)
    mask_turn_start_route(ids, labels)
    assert torch.equal(ids, labels)  # =self at turn start and =user after <|eom|> both keep their labels
    text = (3668, EOT, START, ASSISTANT, TO, USER, MSG, *ANSWER, EOT)  # no image token: a replay row
    ids, labels = _row(*text)
    mask_turn_start_route(ids, labels)
    assert torch.equal(ids, labels)


def test_unset_is_a_no_op(monkeypatch):
    monkeypatch.delenv("HALO_MASK_TURN_START_ROUTE", raising=False)
    ids, labels = _row(PATCH, EOT, START, ASSISTANT, TO, USER, MSG, *ANSWER, EOT)
    mask_turn_start_route(ids, labels)
    assert torch.equal(ids, labels)


def test_packed_sequence_raises(monkeypatch):
    """Review 14 S2: an ECG row packed with a text row would mask the text row's =user too; refuse instead."""
    import pytest

    monkeypatch.setenv("HALO_MASK_TURN_START_ROUTE", str(USER))
    BOS = 200000
    ecg = (BOS, PATCH, EOT, START, ASSISTANT, TO, USER, MSG, *ANSWER, EOT)
    text = (BOS, 3668, EOT, START, ASSISTANT, TO, USER, MSG, *ANSWER, EOT)
    ids, labels = _row(*ecg, *text)
    with pytest.raises(ValueError, match="one conversation per sequence"):
        mask_turn_start_route(ids, labels)
    ids, labels = _row(BOS, *ecg)  # a doubled BOS at the start is one row, not two
    mask_turn_start_route(ids, labels)
    assert (labels[0] == LABEL_IGNORE_INDEX).sum().item() == 1
