import pytest

from sitecam.label_store import check
from tools.draft_labels import to_label


def test_parts_are_linked_to_their_person_and_nothing_is_marked_done():
    draft = {"people": [{"box": [10, 10, 110, 310], "head": "helmet", "head_box": [30, 10, 80, 50], "body": None},
                        {"box": [300, 0, 1990, 400], "head": None, "body": "no_vest", "body_box": [310, 90, 390, 200]}],
             "ignore": [[500, 500, 600, 600]]}
    label = check(to_label(draft))
    assert [(b["id"], b["cls"], b["person"]) for b in label["boxes"]] == [
        (1, "person", None), (2, "helmet", 1), (3, "person", None), (4, "no_vest", 3), (5, "ignore", None)]
    assert label["boxes"][2]["box"][2] == 1920          # cut at the edge of the picture
    assert label["done"] is False                       # only the author can finish a frame


def test_a_judgement_without_its_box_is_refused():
    with pytest.raises(SystemExit):
        to_label({"people": [{"box": [0, 0, 100, 300], "head": "no_helmet"}]})
