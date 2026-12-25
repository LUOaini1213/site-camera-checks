from tools.site_windows import SIDE, lines, windows


def test_every_person_is_whole_in_some_window_and_windows_stay_in_the_picture():
    people = [[10, 300, 90, 600], [100, 320, 180, 640], [1800, 700, 1910, 1070], [900, 0, 980, 200]]
    w = windows(people)
    assert all(0 <= x <= 1920 - SIDE and 0 <= y <= 1080 - SIDE for x, y in w)
    for b in people:
        assert any(x <= b[0] and b[2] <= x + SIDE and y <= b[1] and b[3] <= y + SIDE for x, y in w)
    assert len(w) == 3 and windows([]) == []


def test_a_person_wider_than_a_window_still_ends_the_search():
    assert len(windows([[0, 0, 1500, 1000]])) == 1


def test_labels_are_relative_to_the_window_and_cut_boxes_need_enough_left():
    boxes = [{"cls": "person", "box": [580, 220, 1060, 700]}, {"cls": "no_helmet", "box": [90, 120, 190, 220]},
             {"cls": "helmet", "box": [50, 120, 150, 220]}, {"cls": "ignore", "box": [300, 300, 400, 400]}]
    assert lines(boxes, 100, 120) == ["5 0.750000 0.354167 0.500000 0.500000", "6 0.046875 0.052083 0.093750 0.104167",
                                      "0 0.026042 0.052083 0.052083 0.104167"]
    assert lines(boxes[2:3], 111, 120) == []            # 39 of 100 pixels are left
