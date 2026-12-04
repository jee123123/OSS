import cv2
import numpy as np

from score2midi.beam_layout import _MeasureRegion
from score2midi.navigation_vision import _compact_codas, _map_mark_to_measure, _PageRow, _VisualMark


def test_a_pickup_numbered_zero_does_not_shift_the_segno_back_one_measure():
    regions = {
        (1, 1): _MeasureRegion(1, 1, 0, 0, 0, 40),
        (1, 2): _MeasureRegion(1, 2, 1, 0, 40, 60),
    }
    row = _PageRow(1, 0, (50, 60, 70, 80, 90), (130, 140, 150, 160, 170), ((10, 110),))
    segno = _VisualMark("segno", 1, 0, 49, 30)
    assert _map_mark_to_measure(segno, {1: [row]}, regions, {(1, 0): 0}) == (1, True)


def test_compact_coda_can_touch_the_top_staff_line():
    ink = np.zeros((330, 390), dtype=np.uint8)
    row = _PageRow(1, 0, (138, 158, 178, 198, 218), (240, 260, 280, 300, 320), ((10, 350),))
    for y in row.treble:
        cv2.line(ink, (10, y), (350, y), 255, 2)
    cv2.ellipse(ink, (160, 108), (14, 19), 0, 0, 360, 255, 2)
    cv2.line(ink, (160, 83), (160, 139), 255, 2)
    cv2.line(ink, (139, 108), (181, 108), 255, 2)

    assert [(item.kind, round(item.x)) for item in _compact_codas(ink, row, 20)] == [("coda", 160)]
