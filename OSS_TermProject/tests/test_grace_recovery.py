import cv2
import numpy as np
from music21 import clef, note, stream

from score2midi.grace_recovery import _Template, _recover_measure
from score2midi.grace_groups import find_double_beamed_graces


def test_visual_grace_is_added_once_to_its_principal_voice():
    measure = stream.Measure(1)
    measure.clef = clef.TrebleClef()
    decorated, other = stream.Voice(), stream.Voice()
    measure.insert(0, decorated)
    measure.insert(0, other)
    principal = note.Note("G4")
    principal.style.absoluteX = 82
    decorated.insert(0, principal)
    plain = note.Note("B4")
    plain.style.absoluteX = 145
    other.insert(1, plain)

    shape = np.zeros((42, 23), dtype=np.uint8)
    cv2.ellipse(shape, (8, 34), (6, 4), -20, 0, 360, 255, -1)
    cv2.line(shape, (13, 33), (13, 4), 255, 2)
    cv2.line(shape, (13, 4), (20, 17), 255, 2)
    plain_ink = shape.copy()
    cv2.line(shape, (7, 21), (21, 11), 255, 2)
    staff = (26, 42, 58, 74, 90)
    ink = np.zeros((135, 190), dtype=np.uint8)
    ink[48:90, 40:63] = shape
    ink[48:90, 107:130] = plain_ink
    templates = [_Template(shape, 8, 34, (shape > 0) & (plain_ink == 0))]

    assert _recover_measure(measure, ink, staff, 0, 190, 1, templates) == 1
    assert _recover_measure(measure, ink, staff, 0, 190, 1, templates) == 0
    grace = next(event for event in decorated.notes if event.duration.isGrace)
    assert (grace.pitch.nameWithOctave, grace.offset, grace.duration.slash) == ("F4", 0, True)
    assert [(event.offset, event.quarterLength) for event in (principal, plain)] == [(0, 1), (1, 1)]
    assert len(other.notes) == 1


def test_small_heads_and_two_beams_are_required_for_a_grace_group():
    staff = (70, 90, 110, 130, 150)
    ink = np.zeros((195, 180), dtype=np.uint8)
    for y in staff:
        cv2.line(ink, (0, y), (ink.shape[1] - 1, y), 255, 1)
    for x, y in [(45, 130), (68, 120), (91, 110)]:
        cv2.ellipse(ink, (x, y), (6, 4), -18, 0, 360, 255, -1)
        cv2.line(ink, (x + 6, 75), (x + 6, y), 255, 1)
    cv2.line(ink, (51, 75), (97, 75), 255, 3)
    cv2.line(ink, (51, 82), (97, 82), 255, 3)
    clean = ink.copy()
    clean[list(staff)] = 0

    groups = find_double_beamed_graces(ink, clean, staff, 20)
    assert [[(head.x, head.y) for head in group] for group in groups] == [[(45, 130), (68, 120), (91, 110)]]
    clean[80:85] = 0
    assert not find_double_beamed_graces(ink, clean, staff, 20)
