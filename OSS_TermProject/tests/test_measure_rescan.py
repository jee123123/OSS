from copy import deepcopy
from pathlib import Path

from music21 import converter, note, stream
from PIL import Image

from score2midi.beam_image import _gray_array, _ink_mask, match_page_staves
from score2midi.beam_layout import _staff_bounds
from score2midi.measure_rescan import StaffCrop, rescan_empty_measure
from score2midi.preprocess import preprocess_page


def test_rescan_verifies_both_hands_and_rejects_a_mismatched_pitch():
    fixture = Path(__file__).with_name("recognition_scores") / "03-meter-changes-and-repeats.png"
    score = converter.parse(str(fixture.with_suffix(".musicxml")))
    targets = [part.measure(4) for part in score.parts]
    recognized = stream.Score()
    for target in targets:
        part = stream.Part()
        part.insert(0, deepcopy(target))
        recognized.insert(0, part)
        for event in list(target.notes):
            target.remove(event)
        target.insert(0, note.Rest(quarterLength=3, fullMeasure=True))

    with Image.open(fixture) as original, preprocess_page(original) as page:
        ink = _ink_mask(_gray_array(page))
        scale = page.width / original.width
        staves = []
        for lines in match_page_staves(page, 4)[2:]:
            left, right = _staff_bounds(page, lines)
            staves.append(StaffCrop(
                lines, left, round(728 * scale), right, 4.2, round(778 * scale),
                (lines[-1] - lines[0]) / 4,
            ))
        wrong_pitch = deepcopy(recognized)
        wrong_pitch.parts[0].measure(4).notes[0].pitch.nameWithOctave = "D5"
        assert rescan_empty_measure(page, ink, targets, staves, {0}, lambda _: wrong_pitch) == {}
        assert all(not list(target.notes) and target.highestTime == 3 for target in targets)

        assert rescan_empty_measure(page, ink, targets, staves, {0, 1}, lambda _: recognized) == {0: 5, 1: 4}
    assert [target.offset for target in targets] == [6, 6]
    assert [[(event.pitch.midi, event.offset) for event in target.notes] for target in targets] == [
        [(72, 0), (76, 0.5), (79, 1), (76, 1.5), (72, 2)],
        [(48, 0), (55, 0.5), (52, 1), (48, 1.5)],
    ]
