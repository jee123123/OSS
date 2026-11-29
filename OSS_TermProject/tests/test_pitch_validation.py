import cv2
import numpy as np
from music21 import clef, key, meter, note, stream, tie
from PIL import Image

from score2midi.pitch_validation import _verify_measure, verify_recognized_pitches


STAFF = (72, 88, 104, 120, 136)


def _score(names):
    score = stream.Score()
    part = stream.Part()
    bar = stream.Measure(number=1)
    bar.insert(0, meter.TimeSignature("4/4"))
    bar.insert(0, clef.TrebleClef())
    bar.insert(0, key.KeySignature(1))
    for offset, (x, name) in enumerate(zip((130, 200, 270, 340), names)):
        event = note.Note(name)
        event.style.absoluteX = x - 24 - 8
        bar.insert(offset, event)
    part.insert(0, bar)
    score.insert(0, part)
    return score, bar


def test_checks_filled_noteheads_from_the_image_and_corrects_pitch_only(tmp_path):
    score, bar = _score(("F#4", "G4", "G4", "B4"))
    image = np.full((420, 460), 255, dtype=np.uint8)
    for y in STAFF:
        cv2.line(image, (24, y), (424, y), 0, 1)
    for x, y in zip((130, 200, 270, 340), (128, 120, 112, 104)):
        cv2.ellipse(image, (x, y), (10, 7), -12, 0, 360, 0, -1)
        cv2.line(image, (x + 7, y), (x + 7, y - 42), 0, 2)
    document = tmp_path / "page.tiff"
    with Image.fromarray(image) as page:
        page.save(document)
    xml = tmp_path / "layout.musicxml"
    xml.write_text(
        '<score-partwise><part id="P1"><measure number="1" width="400"/></part></score-partwise>',
        encoding="utf-8",
    )
    details = verify_recognized_pitches(score, document, xml)
    assert len(details) == 1 and "음높이 1개" in details[0]
    assert [event.pitch.nameWithOctave for event in bar.notes] == ["F#4", "G4", "A4", "B4"]
    assert [(event.offset, event.quarterLength) for event in bar.notes] == [
        (0, 1), (1, 1), (2, 1), (3, 1),
    ]
    assert not verify_recognized_pitches(score, document, xml)


def test_does_not_guess_when_a_head_is_ambiguous_or_the_note_is_tied():
    heads = [(x, y, 0.90) for x, y in zip((130, 200, 270, 340), (128, 120, 112, 104))]
    _, bar = _score(("F#4", "G4", "G4", "B4"))
    assert _verify_measure(bar, STAFF, 24, 1, heads + [(270, 120, 0.60)]) == 0
    bar.notes[2].tie = tie.Tie("start")
    assert _verify_measure(bar, STAFF, 24, 1, heads) == 0
    bar.notes[2].tie = None
    assert _verify_measure(bar, STAFF, 24, 1, heads[1:3]) == 0
    assert bar.notes[2].pitch.nameWithOctave == "G4"
