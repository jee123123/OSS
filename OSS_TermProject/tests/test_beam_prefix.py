from fractions import Fraction
from pathlib import Path

from music21 import clef, meter, note, stream
from PIL import Image

from score2midi.beam_image import _gray_array, _ink_mask
from score2midi.beam_prefix import _repair_measure
from score2midi.preprocess import preprocess_page


def test_recovers_eighth_rest_and_real_double_beams():
    fixture = Path(__file__).with_name("recognition_scores") / "02-eighth-rest-and-beams.png"
    with Image.open(fixture) as source, preprocess_page(source) as page:
        ink = _ink_mask(_gray_array(page))

    measure = stream.Measure(number=1)
    measure.insert(0, clef.TrebleClef())
    measure.insert(0, meter.TimeSignature("4/4"))
    voice = stream.Voice()
    measure.insert(0, voice)
    for name, x, start, length in [
        ("E5", 100, 1, 1), ("F5", 114, 2, 1), ("G5", 127, 2, 1),
        ("E5", 140, 3, 1), ("D5", 153, 3, 0.5), ("C5", 179, 3.5, 1),
    ]:
        event = note.Note(name, quarterLength=length)
        event.style.absoluteX = x
        voice.insert(start, event)

    staff = (577, 619, 661, 703, 745)
    original = list(voice.notes)
    left, right, scale = 261, 1529, (2742 - 261) / 589
    without_rest = ink.copy()
    without_rest[620:714, 570:625] = 0
    assert not _repair_measure(measure, original, Fraction(4), without_rest, staff, left, right, scale)
    assert list(measure.recurse().notes) == original
    assert not list(measure.recurse().getElementsByClass(note.Rest))

    assert _repair_measure(measure, original, Fraction(4), ink, staff, left, right, scale)
    assert not list(measure.voices)
    events = list(measure.notesAndRests)
    assert events[0].isRest and events[0].quarterLength == Fraction(1, 2)
    assert [(event.nameWithOctave, event.offset, event.quarterLength) for event in events[1:5]] == [
        ("E5", Fraction(1, 2), Fraction(1, 4)),
        ("F5", Fraction(3, 4), Fraction(1, 4)),
        ("G5", Fraction(1), Fraction(1, 4)),
        ("E5", Fraction(5, 4), Fraction(1, 4)),
    ]
    assert measure.highestTime == 4
