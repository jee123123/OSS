from fractions import Fraction
from pathlib import Path

from music21 import clef, meter, note, stream
from PIL import Image

from score2midi.beam_image import _gray_array, _ink_mask, match_page_staves
from score2midi.beam_layout import _staff_bounds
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


def test_recovers_accompaniment_when_a_long_beamed_stem_matches_an_existing_note():
    fixture = Path(__file__).with_name("recognition_scores") / "02-eighth-rest-and-beams.png"
    with Image.open(fixture) as source, preprocess_page(source) as page:
        ink = _ink_mask(_gray_array(page))
        staff = match_page_staves(page, 4)[1]
        left, staff_right = _staff_bounds(page, staff)

    measure = stream.Measure(1)
    measure.clef = clef.BassClef()
    measure.timeSignature = meter.TimeSignature("4/4")
    voices = [stream.Voice(), stream.Voice()]
    for voice in voices:
        measure.insert(0, voice)
    for name, x, start, voice_index in [
        ("C3", 75, 0, 0), ("G3", 100, 1, 0), ("E3", 127, 2, 0),
        ("G3", 153, 3, 0), ("F3", 179, 3.5, 1),
    ]:
        event = note.Note(name)
        event.style.absoluteX = x
        voices[voice_index].insert(start, event)

    original = list(measure.recurse().notes)
    long_stem_note = original[1]
    scale = (staff_right - left) / 589
    right = left + 301 * scale
    long_stem_note.pitch.step = "A"
    assert not _repair_measure(measure, original, Fraction(4), ink, staff, left, right, scale, leading_rest=False)
    assert list(measure.recurse().notes) == original

    long_stem_note.pitch.step = "G"
    assert _repair_measure(measure, original, Fraction(4), ink, staff, left, right, scale, leading_rest=False)
    assert [(event.nameWithOctave, event.offset, event.quarterLength) for event in measure.notes] == [
        ("C3", 0, 0.5), ("G3", 0.5, 0.5), ("E3", 1, 0.5),
        ("G3", 1.5, 0.5), ("F3", 2, 1), ("E3", 3, 1),
    ]
    assert not measure.voices and not list(measure.getElementsByClass(note.Rest))
