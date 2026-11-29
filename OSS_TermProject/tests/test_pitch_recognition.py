from music21 import clef, key, meter, note, pitch, stream

from score2midi.pitch_recognition import recovered_pitch_reader


STAFF = (100, 110, 120, 130, 140)


def test_recovers_lower_staff_with_its_inherited_treble_clef_and_measure_accidentals():
    part = stream.Part()
    opening = stream.Measure(number=1)
    opening.insert(0, meter.TimeSignature("4/4"))
    opening.insert(0, clef.TrebleClef())
    opening.insert(0, key.KeySignature(1))
    bar = stream.Measure(number=2)
    explicit_natural = note.Note("F4")
    explicit_natural.pitch.accidental = pitch.Accidental("natural")
    explicit_natural.pitch.accidental.displayStatus = True
    explicit_natural.style.absoluteX = 30
    bar.insert(1, explicit_natural)
    following = stream.Measure(number=3)
    for start, measure in enumerate((opening, bar, following)):
        part.insert(start * 4, measure)

    read = recovered_pitch_reader(bar, STAFF, 100, 2)
    assert read is not None
    assert read(120, 140).nameWithOctave == "E4"
    assert read(120, 135).nameWithOctave == "F#4"
    assert read(180, 135).midi == 65
    assert read(180, 100).nameWithOctave == "F#5"
    read_next = recovered_pitch_reader(following, STAFF, 100, 2)
    assert read_next is not None
    assert read_next(180, 135).nameWithOctave == "F#4"


def test_reads_in_bar_clef_and_key_changes_only_if_position_is_known():
    bar = stream.Measure(number=1)
    bar.insert(0, meter.TimeSignature("4/4"))
    bar.insert(0, clef.BassClef())
    changed_clef = clef.TrebleClef()
    bar.insert(2, changed_clef)
    signature = key.KeySignature(-3)
    signature.style.absoluteX = 50
    bar.insert(2, signature)
    assert recovered_pitch_reader(bar, STAFF, 100, 1) is None

    changed_clef.style.absoluteX = 50
    read = recovered_pitch_reader(bar, STAFF, 100, 1)
    assert read is not None
    assert read(145, 140).nameWithOctave == "G2"
    assert read(160, 140).nameWithOctave == "E-4"


def test_carries_a_clef_printed_at_the_previous_bar_end():
    part = stream.Part()
    first = stream.Measure(number=1)
    first.insert(0, meter.TimeSignature("4/4"))
    first.insert(0, clef.TrebleClef())
    first.insert(4, clef.BassClef())
    second = stream.Measure(number=2)
    part.insert(0, first)
    part.insert(4, second)
    read = recovered_pitch_reader(second, STAFF, 0, 1)
    assert read is not None
    assert read(20, 140).nameWithOctave == "G2"
