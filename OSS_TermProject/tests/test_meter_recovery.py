from fractions import Fraction

from music21 import bar, converter, meter, note, stream

from score2midi.meter_recovery import _apply_six_eight
from score2midi.midi_check import read_midi_notes
from score2midi.navigation import prepare_playback_score
from score2midi.rhythm_corrector import correct_rhythm


def test_mixed_meter_keeps_both_hands_on_the_same_midi_timeline(tmp_path):
    score = stream.Score()
    for name in ("E5", "C3"):
        part = stream.Part()
        score.insert(0, part)
        first = stream.Measure(number=1)
        first.timeSignature = meter.TimeSignature("3/8")
        first.append([note.Note(name, quarterLength=0.5) for _ in range(3)])
        part.append(first)
        middle = stream.Measure(number=2)
        spurious = note.Note("A2", quarterLength=4)
        spurious.style.absoluteX = 8
        genuine = note.Note(name, quarterLength=3)
        genuine.style.absoluteX = 45
        middle.insert(0, spurious)
        middle.insert(0, genuine)
        part.append(middle)
        last = stream.Measure(number=3)
        last.timeSignature = meter.TimeSignature("3/8")
        last.append(note.Note(name, quarterLength=1.5))
        part.append(last)

        assert not _apply_six_eight(middle, left=100, scale=1, symbol=(112, 134, 20))
        assert list(middle.notes) == [genuine]

    correct_rhythm(score)
    xml = tmp_path / "meters.musicxml"
    score.write("musicxml", fp=str(xml))
    stored = converter.parse(str(xml))
    assert all([m.offset for m in part.getElementsByClass(stream.Measure)] == [0, 1.5, 4.5]
               for part in stored.parts)
    assert stored.parts[0].measure(1).notes[0].quarterLength == 0.5

    performance, _ = prepare_playback_score(stored)
    path = tmp_path / "meters.mid"
    performance.write("midi", fp=str(path))
    ticks, notes, issues = read_midi_notes(path)
    assert not issues
    assert {event.part for event in notes if Fraction(event.start, ticks) == Fraction(9, 2)} == {1, 2}
    assert all(0 < event.length < ticks / 2 for event in notes if event.start == 0)


def test_native_repeats_expand_before_articulation_shortens_notes(tmp_path):
    score = stream.Score()
    part = stream.Part()
    score.append(part)
    for number, signature in enumerate(("3/8", "6/8", "3/8"), 1):
        measure = stream.Measure(number=number)
        measure.timeSignature = meter.TimeSignature(signature)
        measure.append(note.Note("C4", quarterLength=measure.barDuration.quarterLength))
        if number == 1:
            measure.leftBarline = bar.Repeat(direction="start")
        if number == 2:
            measure.rightBarline = bar.Repeat(direction="end")
        part.append(measure)

    performance, _ = prepare_playback_score(score)
    path = tmp_path / "repeat.mid"
    performance.write("midi", fp=str(path))
    ticks, notes, issues = read_midi_notes(path)
    assert not issues
    assert [Fraction(event.start, ticks) for event in notes] == [
        0, Fraction(3, 2), Fraction(9, 2), 6, 9,
    ]
    assert all(previous.start + previous.length < current.start
               for previous, current in zip(notes, notes[1:]))
