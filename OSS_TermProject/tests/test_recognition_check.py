from collections import Counter
from copy import deepcopy
from fractions import Fraction

from music21 import chord, harmony, note, stream

from score2midi.recognition_check import Event, differences, measure_stages, score_events


def test_recognition_comparison_keeps_repeated_notes_and_reports_changes():
    score = stream.Score()
    right = stream.Part()
    score.append(right)
    bar = stream.Measure(number=2)
    right.append(bar)
    bar.insert(0, harmony.ChordSymbol("C"))
    bar.insert(0, chord.Chord(["C4", "E4"], quarterLength=Fraction(1, 2)))
    bar.insert(Fraction(1, 2), note.Note("C4", quarterLength=Fraction(1, 2)))
    bar.insert(1, note.Note("D4"))

    expected = score_events(score)
    first = Event(2, 1, Fraction(0), Fraction(1, 2), 60)
    repeated = first._replace(start=Fraction(1, 2))
    assert expected[first] == expected[repeated] == 1
    assert expected.total() == 4

    actual = expected - Counter([repeated, first._replace(midi=64)])
    actual.update([repeated._replace(length=Fraction(1, 4)), first._replace(midi=65)])
    assert (expected & actual).total() == 2
    length, pitch = differences(expected, actual)
    assert length.startswith("2마디 오른손 · 길이 차이")
    assert pitch.startswith("2마디 오른손 · 음높이 차이")

    a = first._replace(part=2, midi=48)
    b = a._replace(start=Fraction(1, 2), midi=50)
    late = Counter([a._replace(start=Fraction(1, 2)), b._replace(start=Fraction(1))])
    timing_changes = differences(Counter([a, b]), late)
    assert len(timing_changes) == 2
    assert all(line.startswith("2마디 왼손 · 시작 위치 차이") for line in timing_changes)


def test_measure_stages_shows_eighth_rest_and_separate_note_lengths():
    reference = stream.Score()
    right = stream.Part()
    reference.append(right)
    first = stream.Measure(number=1)
    first.append([note.Rest(quarterLength=0.5), note.Note("E5", quarterLength=0.25)])
    right.append(first)
    second = stream.Measure(number=2)
    second.append(note.Note("G5"))
    right.append(second)
    left = stream.Part()
    reference.insert(0, left)
    bass = stream.Measure(number=1)
    bass.append(note.Note("C3"))
    left.append(bass)
    initial = deepcopy(reference)
    initial.parts[0].measure(1).notes[0].quarterLength = 0.5

    expected = score_events(reference, measure_number=1, include_rests=True)
    raw = score_events(initial, measure_number=1, include_rests=True)
    initial.parts[0].measure(1).notes[0].quarterLength = 0.25
    final = score_events(initial, measure_number=1, include_rests=True)
    lines = measure_stages(1, expected, raw, final)
    assert "오른손" in lines and "왼손" in lines
    assert "  0 | 쉼표 (1/2박) | 쉼표 (1/2박) | 쉼표 (1/2박)" in lines
    assert "  1/2 | E5 (1/4박) | E5 (1/2박) | E5 (1/4박)" in lines
    assert not any("G5" in line for line in lines)
