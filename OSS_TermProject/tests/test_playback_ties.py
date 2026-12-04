from music21 import chord, note, spanner, stream, tie

from score2midi.midi_check import read_midi_notes
from score2midi.navigation import prepare_playback_score


def test_partial_chord_tie_keeps_the_other_pitch_attacks(tmp_path):
    score = stream.Score()
    part = stream.Part()
    measure = stream.Measure(1)
    score.insert(0, part)
    part.insert(0, measure)
    before = chord.Chord(["C4", "E4"])
    after = chord.Chord(["C4", "E4"])
    before.notes[0].tie = tie.Tie("start")
    after.notes[0].tie = tie.Tie("stop")
    measure.insert(0, before)
    measure.insert(1, after)

    playback, _ = prepare_playback_score(score)
    path = tmp_path / "partial.mid"
    playback.write("midi", fp=path)
    ticks, notes, errors = read_midi_notes(path)
    assert not errors
    assert sorted((event.pitch, event.start, event.length) for event in notes) == [
        (60, 0, 2 * ticks), (64, 0, ticks), (64, ticks, ticks),
    ]
    assert before.notes[0].tie.type == "start" and after.notes[0].tie.type == "stop"


def test_orphan_ties_and_slurs_keep_separate_attacks(tmp_path):
    score = stream.Score()
    part = stream.Part()
    measure = stream.Measure(1)
    score.insert(0, part)
    part.insert(0, measure)
    first, second, third = (note.Note("C4") for _ in range(3))
    first.tie = tie.Tie("start")
    second.tie = tie.Tie("stop")
    measure.insert(0, first)
    measure.insert(2, second)
    measure.insert(3, third)
    measure.insert(2, spanner.Slur(second, third))

    playback, warnings = prepare_playback_score(score)
    path = tmp_path / "orphans.mid"
    playback.write("midi", fp=path)
    ticks, notes, errors = read_midi_notes(path)
    assert not errors
    assert [event.start for event in notes] == [0, 2 * ticks, 3 * ticks]
    assert all(event.length <= ticks for event in notes)
    assert any("붙임줄 2개" in warning for warning in warnings)
