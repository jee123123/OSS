from music21 import meter, note, stream

from score2midi.beam_hooks import _printed_pairs


def test_only_an_overlong_dot_and_hook_pair_at_a_known_beat_is_a_candidate():
    measure = stream.Measure(1)
    measure.timeSignature = meter.TimeSignature("4/4")
    voice = stream.Voice()
    measure.insert(0, voice)
    first = note.Note("B4", quarterLength=0.5)
    second = note.Note("C5", quarterLength=0.75)
    first.style.absoluteX, second.style.absoluteX = 40, 68
    first.beams.append("start")
    second.beams.append("stop")
    voice.insert(2, first)
    voice.insert(2.5, second)
    last = note.Note("G4", quarterLength=1)
    measure.insert(3, last)

    assert list(_printed_pairs(measure)) == [(voice, first, second)]
    measure.remove(last)
    assert list(_printed_pairs(measure)) == []
