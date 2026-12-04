from fractions import Fraction
from xml.etree import ElementTree

import numpy as np
import pytest
from music21 import converter, meter, note, stream

from score2midi.cli import _set_tempo, rewrite_midi_tempo
from score2midi.measure_preview import RELEASE_SECONDS, SAMPLE_RATE, render_measure_preview
from score2midi.midi_check import read_midi_notes
from score2midi.navigation import prepare_playback_score
from score2midi.recognition_check import midi_comparison, score_events


@pytest.mark.parametrize(("bpm", "expected_ticks"), [(60, 403), (120, 806), (240, 1260)])
def test_short_grace_precedes_a_full_length_principal_in_midi(tmp_path, bpm, expected_ticks):
    score = stream.Score()
    right, left = stream.Part(), stream.Part()
    score.insert(0, right)
    score.insert(0, left)
    upper, lower = stream.Measure(1), stream.Measure(1)
    right.insert(0, upper)
    left.insert(0, lower)
    for measure in (upper, lower):
        measure.timeSignature = meter.TimeSignature("4/4")
    for start, pitch, length in [
        (0, "D5", 0), (0, "E5", 1), (1, "C5", 1),
        (2, "F5", 0), (2, "G5", Fraction(1, 4)), (Fraction(9, 4), "A5", Fraction(7, 4)),
    ]:
        upper.insert(start, note.Note(pitch, quarterLength=length) if length else note.Note(pitch).getGrace())
    lower.insert(0, note.Note("C3", quarterLength=2))
    lower.insert(2, note.Note("F3", quarterLength=2))

    xml = tmp_path / "score.musicxml"
    score.write("musicxml", fp=str(xml))
    source = converter.parse(str(xml))
    playback, warnings = prepare_playback_score(source, bpm=bpm)
    assert any("앞꾸밈음 2개" in message for message in warnings)
    assert [event.offset for event in source.parts[0].measure(1).notes] == [0, 0, 1, 2, 2, 2.25]
    source.write("musicxml", fp=str(xml))
    assert len(ElementTree.parse(xml).findall(".//grace")) == 2

    path = tmp_path / "score.mid"
    playback.write("midi", fp=str(path))
    assert converter.parse(str(path)).metronomeMarkBoundaries()[0][2].number == bpm
    ticks, notes, issues = read_midi_notes(path)
    assert not issues
    grace_length = Fraction(expected_ticks, ticks)
    short_grace_length = min(grace_length, Fraction(1, 16))
    assert [(item.part, item.pitch, Fraction(item.start, ticks), Fraction(item.length, ticks))
            for item in sorted(notes, key=lambda item: (item.part, item.start))] == [
        (1, 74, 0, grace_length),
        (1, 76, grace_length, 1),
        (1, 72, 1 + grace_length, 1),
        (1, 77, 2 + grace_length - short_grace_length, short_grace_length),
        (1, 79, 2 + grace_length, Fraction(1, 4)),
        (1, 81, Fraction(9, 4) + grace_length, Fraction(7, 4)),
        (2, 48, grace_length, 2),
        (2, 53, 2 + grace_length, 2),
    ]


def test_saving_at_a_new_bpm_recomputes_the_grace_without_mutating_notation(tmp_path):
    notation = stream.Score()
    part = stream.Part()
    measure = stream.Measure(1)
    notation.insert(0, part)
    part.insert(0, measure)
    grace = note.Note("D5").getGrace()
    measure.insert(0, grace)
    measure.insert(0, note.Note("E5"))
    _set_tempo(notation, 240)
    playback, _ = prepare_playback_score(notation, bpm=240)
    source = tmp_path / "score.mid"
    playback.write("midi", fp=str(source))

    output = tmp_path / "slower.mid"
    rewrite_midi_tempo(source, output, 60, notation=notation)

    ticks, notes, issues = read_midi_notes(output)
    assert not issues
    assert [(item.pitch, item.start, item.length) for item in notes] == [
        (74, 0, 403), (76, 403, ticks),
    ]
    assert converter.parse(str(output)).metronomeMarkBoundaries()[0][2].number == 60
    assert notation.metronomeMarkBoundaries()[0][2].number == 240
    assert grace.duration.isGrace


def test_preview_plays_a_single_grace_and_preserves_the_source_score(monkeypatch):
    score = stream.Score()
    part = stream.Part()
    score.insert(0, part)
    measure = stream.Measure(1)
    measure.timeSignature = meter.TimeSignature("4/4")
    grace = note.Note("D5").getGrace()
    principal = note.Note("E5", quarterLength=1)
    measure.insert(0, grace)
    measure.insert(0, principal)
    part.insert(0, measure)
    tones = []

    def track_tone(pitch, times):
        tones.append((pitch, times.size))
        return np.ones(times.size)

    monkeypatch.setattr("score2midi.measure_preview.load_piano_samples", lambda: {})
    monkeypatch.setattr("score2midi.measure_preview._synthetic_tone", track_tone)
    render_measure_preview(score, 1, 60)
    release = round(RELEASE_SECONDS * SAMPLE_RATE)
    grace_samples = round(Fraction(403, 10080) * SAMPLE_RATE)
    assert tones == [(74, grace_samples + release), (76, SAMPLE_RATE + release)]
    assert grace.duration.isGrace and principal.offset == 0 and principal.quarterLength == 1


@pytest.mark.parametrize("preceding_pitch", ["C5", "D5"])
def test_grace_crosses_the_barline_when_its_pitch_is_available(tmp_path, preceding_pitch):
    score = stream.Score()
    part = stream.Part()
    score.insert(0, part)
    first = stream.Measure(1)
    first.timeSignature = meter.TimeSignature("4/4")
    first.insert(3, note.Note(preceding_pitch, quarterLength=1))
    part.insert(0, first)
    second = stream.Measure(2)
    voice = stream.Voice()
    voice.insert(0, note.Note("D5", type="eighth").getGrace())
    voice.insert(0, note.Note("E5", quarterLength=1))
    second.insert(0, voice)
    part.insert(4, second)

    playback, warnings = prepare_playback_score(score, bpm=60)
    path = tmp_path / "barline.mid"
    playback.write("midi", fp=str(path))
    ticks, notes, issues = read_midi_notes(path)
    assert not issues
    expected = [(note.Note(preceding_pitch).pitch.midi, 3 * ticks, ticks)]
    if preceding_pitch == "C5":
        expected.append((74, 4 * ticks - 403, 403))
    else:
        assert any("꾸밈음 1개" in message for message in warnings)
    expected.append((76, 4 * ticks, ticks))
    assert [(item.pitch, item.start, item.length) for item in sorted(notes, key=lambda item: item.start)] == expected
    reference, actual, _ = midi_comparison(playback, score_events(playback), path)
    assert actual == reference


def test_unsupported_graces_leave_the_principal_notes_intact(tmp_path):
    score = stream.Score()
    part = stream.Part()
    measure = stream.Measure(1)
    score.insert(0, part)
    part.insert(0, measure)
    measure.insert(0, note.Note("C5").getGrace())
    measure.insert(0, note.Note("D5", type="eighth").getGrace(appoggiatura=True))
    measure.insert(0, note.Note("E5"))
    grace = note.Note("F5").getGrace()
    grace.duration.stealTimePrevious = 0.15
    measure.insert(1, grace)
    measure.insert(1, note.Note("G5"))

    playback, warnings = prepare_playback_score(score)
    assert any("꾸밈음 3개" in message for message in warnings)
    assert len([event for event in measure.notes if event.duration.isGrace]) == 3
    path = tmp_path / "unsupported.mid"
    playback.write("midi", fp=str(path))
    ticks, notes, issues = read_midi_notes(path)
    assert not issues
    assert [(event.pitch, event.start, event.length) for event in notes] == [(76, 0, ticks), (79, ticks, ticks)]


def test_recognized_grace_group_and_appoggiatura_keep_the_later_beat(tmp_path):
    score = stream.Score()
    part = stream.Part()
    score.insert(0, part)
    measure = stream.Measure(1)
    part.insert(0, measure)
    for pitch in ("C5", "D5"):
        measure.insert(0, note.Note(pitch, type="16th").getGrace())
    measure.insert(0, note.Note("E5"))
    appoggiatura = note.Note("G5", type="eighth").getGrace()
    appoggiatura.duration.slash = False
    measure.insert(1, appoggiatura)
    measure.insert(1, note.Note("F5"))
    measure.insert(2, note.Note("A5"))

    playback, _ = prepare_playback_score(score, bpm=60)
    output = tmp_path / "graces.mid"
    playback.write("midi", fp=output)
    ticks, events, issues = read_midi_notes(output)
    assert not issues
    start = 2 * 403
    assert [(event.pitch, event.start, event.length) for event in events] == [
        (72, 0, 403), (74, 403, 403), (76, start, ticks),
        (79, start + ticks, ticks // 2), (77, start + ticks + ticks // 2, ticks // 2),
        (81, start + 2 * ticks, ticks),
    ]
