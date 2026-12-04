"""Adjust articulation on a playback copy of the score."""

from collections import defaultdict
from fractions import Fraction
from itertools import groupby

from music21 import chord, defaults, duration, harmony, note, stream, tempo

GRACE_PLAYBACK_DURATION = Fraction(1, 8)
GRACE_PLAYBACK_MAX_MS = 40
REPEATED_NOTE_GAP = Fraction(1, 64)


def set_score_tempo(score: stream.Score, bpm: int) -> None:
    if not 20 <= bpm <= 300:
        raise ValueError("BPM은 20에서 300 사이여야 합니다.")

    for mark in list(score.recurse().getElementsByClass(tempo.MetronomeMark)):
        if mark.activeSite is not None:
            mark.activeSite.remove(mark)
    score.insert(0, tempo.MetronomeMark(number=bpm))


def _pitched_notes(element) -> dict[int, note.Note]:
    if isinstance(element, note.Note):
        return {element.pitch.midi: element}

    if isinstance(element, chord.Chord):
        return {
            member.pitch.midi: member
            for member in element.notes
        }

    return {}


def _forms_true_tie(
    left_note: note.Note,
    right_note: note.Note,
) -> bool:
    left_type = getattr(left_note.tie, "type", None)
    right_type = getattr(right_note.tie, "type", None)

    return (
        left_type in {"start", "continue"}
        and right_type in {"continue", "stop"}
    )


def realize_short_graces(
    measure: stream.Measure, bpm: int,
) -> tuple[int, int, list[note.Note]]:
    """Realize recognized grace notes and return the ones placed before the beat."""
    ticks_per_beat = defaults.ticksPerQuarter
    max_ticks = GRACE_PLAYBACK_MAX_MS * bpm * ticks_per_beat // 60_000
    grace_limit = min(GRACE_PLAYBACK_DURATION, Fraction(max_ticks, ticks_per_beat))
    played = skipped = 0
    before_beat = []
    for container in [measure, *measure.getElementsByClass(stream.Voice)]:
        events = list(container.notesAndRests)
        for start, group in groupby(events, key=lambda event: event.getOffsetBySite(container)):
            same_start = list(group)
            graces = [event for event in same_start if event.duration.isGrace]
            if not graces:
                continue

            following = [
                event for event in same_start
                if not event.duration.isGrace and event.quarterLength > 0
                and not isinstance(event, harmony.Harmony)
            ]
            if len(following) == 1 and all(isinstance(grace, note.Note) and grace.tie is None for grace in graces):
                principal = following[0]
                pitches = _pitched_notes(principal)
                timings = [grace.duration for grace in graces]
                has_previous_timing = any(item.makeTime or item.stealTimePrevious is not None for item in timings)
                if pitches and all(getattr(member.tie, "type", None) in (None, "start") for member in pitches.values()) and not has_previous_timing:
                    length = Fraction(principal.quarterLength)
                    short = all(
                        item.slash or 0 < duration.typeToDuration.get(item.type, 0) <= 0.25
                        for item in timings
                    )
                    steal_following = timings[0].stealTimeFollowing
                    if short and all(item.stealTimeFollowing is None for item in timings):
                        per_note = min(grace_limit, length / (4 * len(graces)))
                        ticks = int(per_note * ticks_per_beat)
                        if ticks:
                            grace_length = Fraction(ticks, ticks_per_beat)
                            for index, grace in enumerate(graces):
                                grace.duration = duration.Duration(grace_length)
                                container.setElementOffset(grace, Fraction(start) - grace_length * (len(graces) - index))
                            before_beat.extend(graces)
                            played += len(graces)
                            continue
                    elif (len(graces) == 1 and all(member.tie is None for member in pitches.values())
                          and (steal_following is None or 0 < steal_following < 1)):
                        fraction = Fraction(str(steal_following)) if steal_following is not None else Fraction(1, 2)
                        ticks = int(length * fraction * ticks_per_beat)
                        if ticks:
                            grace_length = Fraction(ticks, ticks_per_beat)
                            graces[0].duration = duration.Duration(grace_length)
                            principal.quarterLength = length - grace_length
                            container.setElementOffset(principal, Fraction(start) + grace_length)
                            played += 1
                            continue

            # Zero-length grace events can produce unmatched MIDI note-on/off messages.
            for grace in graces:
                container.remove(grace)
            skipped += len(graces)
    return played, skipped, before_beat


def omit_overlapping_graces(
    part: stream.Stream, graces: list[note.Note],
) -> tuple[int, Fraction]:
    if not graces:
        return 0, Fraction(0)

    grace_ids = {id(grace) for grace in graces}
    decorated_pitches = {grace.pitch.midi for grace in graces}
    sounding = defaultdict(list)
    for event in part.recurse().notes:
        if id(event) in grace_ids:
            continue
        for pitch in _pitched_notes(event).keys() & decorated_pitches:
            start = event.getOffsetInHierarchy(part)
            sounding[pitch].append((start, start + event.quarterLength))

    skipped = 0
    lead_in = Fraction(0)
    for grace in graces:
        start = grace.getOffsetInHierarchy(part)
        end = start + grace.quarterLength
        intervals = sounding[grace.pitch.midi]
        if any(start < other_end and other_start < end for other_start, other_end in intervals):
            grace.activeSite.remove(grace)
            skipped += 1
        else:
            intervals.append((start, end))
            lead_in = max(lead_in, -Fraction(start))
    return skipped, lead_in


def separate_repeated_notes(score: stream.Score) -> list[str]:
    corrected_count = 0

    for part in score.parts:
        events = list(part.recurse().notes)
        starts: dict[Fraction, list] = {}

        for event in events:
            start = Fraction(event.getOffsetInHierarchy(part))
            starts.setdefault(start, []).append(event)

        for left in events:
            left_start = Fraction(left.getOffsetInHierarchy(part))
            duration = Fraction(left.duration.quarterLength)
            left_end = left_start + duration
            right_events = starts.get(left_end, [])

            if not right_events:
                continue

            left_notes = _pitched_notes(left)
            should_separate = False

            for right in right_events:
                right_notes = _pitched_notes(right)
                shared_pitches = left_notes.keys() & right_notes.keys()

                if shared_pitches and not any(
                    _forms_true_tie(
                        left_notes[pitch],
                        right_notes[pitch],
                    )
                    for pitch in shared_pitches
                ):
                    should_separate = True
                    break

            if not should_separate:
                continue

            gap = min(REPEATED_NOTE_GAP, duration / 8)

            if duration <= gap:
                continue

            left.duration.quarterLength = duration - gap
            corrected_count += 1

    if corrected_count == 0:
        return []

    return [
        f"붙어서 연주되던 반복음 {corrected_count}곳을 "
        "분리했습니다."
    ]
