"""Recover short notes from independent OMR results."""

from copy import deepcopy
from fractions import Fraction

from music21 import harmony, stream

SHORT_NOTE_LIMIT = Fraction(2, 3)
MIN_SHORT_NOTE_GAIN = 1


def _short_note_count(measure: stream.Measure) -> int:
    return sum(
        Fraction(element.duration.quarterLength) <= SHORT_NOTE_LIMIT
        for element in measure.recurse().notes
    )


def _note_event_count(measure: stream.Measure) -> int:
    return sum(1 for _ in measure.recurse().notes)


def _rest_count(measure: stream.Measure) -> int:
    return sum(1 for _ in measure.recurse().getElementsByClass("Rest"))


def _measure_rhythm_error(measure: stream.Measure) -> Fraction:
    expected = Fraction(measure.barDuration.quarterLength) - Fraction(
        measure.paddingLeft or 0
    )
    actual = Fraction(measure.highestTime)
    return abs(actual - expected)


def _measure_key(measure: stream.Measure) -> tuple[str, str]:
    return str(measure.number), str(measure.numberSuffix or "")


def _sounding_notes(measure: stream.Measure):
    return [
        event
        for event in measure.recurse().notes
        if not isinstance(event, harmony.ChordSymbol)
    ]


def _preserve_matching_pitches(
    primary: stream.Measure,
    replacement: stream.Measure,
) -> None:
    remaining = _sounding_notes(replacement)
    used: set[int] = set()

    for source in _sounding_notes(primary):
        source_x = source.style.absoluteX
        candidate = min(
            (
                event
                for event in remaining
                if id(event) not in used
                and source_x is not None
                and event.style.absoluteX is not None
                and abs(float(event.style.absoluteX) - float(source_x)) <= 8
            ),
            key=lambda event: abs(
                float(event.style.absoluteX) - float(source_x)
            ),
            default=None,
        )
        if candidate is None:
            continue

        source_pitches = list(source.pitches)
        candidate_pitches = list(candidate.pitches)
        if len(source_pitches) != len(candidate_pitches):
            continue
        candidate.pitches = [deepcopy(pitch) for pitch in source_pitches]
        used.add(id(candidate))


def recover_missing_short_notes(
    primary_score: stream.Score,
    alternative_score: stream.Score,
    *,
    append_trailing: bool = True,
    verified_rest_measures: set[int] | None = None,
) -> list[str]:
    warnings: list[str] = []

    for part_number, (primary_part, alternative_part) in enumerate(
        zip(primary_score.parts, alternative_score.parts),
        start=1,
    ):
        primary_measures = list(
            primary_part.getElementsByClass(stream.Measure)
        )
        alternative_measures = list(
            alternative_part.getElementsByClass(stream.Measure)
        )
        alternative_by_key = {
            _measure_key(measure): measure
            for measure in alternative_measures
        }

        for primary_measure in primary_measures:
            alternative_measure = alternative_by_key.get(
                _measure_key(primary_measure)
            )
            if alternative_measure is None:
                continue
            verified_rest = primary_measure.number in (verified_rest_measures or ())
            if not append_trailing and (
                alternative_measure.barDuration.quarterLength != primary_measure.barDuration.quarterLength
                or alternative_measure.paddingLeft != primary_measure.paddingLeft
                or (not verified_rest and alternative_measure.paddingRight != primary_measure.paddingRight)
            ):
                continue

            primary_count = _note_event_count(primary_measure)
            alternative_count = _note_event_count(alternative_measure)
            recovered_count = (
                _short_note_count(alternative_measure)
                - _short_note_count(primary_measure)
            )
            recovered_rests = (
                _rest_count(alternative_measure)
                - _rest_count(primary_measure)
            )
            primary_error = _measure_rhythm_error(primary_measure)
            alternative_error = _measure_rhythm_error(
                alternative_measure
            )

            if (
                recovered_rests < 0
                or alternative_count < primary_count
                or (
                    alternative_count == primary_count
                    and recovered_rests <= 0
                )
                or (
                    recovered_count < MIN_SHORT_NOTE_GAIN
                    and not (verified_rest and alternative_count > primary_count)
                    and not (
                        recovered_rests > 0
                        and alternative_error < primary_error
                    )
                )
            ):
                continue

            if alternative_error != 0:
                continue

            if (
                alternative_count == primary_count
                and not verified_rest
                and alternative_error >= primary_error
            ):
                continue

            measure_offset = primary_measure.offset
            replacement = deepcopy(alternative_measure)
            _preserve_matching_pitches(primary_measure, replacement)

            primary_part.remove(primary_measure)
            primary_part.insert(measure_offset, replacement)

            recovered_items = []
            if recovered_count > 0:
                recovered_items.append(f"짧은 음표 {recovered_count}개")
            if recovered_rests > 0:
                recovered_items.append(f"쉼표 {recovered_rests}개")
            if not recovered_items:
                recovered_items.append(f"음표 {alternative_count - primary_count}개")
            warnings.append(
                f"{primary_measure.number}마디 파트 {part_number}: "
                f"보조 인식 결과에서 {'와 '.join(recovered_items)}를 "
                "복구했습니다."
            )

        if not append_trailing:
            continue
        primary_keys = {_measure_key(measure) for measure in primary_measures}
        last_primary_key = (
            _measure_key(primary_measures[-1])
            if primary_measures
            else None
        )
        last_primary_index = next(
            (
                index
                for index, measure in enumerate(alternative_measures)
                if _measure_key(measure) == last_primary_key
            ),
            len(alternative_measures),
        )

        for alternative_measure in alternative_measures[
            last_primary_index + 1:
        ]:
            if _measure_key(alternative_measure) in primary_keys:
                continue
            if _note_event_count(alternative_measure) == 0:
                continue

            primary_part.append(deepcopy(alternative_measure))
            warnings.append(
                f"{alternative_measure.number}마디 파트 {part_number}: "
                "보조 인식 결과에서 누락된 마지막 마디를 복구했습니다."
            )

    return warnings
