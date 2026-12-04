"""Compare conversions of printed test scores with their reference MusicXML."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from operator import attrgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
from xml.etree.ElementTree import ParseError

from music21 import chord, converter, harmony, note, pitch
from music21.exceptions21 import Music21Exception

from score2midi.cli import convert_pages
from score2midi.midi_check import read_midi_notes
from score2midi.navigation import prepare_playback_score

REST_PITCH = -1


class Event(NamedTuple):
    measure: int
    part: int
    start: Fraction
    length: Fraction
    midi: int


def score_events(
    score, *, measure_number: int | None = None, include_rests: bool = False,
) -> Counter[Event]:
    events: Counter[Event] = Counter()
    for part_index, part in enumerate(score.parts, 1):
        for measure in part.stripTies().getElementsByClass("Measure"):
            if measure_number is not None and measure.number != measure_number:
                continue
            for event in measure.recurse().notesAndRests:
                if event.duration.isGrace or isinstance(event, harmony.Harmony):
                    continue
                if isinstance(event, note.Rest):
                    pitches = [REST_PITCH] if include_rests else []
                else:
                    members = event.notes if isinstance(event, chord.Chord) else (event,)
                    pitches = [member.pitch.midi for member in members if isinstance(member, note.Note)]
                for midi in pitches:
                    events[Event(
                        measure.number, part_index,
                        Fraction(event.getOffsetInHierarchy(measure)),
                        Fraction(event.quarterLength), midi,
                    )] += 1
    return events


def _event_name(event: Event) -> str:
    if event.midi == REST_PITCH:
        return "쉼표"
    return pitch.Pitch(midi=event.midi).nameWithOctave.replace("-", "♭")


def _describe(event: Event) -> str:
    return f"{_event_name(event)} · 시작 {event.start}박 · 길이 {event.length}박"


def measure_stages(
    measure: int, expected: Counter[Event], initial: Counter[Event], final: Counter[Event],
) -> list[str]:
    lines = [f"[{measure}마디 단계별 비교]"]
    if not expected:
        lines.append("정답 악보에서 이 마디의 음표나 쉼표를 찾을 수 없습니다.")
        return lines

    by_part = defaultdict(lambda: defaultdict(lambda: [[], [], []]))
    for column, stage in enumerate((expected, initial, final)):
        for event in sorted(stage.elements()):
            by_part[event.part][event.start][column].append(
                f"{_event_name(event)} ({event.length}박)"
            )
    hands = {1: "오른손", 2: "왼손"} if set(by_part) == {1, 2} else {}
    for part, rows in sorted(by_part.items()):
        lines.extend((hands.get(part, f"파트 {part}"), "  시작(박) | 정답 | 최초 인식 | 최종 결과"))
        for start, cells in sorted(rows.items()):
            values = [" + ".join(cell) or "—" for cell in cells]
            lines.append(f"  {start} | " + " | ".join(values))
    return lines


def differences(expected: Counter[Event], actual: Counter[Event]) -> list[str]:
    missing = defaultdict(list)
    surplus = defaultdict(list)
    for event in sorted((expected - actual).elements()):
        missing[event.measure, event.part].append(event)
    for event in sorted((actual - expected).elements()):
        surplus[event.measure, event.part].append(event)

    lines = []
    for measure, part in sorted(missing.keys() | surplus.keys()):
        hand = {1: "오른손", 2: "왼손"}.get(part, f"파트 {part}")
        location = f"{measure}마디 {hand}"
        wanted, found = missing[measure, part], surplus[measure, part]

        # Pair only when the two remaining fields identify a note on both sides.
        for signature, label in [
            (attrgetter("start", "midi"), "길이"),
            (attrgetter("length", "midi"), "시작 위치"),
            (attrgetter("start", "length"), "음높이"),
        ]:
            for old in tuple(wanted):
                key = signature(old)
                candidates = [event for event in found if signature(event) == key]
                if len(candidates) != 1 or sum(
                    signature(event) == key for event in wanted
                ) != 1:
                    continue
                new = candidates[0]
                wanted.remove(old)
                found.remove(new)
                lines.append(f"{location} · {label} 차이 · {_describe(old)} → {_describe(new)}")
        lines.extend(f"{location} · 누락 · {_describe(event)}" for event in wanted)
        lines.extend(f"{location} · 추가 · {_describe(event)}" for event in found)
    return lines


def _comparison(label: str, expected: Counter[Event], actual: Counter[Event]) -> str:
    matched = (expected & actual).total()
    total = expected.total()
    unmatched = (actual - expected).total()
    return (
        f"{label} · 정답 일치 {matched}/{total} ({matched / total:.1%})"
        f" · 정답과 일치하지 않는 출력 음표 {unmatched}개"
    )


def _midi_reference(reference):
    playback, _ = prepare_playback_score(reference)
    for part in playback.parts:
        for number, measure in enumerate(part.getElementsByClass("Measure"), 1):
            measure.number = number
    return playback


def midi_comparison(
    reference, expected: Counter[Event], path: Path,
) -> tuple[Counter[Event], Counter[Event], list[str]]:
    ticks, notes, issues = read_midi_notes(path)
    measures = list(reference.parts[0].getElementsByClass("Measure"))
    if not measures:
        raise ValueError("정답 악보에서 MIDI와 대조할 마디를 찾을 수 없습니다.")

    starts = [Fraction(measure.offset) for measure in measures]
    last = measures[-1]
    duration = Fraction(last.barDuration.quarterLength) - Fraction(last.paddingLeft) - Fraction(last.paddingRight)
    boundaries = [round(start * ticks) for start in (*starts, starts[-1] + duration)]

    rounded = Counter()
    for event, count in expected.items():
        index = event.measure - 1
        start_tick = round((starts[index] + event.start) * ticks)
        index = max(0, bisect_right(boundaries, start_tick) - 1)
        rounded[event._replace(
            measure=index + 1,
            start=Fraction(start_tick - boundaries[index], ticks),
            length=Fraction(round(event.length * ticks), ticks),
        )] += count

    actual: Counter[Event] = Counter()
    for part, pitch_number, start, length in notes:
        index = max(0, bisect_right(boundaries, start) - 1)
        actual[Event(
            index + 1, part, Fraction(start - boundaries[index], ticks),
            Fraction(length, ticks), pitch_number,
        )] += 1
    return rounded, actual, issues


def run_checks(
    fixtures: Path, audiveris: str, scratch: Path, *, sample: str | None = None, measure: int = 1,
) -> tuple[str, bool]:
    inputs = sorted(fixtures.glob("*.png"))
    if sample is not None:
        inputs = [image for image in inputs if image.stem == sample]
    if not inputs:
        raise ValueError(f"테스트 악보 PNG를 찾을 수 없습니다. {fixtures} ({sample or '*.png'})")
    lines = [
        "Score2MIDI 악보 인식 비교",
        "저장된 MusicXML의 마디별 음높이, 시작 위치, 길이를 정답과 비교했습니다.",
        "박 수는 4분음표를 1박으로 계산하며 시작 위치는 마디 안에서 0부터 셉니다.",
        "단계별 표는 음높이 보정을 켠 변환을 보여주며, 괄호는 길이, —는 해당 시작 위치에 항목 없음입니다.",
        "MIDI 검사는 정답 악보의 재생 순서와 마디 시작 시각을 기준으로 양손을 대조합니다.",
    ]
    failures = 0
    total_fixed = total_regressed = 0
    reference_count = matched_before = matched_after = 0
    for image in inputs:
        print(f"{image.stem} 비교 중", flush=True)
        lines.extend(("", f"[{image.stem}]"))
        expected_file = image.with_suffix(".musicxml")
        try:
            if not expected_file.is_file():
                raise FileNotFoundError(f"정답 MusicXML을 찾을 수 없습니다. {expected_file}")
            reference = converter.parse(str(expected_file))
            reference_measure = score_events(reference, measure_number=measure, include_rests=True)
            expected = score_events(reference)
            if not expected:
                raise ValueError("정답 악보에 비교할 음표가 없습니다.")
            playback = _midi_reference(reference)
            expected_playback = score_events(playback)
            initial_measure: Counter[Event] = Counter()

            def record_initial(score) -> None:
                initial_measure.update(score_events(score, measure_number=measure, include_rests=True))

            modes = {}
            midi_modes = {}
            for enabled in (False, True):
                midi_file = scratch / f"{image.stem}-{enabled}.mid"
                convert_pages(
                    [image], midi_file, audiveris, verify_pitches=enabled,
                    on_initial_score=record_initial if enabled else None,
                )
                converted = converter.parse(str(midi_file.with_suffix(".musicxml")))
                modes[enabled] = score_events(converted)
                midi_modes[enabled] = midi_comparison(playback, expected_playback, midi_file)
                if enabled:
                    final_measure = score_events(converted, measure_number=measure, include_rests=True)
        except (OSError, RuntimeError, ValueError, Music21Exception, ParseError) as error:
            failures += 1
            lines.append(f"비교 실패 · {error}")
            continue

        same_output = modes[False] == modes[True]
        for enabled, label in ((False, "음높이 보정 끄기"), (True, "음높이 보정 켜기")):
            lines.append(_comparison(label, expected, modes[enabled]))
            if not same_output:
                lines.extend(f"  {line}" for line in differences(expected, modes[enabled]))
        if same_output:
            lines.extend(f"  {line}" for line in differences(expected, modes[True]))

        before, after = (expected & modes[enabled] for enabled in (False, True))
        fixed, regressed = after - before, before - after
        reference_count += expected.total()
        matched_before += before.total()
        matched_after += after.total()
        total_fixed += fixed.total()
        total_regressed += regressed.total()
        lines.append(f"새로 맞은 정답 {fixed.total()}개 · 새로 틀린 정답 {regressed.total()}개")
        lines.extend(measure_stages(measure, reference_measure, initial_measure, final_measure))
        lines.append("[내보낸 MIDI 검사]")
        same_midi = midi_modes[False] == midi_modes[True]
        for enabled, label in ((False, "음높이 보정 끄기"), (True, "음높이 보정 켜기")):
            midi_expected, midi_actual, issues = midi_modes[enabled]
            lines.append(_comparison(label, midi_expected, midi_actual))
            if enabled or not same_midi:
                lines.extend(f"  {line}" for line in differences(midi_expected, midi_actual))
                lines.extend(f"  {issue}" for issue in issues)

    lines.extend((
        "",
        f"합계 · 악보 {len(inputs) - failures}/{len(inputs)}개 비교 완료"
        f" · 정답 일치 끄기 {matched_before}/{reference_count}, 켜기 {matched_after}/{reference_count}"
        f" · 새로 맞은 정답 {total_fixed}개 · 새로 틀린 정답 {total_regressed}개",
    ))
    return "\n".join(lines) + "\n", bool(failures)


def main() -> int:
    parser = argparse.ArgumentParser(description="테스트 악보를 변환하고 음높이 보정 전후를 비교합니다.")
    parser.add_argument("--audiveris", default="audiveris", help="Audiveris 실행 파일 경로")
    parser.add_argument(
        "--fixtures", type=Path, default=Path("tests/recognition_scores"),
        help="PNG와 같은 이름의 정답 MusicXML이 들어 있는 폴더",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/recognition-check.txt"),
        help="텍스트 보고서를 저장할 경로",
    )
    parser.add_argument("--sample", help="검사할 PNG 하나의 파일명(확장자 제외)")
    parser.add_argument("--measure", type=int, default=1, help="단계별 표에 표시할 마디 번호(기본값: 1)")
    args = parser.parse_args()
    if args.measure < 0:
        parser.error("마디 번호는 0 이상이어야 합니다.")
    try:
        with TemporaryDirectory(prefix="score2midi-check-") as folder:
            report, failed = run_checks(
                args.fixtures, args.audiveris, Path(folder), sample=args.sample, measure=args.measure,
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(report.splitlines()[-1])
    print(f"비교 보고서 · {args.output.resolve()}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
