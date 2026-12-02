"""Read exact note attacks and releases from Score2MIDI's exported file."""

from collections import defaultdict, deque
from pathlib import Path
from typing import NamedTuple

from music21 import midi


class MidiNote(NamedTuple):
    part: int
    pitch: int
    start: int
    length: int


def read_midi_notes(path: Path) -> tuple[int, list[MidiNote], list[str]]:
    file = midi.MidiFile()
    file.readstr(path.read_bytes())
    if not file.ticksPerQuarterNote or not file.tracks:
        raise ValueError("MIDI의 박자 단위나 트랙을 읽을 수 없습니다.")

    notes = []
    issues = []
    # music21 exports a shared tempo track before the parts, including empty parts.
    for part, track in enumerate(file.tracks[1:], 1):
        active = defaultdict(deque)
        overlap = unmatched_off = 0
        for tick, event in midi.translate.getTimeForEvents(track):
            key = event.channel, event.pitch
            if event.isNoteOn():
                overlap += bool(active[key])
                active[key].append(tick)
            elif event.isNoteOff():
                if active[key]:
                    start = active[key].popleft()
                    notes.append(MidiNote(part, event.pitch, start, tick - start))
                else:
                    unmatched_off += 1
        incomplete_on = sum(len(starts) for starts in active.values())
        if overlap:
            issues.append(f"MIDI 파트 {part} · 앞 음이 끝나기 전에 같은 음을 다시 누름 {overlap}개")
        if unmatched_off or incomplete_on:
            issues.append(
                f"MIDI 파트 {part} · 시작 없는 음 끝 {unmatched_off}개"
                f" · 끝 없는 음 시작 {incomplete_on}개"
            )
    return file.ticksPerQuarterNote, notes, issues
