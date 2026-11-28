#!/usr/bin/env python3
"""Prepare every CUE-based album under ``input/music`` for the dataset.

The script recursively finds CUE sheets, uses CueTools for the standard CUE
syntax, and reads the project-specific ``REM ID`` and ``REM TRIM`` directives.
Each movement is written as 24 kHz / 16-bit / mono PCM WAV under
``output/<work-id>/<album-name>/``.

``REM TRIM`` is interpreted as the number of seconds to remove from the end of
the corresponding track.  The track start is never changed.  ``REM ID`` has the
form ``<work-id>::m<movement-number>`` and supplies both the work directory and
the output movement index.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from cuetools import loads


PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_ROOT = PROJECT_ROOT / "input" / "music"
OUTPUT_ROOT = PROJECT_ROOT / "output"

FFMPEG = Path(
    os.environ.get(
        "FFMPEG",
        r"C:\Program Files (x86)\ACLOS\Cross\recorder-release\ffmpeg.exe",
    )
)
FFPROBE = Path(
    os.environ.get(
        "FFPROBE",
        str(FFMPEG.with_name("ffprobe.exe")),
    )
)

OUTPUT_SAMPLE_RATE = 24_000
OUTPUT_BITS_PER_SAMPLE = 16
OUTPUT_CHANNELS = 1
WAV_FILENAME_PATTERN = "m{index}.wav"

FFMPEG_TIMEOUT_SECONDS = 900
FFPROBE_TIMEOUT_SECONDS = 120

TRACK_RE = re.compile(r"^\s*TRACK\s+(\d+)\s+AUDIO\s*$", re.IGNORECASE)
REM_RE = re.compile(r"^\s*REM\b", re.IGNORECASE)
REM_ID_RE = re.compile(
    r'^\s*REM\s+ID\s+(?:"(?P<quoted>[^"]*)"|(?P<plain>.+?))\s*$',
    re.IGNORECASE,
)
REM_TRIM_RE = re.compile(
    r'^\s*REM\s+TRIM\s+(?:"(?P<quoted>[^"]*)"|(?P<plain>.+?))\s*$',
    re.IGNORECASE,
)
DATABASE_ID_RE = re.compile(
    r"^(?P<work_id>[A-Za-z0-9][A-Za-z0-9._-]*)::m(?P<movement>[1-9]\d*)$"
)


@dataclass(slots=True)
class TrackJob:
    cue_file: Path
    track_number: int
    title: str
    source_audio: Path
    work_id: str
    movement_index: int
    start_seconds: float
    trim_end_seconds: float
    destination: Path
    end_seconds: float | None = None

    @property
    def duration_seconds(self) -> float:
        if self.end_seconds is None:
            raise ValueError(f"End time not set for {self.cue_file}")
        return (
            self.end_seconds
            - self.start_seconds
            - self.trim_end_seconds
        )


@dataclass(frozen=True, slots=True)
class AudioInfo:
    duration_seconds: float
    channels: int


def read_cue_text(cue_path: Path) -> str:
    """Read common CUE encodings without depending on the system locale."""
    data = cue_path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def directive_value(match: re.Match[str]) -> str:
    quoted = match.group("quoted")
    return (quoted if quoted is not None else match.group("plain")).strip()


def parse_cue_tracks(cue_path: Path) -> tuple[object, list[TrackJob]]:
    """Parse standard CUE data plus the custom ID/TRIM track directives."""
    text = read_cue_text(cue_path)
    current_track: int | None = None
    ids_by_track: dict[int, str] = {}
    trims_by_track: dict[int, float] = {}
    cue_lines_without_rem: list[str] = []

    for line in text.splitlines():
        track_match = TRACK_RE.match(line)
        if track_match:
            current_track = int(track_match.group(1))

        if REM_RE.match(line):
            if current_track is None:
                continue

            id_match = REM_ID_RE.match(line)
            if id_match:
                if current_track in ids_by_track:
                    raise ValueError(
                        f"Duplicate REM ID for track {current_track} "
                        f"in {cue_path}"
                    )
                ids_by_track[current_track] = directive_value(id_match)
                continue

            trim_match = REM_TRIM_RE.match(line)
            if trim_match:
                if current_track in trims_by_track:
                    raise ValueError(
                        f"Duplicate REM TRIM for track {current_track} "
                        f"in {cue_path}"
                    )
                raw_trim = directive_value(trim_match)
                try:
                    trim = float(raw_trim)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid REM TRIM {raw_trim!r} for track "
                        f"{current_track} in {cue_path}"
                    ) from exc
                if trim < 0:
                    raise ValueError(
                        f"Negative REM TRIM for track {current_track} "
                        f"in {cue_path}"
                    )
                trims_by_track[current_track] = trim
                continue

            # CueTools does not accept arbitrary REM keys. They are collected
            # above and omitted from the standard parser input.
            continue

        cue_lines_without_rem.append(line)

    try:
        album = loads("\n".join(cue_lines_without_rem))
    except Exception as exc:
        raise ValueError(f"Unable to parse CUE file {cue_path}: {exc}") from exc

    if not album.tracks:
        raise ValueError(f"No tracks found in {cue_path}")

    parsed_track_numbers = {track.track for track in album.tracks}
    extra_directive_tracks = (
        set(ids_by_track) | set(trims_by_track)
    ) - parsed_track_numbers
    if extra_directive_tracks:
        raise ValueError(
            f"Directives refer to unknown tracks "
            f"{sorted(extra_directive_tracks)} in {cue_path}"
        )

    relative_parts = cue_path.relative_to(INPUT_ROOT).parts
    if len(relative_parts) < 2:
        raise ValueError(
            f"CUE file must be inside an album directory under "
            f"{INPUT_ROOT}: {cue_path}"
        )
    album_name = relative_parts[0]

    jobs: list[TrackJob] = []
    for track in album.tracks:
        database_id = ids_by_track.get(track.track)
        if not database_id:
            raise ValueError(
                f"Missing REM ID for track {track.track} in {cue_path}"
            )

        id_match = DATABASE_ID_RE.fullmatch(database_id)
        if not id_match:
            raise ValueError(
                f"Invalid REM ID {database_id!r} for track "
                f"{track.track} in {cue_path}; expected "
                "'<work-id>::m<movement-number>'"
            )

        source_audio = track.file
        if not source_audio.is_absolute():
            source_audio = cue_path.parent / source_audio
        source_audio = source_audio.resolve()

        if not source_audio.is_file():
            raise FileNotFoundError(
                f"Audio file for track {track.track} not found: "
                f"{source_audio}"
            )

        movement_index = int(id_match.group("movement"))
        destination = (
            OUTPUT_ROOT
            / id_match.group("work_id")
            / album_name
            / WAV_FILENAME_PATTERN.format(index=movement_index)
        )
        jobs.append(
            TrackJob(
                cue_file=cue_path,
                track_number=track.track,
                title=track.title or "",
                source_audio=source_audio,
                work_id=id_match.group("work_id"),
                movement_index=movement_index,
                start_seconds=track.index01.seconds,
                trim_end_seconds=trims_by_track.get(track.track, 0.0),
                destination=destination,
            )
        )

    return album, jobs


def resolve_tool(configured_path: Path, executable_name: str) -> Path:
    if configured_path.is_file():
        return configured_path

    discovered = shutil.which(executable_name)
    if discovered:
        return Path(discovered)

    raise FileNotFoundError(
        f"{executable_name} not found at {configured_path} or on PATH"
    )


def probe_audio_info(ffprobe: Path, audio_path: Path) -> AudioInfo:
    command = [
        str(ffprobe),
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "format=duration:stream=duration,channels",
        "-of",
        "json",
        str(audio_path),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=FFPROBE_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for {audio_path}:\n{result.stderr}"
        )

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"ffprobe returned invalid JSON for {audio_path}"
        ) from exc

    streams = payload.get("streams") or []
    if not streams:
        raise ValueError(f"No audio stream found in {audio_path}")

    candidates: list[float] = []
    format_duration = payload.get("format", {}).get("duration")
    if format_duration not in (None, "N/A"):
        candidates.append(float(format_duration))
    for stream in streams:
        duration = stream.get("duration")
        if duration not in (None, "N/A"):
            candidates.append(float(duration))

    if not candidates:
        raise ValueError(f"Unable to determine duration for {audio_path}")

    return AudioInfo(
        duration_seconds=max(candidates),
        channels=int(streams[0]["channels"]),
    )


def schedule_track_ends(
    jobs: list[TrackJob],
    audio_info: dict[Path, AudioInfo],
) -> None:
    """Set each end to the next start in the same audio file, or file end."""
    jobs_by_audio: dict[Path, list[TrackJob]] = defaultdict(list)
    for job in jobs:
        jobs_by_audio[job.source_audio].append(job)

    for source_audio, audio_jobs in jobs_by_audio.items():
        audio_jobs.sort(key=lambda job: job.start_seconds)
        starts = [job.start_seconds for job in audio_jobs]
        if len(starts) != len(set(starts)):
            raise ValueError(
                f"Multiple tracks share the same start time in {source_audio}"
            )

        duration = audio_info[source_audio].duration_seconds
        for index, job in enumerate(audio_jobs):
            job.end_seconds = (
                audio_jobs[index + 1].start_seconds
                if index + 1 < len(audio_jobs)
                else duration
            )
            if job.start_seconds >= job.end_seconds:
                raise ValueError(
                    f"Track {job.track_number} starts at or after its end "
                    f"in {job.cue_file}"
                )
            if job.duration_seconds <= 0:
                raise ValueError(
                    f"REM TRIM leaves no audio for movement m"
                    f"{job.movement_index} in {job.cue_file}"
                )


def extract_track(
    ffmpeg: Path,
    job: TrackJob,
    channels: int,
) -> None:
    filters: list[str] = []
    if channels == 2:
        filters.append("pan=mono|c0=0.5*c0+0.5*c1")
    filters.append(f"aresample={OUTPUT_SAMPLE_RATE}")

    job.destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-ss",
        f"{job.start_seconds:.6f}",
        "-t",
        f"{job.duration_seconds:.6f}",
        "-i",
        str(job.source_audio),
        "-map",
        "0:a:0",
        "-vn",
        "-af",
        ",".join(filters),
        "-ar",
        str(OUTPUT_SAMPLE_RATE),
        "-ac",
        str(OUTPUT_CHANNELS),
        "-c:a",
        "pcm_s16le",
        "-map_metadata",
        "-1",
        "-y",
        str(job.destination),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=FFMPEG_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed for {job.cue_file} track "
            f"{job.track_number}:\n{result.stderr}"
        )


def discover_cue_files(input_root: Path) -> list[Path]:
    cue_files = sorted(
        (
            path
            for path in input_root.rglob("*")
            if path.is_file() and path.suffix.lower() == ".cue"
        ),
        key=lambda path: str(path.relative_to(input_root)).casefold(),
    )
    if not cue_files:
        raise FileNotFoundError(
            f"No .cue files found under {input_root}"
        )
    return cue_files


def prepare() -> None:
    if not INPUT_ROOT.is_dir():
        raise FileNotFoundError(f"Input directory not found: {INPUT_ROOT}")

    ffmpeg = resolve_tool(FFMPEG, "ffmpeg")
    ffprobe = resolve_tool(FFPROBE, "ffprobe")
    cue_files = discover_cue_files(INPUT_ROOT)

    all_jobs: list[TrackJob] = []
    destinations: dict[Path, TrackJob] = {}
    for cue_file in cue_files:
        _, jobs = parse_cue_tracks(cue_file)
        for job in jobs:
            previous = destinations.get(job.destination)
            if previous is not None:
                raise ValueError(
                    f"Output collision at {job.destination}: "
                    f"{previous.cue_file} track {previous.track_number} and "
                    f"{job.cue_file} track {job.track_number}"
                )
            destinations[job.destination] = job
            all_jobs.append(job)

    audio_paths = {job.source_audio for job in all_jobs}
    audio_info = {
        audio_path: probe_audio_info(ffprobe, audio_path)
        for audio_path in sorted(audio_paths, key=str)
    }
    schedule_track_ends(all_jobs, audio_info)

    for index, job in enumerate(all_jobs, start=1):
        print(
            f"[{index}/{len(all_jobs)}] {job.work_id}::m"
            f"{job.movement_index} {job.title}"
        )
        extract_track(
            ffmpeg,
            job,
            audio_info[job.source_audio].channels,
        )

    print(
        f"Done: {len(all_jobs)} WAV files from "
        f"{len(cue_files)} CUE files"
    )
    print(f"Output: {OUTPUT_ROOT}")


if __name__ == "__main__":
    try:
        prepare()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
