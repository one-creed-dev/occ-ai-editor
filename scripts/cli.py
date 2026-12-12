"""Command-line interface for running Stage 1 & Stage 2 ingestion and shortlisting."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from core.config import get_settings
from pipeline.stage1_song_library import SongLibraryService
from pipeline.stage2_footage_catalog import FootageCatalogService

app = typer.Typer(
    name="occ-editor",
    help="One Creed Collective (OCC) AI Video Editor CLI (v0.1 — Stages 1 & 2)",
    no_args_is_help=True,
)
console = Console()


@app.command("ingest-song")
def ingest_song(
    audio_path: Annotated[
        Path, typer.Argument(exists=True, help="Path to master .wav/.mp3 audio")
    ],
    title: Annotated[str, typer.Option("--title", "-t", help="Track title")],
    artist: Annotated[str, typer.Option("--artist", help="Artist name")] = "Tex",
    version: Annotated[str, typer.Option("--version", help="Master version label")] = "v1",
    lyrics: Annotated[
        Path | None, typer.Option("--lyrics", "-l", help="Optional lyric sheet .txt")
    ] = None,
    mood: Annotated[
        list[str] | None, typer.Option("--mood", "-m", help="Mood tags (repeatable)")
    ] = None,
    reel: Annotated[
        list[str] | None,
        typer.Option(
            "--reel",
            "-r",
            help="Named reel window as 'label=spec', e.g. 'reel_1=00:34-01:07' or 'hook=Hook 1'",
        ),
    ] = None,
    storage_mode: Annotated[
        str | None, typer.Option("--storage-mode", help="local or gcs")
    ] = None,
) -> None:
    """Stage 1: Ingest master audio track, extract tempo/lyrics, and save song_manifest.json."""
    overrides = {"storage_mode": storage_mode} if storage_mode else {}
    settings = get_settings(**overrides)
    service = SongLibraryService(settings)

    reel_windows: dict[str, str] = {}
    for entry in reel or []:
        if "=" not in entry:
            raise typer.BadParameter(f"Invalid --reel '{entry}'. Expected 'label=spec'.")
        label, spec = entry.split("=", 1)
        reel_windows[label.strip()] = spec.strip()

    manifest = service.ingest_song(
        audio_path=audio_path,
        title=title,
        artist=artist,
        version=version,
        lyric_sheet_path=lyrics,
        mood_tags=mood or [],
        reel_windows=reel_windows,
    )

    console.print(f"[bold green]Ingested song:[/bold green] {manifest.song_id} ({manifest.title})")
    console.print(
        f"  Duration: {manifest.audio.duration_ms / 1000:.2f}s | BPM: {manifest.audio.bpm:.1f} | "
        f"Lines: {len(manifest.lines)} | Sections: {len(manifest.sections)} | "
        f"Status: {manifest.transcription_status} ({manifest.transcription_engine})"
    )
    for w in manifest.reel_windows:
        console.print(
            f"  Reel Window [cyan]{w.label}[/cyan]: {w.start_ms}ms–{w.end_ms}ms ({w.source_spec})"
        )


@app.command("add-reel-window")
def add_reel_window(
    song_id: Annotated[str, typer.Argument(help="Stage 1 song_id")],
    label: Annotated[str, typer.Option("--label", help="Window label, e.g. reel_1")],
    spec: Annotated[
        str, typer.Option("--spec", help="e.g. '00:34-01:07', 'Hook 1', 'line:4-12'")
    ],
    notes: Annotated[str, typer.Option("--notes", help="Optional notes")] = "",
    storage_mode: Annotated[
        str | None, typer.Option("--storage-mode", help="local or gcs")
    ] = None,
) -> None:
    """Attach a named custom reel window to an existing SongManifest."""
    overrides = {"storage_mode": storage_mode} if storage_mode else {}
    service = SongLibraryService(get_settings(**overrides))
    manifest = service.add_reel_window(song_id, label=label, spec=spec, notes=notes)
    win = next(w for w in manifest.reel_windows if w.label == label)
    console.print(
        f"[bold green]Saved reel window[/bold green] '{win.label}' on {song_id}: "
        f"{win.start_ms}ms–{win.end_ms}ms"
    )


@app.command("verify-lyrics")
def verify_lyrics(
    song_id: Annotated[str, typer.Argument(help="Stage 1 song_id")],
    lyrics: Annotated[
        Path, typer.Option("--lyrics", "-l", exists=True, help="Corrected lyric sheet .txt")
    ],
    storage_mode: Annotated[
        str | None, typer.Option("--storage-mode", help="local or gcs")
    ] = None,
) -> None:
    """Apply verified lyrics to a song manifest and log corrections for OCC Brain."""
    overrides = {"storage_mode": storage_mode} if storage_mode else {}
    service = SongLibraryService(get_settings(**overrides))
    text = lyrics.read_text(encoding="utf-8")
    manifest = service.verify_lyrics(song_id, full_lyric_sheet=text)
    console.print(
        f"[bold green]Verified lyrics[/bold green] for {song_id} "
        f"({len(manifest.lines)} lines, {len(manifest.lyric_corrections)} corrections logged)."
    )


@app.command("ingest-footage")
def ingest_footage(
    path: Annotated[Path, typer.Argument(exists=True, help="Raw video file or shoot directory")],
    shoot_id: Annotated[
        str, typer.Option("--shoot-id", "-s", help="Shoot identifier, e.g. shoot_2026_12")
    ],
    song_id: Annotated[
        list[str] | None,
        typer.Option("--song-id", help="Restrict audio sync matching to specific song_id(s)"),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Skip Vertex AI Gemini calls and use local signal heuristics"),
    ] = False,
    storage_mode: Annotated[
        str | None, typer.Option("--storage-mode", help="local or gcs")
    ] = None,
) -> None:
    """Stage 2: Ingest raw video clip(s), auto-sync to Stage 1 songs, tag, and index."""
    overrides: dict[str, object] = {}
    if storage_mode:
        overrides["storage_mode"] = storage_mode
    if offline:
        overrides["offline_no_llm"] = True
    settings = get_settings(**overrides)
    service = FootageCatalogService(settings)

    candidate_ids = song_id or None
    if path.is_dir():
        items = service.ingest_shoot_directory(
            shoot_dir=path,
            shoot_id=shoot_id,
            candidate_song_ids=candidate_ids,
        )
    else:
        items = [
            service.ingest_clip(
                video_path=path,
                shoot_id=shoot_id,
                candidate_song_ids=candidate_ids,
            )
        ]

    table = Table(title=f"Stage 2 Footage Catalogue — {shoot_id}")
    table.add_column("Clip ID")
    table.add_column("Class")
    table.add_column("Song / Sync Offset")
    table.add_column("Green Screen")
    table.add_column("Delivery / Energy")

    for item in items:
        sync_col = (
            f"{item.sync.song_title} ({item.sync.sync_offset_ms}ms, conf={item.sync.confidence:.2f})"
            if item.sync.matched
            else "No song match"
        )
        gs_col = (
            f"YES (keyable={item.green_screen.keyable}, unif={item.green_screen.lighting_uniformity_score:.2f})"
            if item.green_screen.is_green_screen
            else "No"
        )
        table.add_row(
            item.clip_id,
            item.classification,
            sync_col,
            gs_col,
            f"{item.overall_delivery_score:.1f} / {item.overall_energy_score:.1f}",
        )
    console.print(table)


@app.command("shortlist")
def shortlist_takes(
    song_id: Annotated[str, typer.Argument(help="Stage 1 song_id")],
    passage: Annotated[
        str,
        typer.Option("--passage", "-p", help="Reel window label, section name, or 'MM:SS-MM:SS'"),
    ],
    shoot_id: Annotated[
        str | None, typer.Option("--shoot-id", help="Optional shoot filter")
    ] = None,
    storage_mode: Annotated[
        str | None, typer.Option("--storage-mode", help="local or gcs")
    ] = None,
) -> None:
    """Rank & shortlist takes for a song passage using 'when would we reach for this?' filtering."""
    overrides = {"storage_mode": storage_mode} if storage_mode else {}
    service = FootageCatalogService(get_settings(**overrides))
    sl = service.shortlist_passage(song_id=song_id, passage_spec=passage, shoot_id=shoot_id)

    table = Table(title=f"Passage Shortlist — {sl.passage_label} ({sl.start_ms}–{sl.end_ms}ms)")
    table.add_column("Rank")
    table.add_column("Clip")
    table.add_column("Status")
    table.add_column("Score")
    table.add_column("Cov%")
    table.add_column("Rationale")

    for entry in sl.ranked_takes:
        table.add_row(
            str(entry.rank),
            entry.filename,
            entry.status,
            f"{entry.composite_score:.2f}",
            f"{entry.covered_ratio * 100:.0f}%",
            entry.reach_for_rationale,
        )
    console.print(table)


if __name__ == "__main__":
    app()
