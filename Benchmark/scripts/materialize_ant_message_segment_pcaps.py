#!/usr/bin/env python3
"""Materialize ANT message-time pcap segments as a permanent dataset.

The output tree is intentionally ANT-shaped so existing Benchmark pcap
adapters can read it directly:

  segment_pcaps/<split>/<engine>/<primitive_label_group_label>/Aseg_<episode>_Sxxxxxx/network.pcap

The macro-group directory name is derived from the original
messages.jsonl record for the
corresponding message.  A segment index is written next to the pcap tree.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "Benchmark"
DEFAULT_ANT_ROOT = BENCHMARK / "data" / "ANT"
DEFAULT_SEGMENT_ROOT = DEFAULT_ANT_ROOT / "segment_pcaps"

DEFAULT_WORKERS = max(1, min(4, os.cpu_count() or 1))


@dataclass(frozen=True)
class SourceEpisode:
    split: str
    engine: str
    scenario: str
    episode_id: str
    pcap_path: Path
    log_path: Path


@dataclass(frozen=True)
class Segment:
    segment_id: str
    split: str
    engine: str
    original_scenario: str
    episode_id: str
    message_index: int | str
    message_id: str
    role: str
    semantic_label: str
    semantic_field: str
    segment_start: float
    segment_end: float
    original_pcap: str
    session_log: str
    packet_count: int = 0
    temp_pcap: str = ""


def log(message: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def rel(path: Path | str) -> str:
    candidate = Path(path)
    try:
        return str(candidate.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(candidate)


def safe_name(value: object) -> str:
    text = str(value)
    name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text)
    return name if name not in {"", ".", ".."} else "unknown"


def parse_time(value: str) -> float:
    text = str(value).strip()
    if not text:
        raise ValueError("empty timestamp")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text).timestamp()


def pcap_endian_and_resolution(header: bytes) -> tuple[str, float]:
    magic = header[:4]
    if magic == b"\xd4\xc3\xb2\xa1":
        return "<", 1_000_000.0
    if magic == b"\xa1\xb2\xc3\xd4":
        return ">", 1_000_000.0
    if magic == b"\x4d\x3c\xb2\xa1":
        return "<", 1_000_000_000.0
    if magic == b"\xa1\xb2\x3c\x4d":
        return ">", 1_000_000_000.0
    raise ValueError(f"unsupported classic pcap magic: {magic.hex()}")


def iter_pcap_records(path: Path):
    with path.open("rb") as handle:
        global_header = handle.read(24)
        if len(global_header) != 24:
            return
        endian, resolution = pcap_endian_and_resolution(global_header)
        unpack = struct.Struct(endian + "IIII").unpack
        frame_no = 0
        while True:
            record_offset = handle.tell()
            pkt_header = handle.read(16)
            if not pkt_header:
                break
            if len(pkt_header) != 16:
                break
            ts_sec, ts_frac, incl_len, orig_len = unpack(pkt_header)
            payload = handle.read(incl_len)
            if len(payload) != incl_len:
                break
            frame_no += 1
            timestamp = float(ts_sec) + float(ts_frac) / resolution
            yield frame_no, timestamp, record_offset, pkt_header, payload


def pcap_bounds(path: Path) -> tuple[float, float, int]:
    first = None
    last = None
    count = 0
    for _frame_no, timestamp, _offset, _hdr, _payload in iter_pcap_records(path):
        first = timestamp if first is None else min(first, timestamp)
        last = timestamp if last is None else max(last, timestamp)
        count += 1
    if first is None or last is None:
        return 0.0, 0.0, 0
    return first, last, count


def discover_episodes(ant_root: Path, splits: set[str], engine_globs: list[str], max_episodes: int | None) -> list[SourceEpisode]:
    import fnmatch

    episodes: list[SourceEpisode] = []
    for pcap in sorted(ant_root.glob("*/*/*/A*/network.pcap")):
        rel_parts = pcap.relative_to(ant_root).parts
        if len(rel_parts) != 5:
            continue
        split, engine, scenario, episode_id, _ = rel_parts
        if split not in splits:
            continue
        if engine_globs and not any(fnmatch.fnmatch(engine, pattern) for pattern in engine_globs):
            continue
        log_path = pcap.with_name("messages.jsonl")
        if not log_path.is_file():
            log_path = ant_root / "session_logs" / engine / f"{episode_id}.jsonl"
        if not log_path.exists():
            continue
        episodes.append(SourceEpisode(split, engine, scenario, episode_id, pcap, log_path))
        if max_episodes is not None and len(episodes) >= max_episodes:
            break
    return episodes


def choose_semantic(row: dict[str, Any], semantic_field: str, fallback_fields: list[str]) -> tuple[str, str]:
    for field in [semantic_field, *fallback_fields]:
        value = row.get(field)
        if value not in (None, ""):
            return str(value), field
    return "unknown", "unknown"


def load_segments_for_episode(
    ep: SourceEpisode,
    semantic_field: str,
    fallback_fields: list[str],
    include_prelude: bool,
) -> list[Segment]:
    rows: list[dict[str, Any]] = []
    with ep.log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("start_time"):
                item["_start_ts"] = parse_time(item["start_time"])
                rows.append(item)
    rows.sort(key=lambda item: (float(item["_start_ts"]), int(item.get("message_index", 0) or 0)))
    pcap_start, pcap_end, _packet_count = pcap_bounds(ep.pcap_path)
    if not rows or pcap_end <= 0:
        return []

    segments: list[Segment] = []
    if include_prelude and pcap_start < float(rows[0]["_start_ts"]):
        segments.append(
            Segment(
                segment_id=f"{ep.episode_id}_S000000",
                split=ep.split,
                engine=ep.engine,
                original_scenario=ep.scenario,
                episode_id=ep.episode_id,
                message_index="prelude",
                message_id="__prelude__",
                role="system",
                semantic_label="__prelude__",
                semantic_field="synthetic",
                segment_start=pcap_start,
                segment_end=float(rows[0]["_start_ts"]),
                original_pcap=rel(ep.pcap_path),
                session_log=rel(ep.log_path),
            )
        )

    for index, row in enumerate(rows, start=1):
        start = max(float(row["_start_ts"]), pcap_start)
        if index < len(rows):
            end = min(float(rows[index]["_start_ts"]), pcap_end)
        else:
            # Preserve the original paper boundary. At Unix epoch scale the
            # increment can round away, excluding packets at pcap_end.
            end = pcap_end + 1e-9
        if end <= start:
            continue
        semantic, source_field = choose_semantic(row, semantic_field, fallback_fields)
        segments.append(
            Segment(
                segment_id=f"{ep.episode_id}_S{index:06d}",
                split=ep.split,
                engine=ep.engine,
                original_scenario=ep.scenario,
                episode_id=ep.episode_id,
                message_index=row.get("message_index", index),
                message_id=str(row.get("message_id", "")),
                role=str(row.get("role", "")),
                semantic_label=semantic,
                semantic_field=source_field,
                segment_start=start,
                segment_end=end,
                original_pcap=rel(ep.pcap_path),
                session_log=rel(ep.log_path),
            )
        )
    return segments


def build_segments(
    episodes: Iterable[SourceEpisode],
    semantic_field: str,
    fallback_fields: list[str],
    include_prelude: bool,
    max_segments: int | None,
    workers: int,
) -> list[Segment]:
    segments: list[Segment] = []
    episode_list = list(episodes)
    total = len(episode_list)
    worker_count = max(1, min(workers, total or 1))
    log(f"building message-time segments with {worker_count} worker(s) across {total} episode(s)")
    if worker_count == 1:
        for index, ep in enumerate(episode_list, start=1):
            if index == 1 or index % 25 == 0 or index == total:
                log(f"building segments {index}/{total}: {ep.split}/{ep.engine}/{ep.scenario}/{ep.episode_id}")
            segments.extend(load_segments_for_episode(ep, semantic_field, fallback_fields, include_prelude))
            if max_segments is not None and len(segments) >= max_segments:
                log(f"reached --max-segments={max_segments}; stopping segment discovery")
                return segments[:max_segments]
        return segments

    results: dict[int, list[Segment]] = {}
    with ProcessPoolExecutor(max_workers=worker_count) as pool:
        futures = {
            pool.submit(load_segments_for_episode, ep, semantic_field, fallback_fields, include_prelude): (index, ep)
            for index, ep in enumerate(episode_list, start=1)
        }
        for done, future in enumerate(as_completed(futures), start=1):
            index, ep = futures[future]
            results[index] = future.result()
            if done == 1 or done % 25 == 0 or done == total:
                log(
                    f"built segments for episode {done}/{total}: "
                    f"{ep.split}/{ep.engine}/{ep.scenario}/{ep.episode_id} -> {len(results[index])} segments"
                )
    for index in range(1, total + 1):
        segments.extend(results.get(index, []))
        if max_segments is not None and len(segments) >= max_segments:
            log(f"reached --max-segments={max_segments}; stopping segment discovery")
            return segments[:max_segments]
    return segments


def materialize_one_pcap(job: tuple[str, list[dict[str, Any]], str, bool]) -> dict[str, Any]:
    pcap_path_str, segment_rows, temp_root_str, sort_packets = job
    pcap_path = Path(pcap_path_str)
    temp_root = Path(temp_root_str)
    pcap_segments = sorted((Segment(**row) for row in segment_rows), key=lambda item: item.segment_start)
    buckets: dict[str, list[tuple[float, int, bytes, bytes]]] = {segment.segment_id: [] for segment in pcap_segments}
    with pcap_path.open("rb") as handle:
        global_header = handle.read(24)
    for frame_no, timestamp, _offset, pkt_header, payload in iter_pcap_records(pcap_path):
        for segment in pcap_segments:
            if segment.segment_start <= timestamp < segment.segment_end:
                buckets[segment.segment_id].append((timestamp, frame_no, pkt_header, payload))
                break

    rows: list[dict[str, Any]] = []
    nonempty = 0
    packet_count = 0
    for segment in pcap_segments:
        packets = buckets[segment.segment_id]
        if not packets:
            rows.append(asdict(segment))
            continue
        if sort_packets:
            packets.sort(key=lambda item: (item[0], item[1]))
        scenario_dir = safe_name(segment.semantic_label)
        # Existing ANT discovery requires the episode directory to start with "A".
        segment_episode_id = safe_name(f"Aseg_{segment.segment_id}")
        out_pcap = temp_root / segment.split / safe_name(segment.engine) / scenario_dir / segment_episode_id / "network.pcap"
        out_pcap.parent.mkdir(parents=True, exist_ok=True)
        with out_pcap.open("wb") as out:
            out.write(global_header)
            for _ts, _frame_no, pkt_header, payload in packets:
                out.write(pkt_header)
                out.write(payload)
        rows.append(
            {
                **asdict(segment),
                "packet_count": len(packets),
                "temp_pcap": rel(out_pcap),
            }
        )
        nonempty += 1
        packet_count += len(packets)

    return {
        "pcap": rel(pcap_path),
        "segments": len(pcap_segments),
        "nonempty": nonempty,
        "packets": packet_count,
        "rows": rows,
    }


def materialize_segment_root(segments: list[Segment], temp_root: Path, sort_packets: bool, workers: int) -> list[Segment]:
    temp_root.mkdir(parents=True, exist_ok=False)

    by_pcap: dict[Path, list[Segment]] = {}
    for segment in segments:
        by_pcap.setdefault(ROOT / segment.original_pcap, []).append(segment)

    # ``segment_id`` is only unique within an episode.  A materialization
    # result must therefore be keyed by its source identity as well; using
    # the bare id silently overwrites segments from other episodes/pcaps.
    def segment_key(segment: Segment) -> tuple[str, str, str, str]:
        return (segment.split, segment.engine, segment.original_pcap, segment.segment_id)

    updated: dict[tuple[str, str, str, str], Segment] = {}
    total_pcaps = len(by_pcap)

    jobs = [
        (str(pcap_path), [asdict(segment) for segment in pcap_segments], str(temp_root), sort_packets)
        for pcap_path, pcap_segments in by_pcap.items()
    ]
    worker_count = max(1, min(workers, total_pcaps or 1))
    log(f"materializing segment pcaps with {worker_count} worker(s) across {total_pcaps} source pcap(s)")

    def record_result(done: int, result: dict[str, Any]) -> None:
        for row in result["rows"]:
            segment = Segment(**row)
            key = segment_key(segment)
            if key in updated:
                raise ValueError(f"Duplicate materialization key: {key}")
            updated[key] = segment
        if done == 1 or done % 25 == 0 or done == total_pcaps:
            log(
                "materialized source pcap "
                f"{done}/{total_pcaps}: {result['pcap']} -> "
                f"{result['nonempty']}/{result['segments']} nonempty segments, {result['packets']} packets"
            )

    if worker_count == 1:
        for done, job in enumerate(jobs, start=1):
            record_result(done, materialize_one_pcap(job))
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            futures = [pool.submit(materialize_one_pcap, job) for job in jobs]
            for done, future in enumerate(as_completed(futures), start=1):
                record_result(done, future.result())
    return [updated.get(segment_key(segment), segment) for segment in segments]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def segment_rows(segments: list[Segment]) -> list[dict[str, Any]]:
    rows = []
    for item in segments:
        row = asdict(item)
        if row.get("temp_pcap"):
            row["segment_pcap"] = row["temp_pcap"]
        row.pop("temp_pcap", None)
        rows.append(row)
    return rows


def write_index(segment_root: Path, segments: list[Segment]) -> None:
    rows = segment_rows(segments)
    write_jsonl(segment_root / "segments.jsonl", rows)
    fieldnames = list(rows[0].keys()) if rows else ["segment_id"]
    with (segment_root / "segments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ant-root", type=Path, default=DEFAULT_ANT_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_SEGMENT_ROOT)
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--engines", default="*cc_*", help="Comma-separated fnmatch patterns")
    parser.add_argument("--semantic-field", default="primitive_label_group_label")
    parser.add_argument(
        "--semantic-fallback-fields",
        default="normalized_attack_primitive,attack_primitive,primitive_zh,role",
    )
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-segments", type=int, default=None)
    parser.add_argument("--include-prelude", action="store_true", default=True)
    parser.add_argument("--no-include-prelude", action="store_false", dest="include_prelude")
    parser.add_argument("--no-sort-packets", action="store_true")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    manifest_path = args.out_root / "manifest.json"
    if args.out_root.exists():
        raise SystemExit("Choose a new --out-root; existing outputs are never overwritten.")

    splits = {item for item in args.splits.split(",") if item}
    engines = [item for item in args.engines.split(",") if item]
    fallback_fields = [item for item in args.semantic_fallback_fields.split(",") if item]

    log(f"discovering source episodes under {rel(args.ant_root)}")
    episodes = discover_episodes(args.ant_root, splits, engines, args.max_episodes)
    log(f"discovered {len(episodes)} source episodes with session logs")
    if not episodes:
        raise SystemExit("No matching PCAP/message pairs. Check --ant-root, --splits and --engines.")
    segments = build_segments(
        episodes,
        args.semantic_field,
        fallback_fields,
        args.include_prelude,
        args.max_segments,
        workers=args.workers,
    )
    log(f"built {len(segments)} message windows; writing permanent segment pcaps")
    segments = materialize_segment_root(
        segments,
        args.out_root,
        sort_packets=not args.no_sort_packets,
        workers=args.workers,
    )
    nonempty = sum(1 for item in segments if item.packet_count > 0)
    write_index(args.out_root, segments)

    manifest = {
        "status": "completed",
        "ant_root": rel(args.ant_root),
        "out_root": rel(args.out_root),
        "splits": sorted(splits),
        "engines": engines,
        "semantic_field": args.semantic_field,
        "semantic_fallback_fields": fallback_fields,
        "episodes_with_logs": len(episodes),
        "segments": len(segments),
        "nonempty_segments": nonempty,
        "segments_jsonl": rel(args.out_root / "segments.jsonl"),
        "segments_csv": rel(args.out_root / "segments.csv"),
        "pcap_layout": "<split>/<engine>/<semantic_label>/Aseg_<episode>_Sxxxxxx/network.pcap",
        "label_source": f"episode message annotations: {args.semantic_field}",
        "packet_order": "timestamp_frame_no" if not args.no_sort_packets else "original_pcap_record_order",
        "workers": args.workers,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"wrote segment index and manifest under {rel(args.out_root)}")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
