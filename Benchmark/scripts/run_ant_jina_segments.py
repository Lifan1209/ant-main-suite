#!/usr/bin/env python3
"""Train and report all supported WF classifiers using a frozen segment label index."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEGMENTS = ROOT / "outputs/segment_pcaps"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "Benchmark"))
MODELS = ["DF", "AWF", "TikTok", "VarCNN", "ARES", "NetCLR", "TMWF", "BAPM"]
EMBEDDINGS = {
    "DF": "classifier.9",
    "AWF": "classifier.1",
    "TikTok": "classifier.9",
    "VarCNN": "classifier.4",
    "NetCLR": "fc",
    "ARES": "mlp",
    "TMWF": "fc",
    "BAPM": "fc.0",
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(out, segments):
    """Build the original TCP traces and freeze each trace's segment identity."""
    from ant_pcap_native import AntEpisode, AntLabels
    from run_ant_wf_scenario_smoke import write_raw_npz

    raw_dir = out / "wflib_raw"
    label_dir = out / "labels"
    splits = ("train", "val", "test")
    if out.exists():
        raise FileExistsError(
            "Use a new --out-dir for preparation; use worker or launch to train on an existing preparation."
        )
    hashes = {n: digest(segments / n) for n in ("segments.jsonl", "segments.csv", "manifest.json")}
    rows = [json.loads(line) for line in (segments / "segments.jsonl").read_text().splitlines()]
    with (segments / "segments.csv").open(newline="") as source:
        csv_rows = list(csv.DictReader(source))
    manifest = json.loads((segments / "manifest.json").read_text())
    assert len(rows) == len(csv_rows) == manifest["segments"]
    seen = set()
    source_by_path = {}
    for row, other in zip(rows, csv_rows):
        for k, v in row.items():
            if isinstance(v, (int, float)):
                assert float(other[k]) == v, (k, v, other[k])
            else:
                assert other[k] == str(v), (k, v, other[k])
        key = (row["split"], row["engine"], row["original_pcap"], row["segment_id"])
        assert key not in seen, key
        seen.add(key)
        if row.get("segment_pcap"):
            path = (ROOT / row["segment_pcap"]).resolve()
            if path.relative_to(segments).parts[:2] != (row["split"], row["engine"]):
                raise ValueError(f"Segment path and source split/engine disagree: {path}")
            assert path.is_file(), path
            source_by_path[str(path)] = row
        else:
            assert int(row["packet_count"]) == 0
    files = sorted(segments.glob("*/*/*/A*/network.pcap"))
    assert {str(p) for p in files} == set(source_by_path)
    assert len(files) == manifest["nonempty_segments"]
    real = [r for r in rows if r["semantic_field"] != "synthetic"]
    if any(r["semantic_field"] != "primitive_label_group_label" for r in real):
        raise ValueError("Use primitive_label_group_label for all annotated segments.")
    names = sorted({r["semantic_label"] for r in real})
    if len(names) != 47:
        raise ValueError(
            f"Expected all 47 primitive classes, found {len(names)}. Run the splitter on the full dataset first."
        )
    if {r["split"] for r in rows} != set(splits):
        raise ValueError("All three splits are required: train, val, test.")
    out.mkdir(parents=True, exist_ok=False)
    raw_dir.mkdir()
    label_dir.mkdir()
    l2i = {n: i for i, n in enumerate(names)}
    dump(
        label_dir / "label_mapping.json",
        {"label_to_id": l2i, "id_to_label": {str(v): k for k, v in l2i.items()}},
    )

    # The published WF runner uses the same first-source direction and signed
    # relative timestamps as the original WFlib episode adapter. Treat each
    # segment as one trace. Keep the emitted source order, not just its labels.
    selected = {split: [] for split in splits}
    for path in files:
        row = source_by_path[str(path)]
        label = row["semantic_label"]
        engine = row["engine"]
        selected[row["split"]].append(
            AntEpisode(
                row["split"],
                engine,
                row["original_scenario"],
                row["segment_id"],
                path.parent,
                path,
                AntLabels(engine, "", "", label, "", ""),
            )
        )
    adapter = write_raw_npz(selected, raw_dir, 30720, {6}, "Scenario")
    raw_labels = json.loads((raw_dir / "label_mapping.json").read_text())["label_to_id"]
    stats = {}
    rng = np.random.default_rng(42)
    for split in splits:
        sources = adapter["splits"][split]["sources"]
        valid = [source_by_path[s["pcap"]] for s in sources]
        with np.load(raw_dir / f"{split}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["y"], [raw_labels[r["semantic_label"]] for r in valid])
        chosen = [(i, r) for i, r in enumerate(valid) if r["semantic_field"] != "synthetic"]
        if not chosen:
            raise ValueError(f"No usable primitive TCP traces for {split}")
        indices = np.asarray([i for i, r in chosen], dtype=np.int64)
        y = np.asarray([l2i[r["semantic_label"]] for i, r in chosen], dtype=np.int64)
        np.save(label_dir / f"{split}_indices.npy", indices)
        np.save(label_dir / f"{split}_labels.npy", y)
        (label_dir / f"{split}_rows.jsonl").write_text(
            "".join(
                json.dumps(dict(r, input_row=j, raw_input_row=i, label_id=int(y[j])), ensure_ascii=False)
                + "\n"
                for j, (i, r) in enumerate(chosen)
            )
        )
        stats[split] = {
            "indexed": sum(r["split"] == split for r in rows),
            "samples": len(y),
            "raw_tcp_samples": len(valid),
            "empty_segments": sum(r["split"] == split and not r.get("segment_pcap") for r in rows),
            "no_usable_tcp": len(selected[split]) - len(valid),
            "synthetic_removed": len(valid) - len(y),
            "counts": dict(Counter(names[int(i)] for i in y)),
        }
        if split == "train":
            train_idx = list(range(len(y)))
            for c in np.unique(y):
                base = np.flatnonzero(y == c)
                if len(base) < 200:
                    train_idx.extend(rng.choice(base, 200 - len(base), replace=True).tolist())
            np.save(label_dir / "train_resample_indices.npy", np.asarray(train_idx, dtype=np.int64))
            stats[split]["resampled_samples"] = len(train_idx)
    assert hashes == {n: digest(segments / n) for n in hashes}, "Source index changed during preparation"
    for name in hashes:
        shutil.copy2(segments / name, out / f"source_{name}")
    shutil.copy2(
        ROOT / "Benchmark/all_default_configs/2024_CCS_WFlib_Early_Stage_WF.json",
        out / "hyperparameters.json",
    )
    dump(
        out / "audit.json",
        {
            "label_source": str(segments / "segments.jsonl"),
            "label_field": "primitive_label_group_label",
            "num_classes": 47,
            "source_hashes": hashes,
            "splits": stats,
            "protocols": "tcp",
            "synthetic_policy": "exclude __prelude__",
            "train_upsampling_minimum": 200,
            "seed": 42,
            "models": MODELS,
        },
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


def worker(out, name, device, epochs):
    import torch
    from run_ant_wf_scenario_smoke import build_model_specs, set_seed, train_one_model

    if not (out / "audit.json").is_file():
        raise ValueError("Run prepare first.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select --device cpu explicitly for a CPU run.")
    torch.set_num_threads(4)
    set_seed(42)
    run = out / "runs" / f"WFlib-{name}"
    run.mkdir(parents=True, exist_ok=False)
    labels = out / "labels"
    args = SimpleNamespace(
        device=device,
        require_cuda=device.startswith("cuda"),
        feature_workers=4,
        learning_rate=None,
        batch_size=None,
        epochs=epochs,
        optimizer=None,
        row_indices_dir=labels,
        row_labels_dir=labels,
        output_label_mapping=labels / "label_mapping.json",
        train_resample_indices=labels / "train_resample_indices.npy",
        epoch_metrics_path=run / "training_progress.json",
        embedding_layer=EMBEDDINGS.get(name),
    )
    dump(run / "status.json", {"status": "running", "model": name, "device": device})
    try:
        result = train_one_model(
            build_model_specs(out / "hyperparameters.json")[name], out / "wflib_raw", run, 47, args
        )
        if args.embedding_layer:
            shutil.copy2(labels / "test_rows.jsonl", run / "test_embedding_rows.jsonl")
            meta = json.loads((run / "test_embeddings_meta.json").read_text())
            meta["checkpoint_sha256"] = digest(run / "checkpoint-best.pt")
            dump(run / "test_embeddings_meta.json", meta)
        dump(run / "status.json", result)
    except Exception as exc:
        dump(run / "status.json", {"status": "failed", "error": repr(exc), "model": name})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "worker", "launch", "report"])
    parser.add_argument(
        "--segments",
        type=Path,
        default=DEFAULT_SEGMENTS,
        help="Output of materialize_ant_message_segment_pcaps.py",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--model", choices=MODELS, help="Single model for worker; launch runs all eight in sequence"
    )
    parser.add_argument("--device", default="cuda:0", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--epochs", type=int, help="Override training budget for a smoke test")
    args = parser.parse_args()
    if (args.command == "worker") != bool(args.model):
        parser.error("--model is required for worker only")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    out = args.out_dir.resolve()
    if args.command == "prepare" or (args.command == "launch" and not out.exists()):
        prepare(out, args.segments.resolve())
    if args.command == "worker":
        worker(out, args.model, args.device, args.epochs)
    if args.command == "launch":
        for name in MODELS:
            if not (out / "runs" / f"WFlib-{name}" / "evaluation_metrics.json").is_file():
                worker(out, name, args.device, args.epochs)
    if args.command in ("launch", "report"):
        from report_ant_jina_segments import report

        report(out)


if __name__ == "__main__":
    main()
