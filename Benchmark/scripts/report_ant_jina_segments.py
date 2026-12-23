#!/usr/bin/env python3
"""Publish only the current, audited segment-index experiment; never mix older runs."""

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

STEM = "13_primitive_macro_group_jina"
BASELINES = ["DF", "AWF", "TikTok", "VarCNN", "NetCLR", "TMWF", "ARES", "BAPM"]


def table(results, lines, columns, rows, suffix):
    lines.extend(
        ["", "| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    )
    for row in rows:
        values = [row.get(c, "") for c in columns]
        lines.append(
            "| "
            + " | ".join(
                f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v).replace("|", "/")
                for v in values
            )
            + " |"
        )
    path = results / "data" / f"{STEM}_{suffix}.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines.extend(["", f"完整表：[{path.name}](data/{path.name})"])


def report(out):
    results = out / "results"
    results.mkdir(exist_ok=True)
    audit = json.loads((out / "audit.json").read_text())
    labels = json.loads((out / "labels/label_mapping.json").read_text())["id_to_label"]
    rows = [json.loads(line) for line in (out / "labels/test_rows.jsonl").read_text().splitlines()]
    truth = np.array([r["label_id"] for r in rows])
    scenarios = np.array([r["original_scenario"] for r in rows])
    engines = np.array([r["engine"] for r in rows])
    names = sorted(set(engines.tolist()))
    overall = []
    per_class = []
    per_scenario = []
    confusions = []
    agents = []
    matrices = {}
    for b in BASELINES:
        run = out / "runs" / f"WFlib-{b}"
        path = run / "evaluation_metrics.json"
        source = ""
        if not path.exists():
            continue
        metric = json.loads(path.read_text())
        soft = np.load(run / "soft_predictions.npy", allow_pickle=False)
        if soft.shape != (len(truth), len(labels)) or not np.isfinite(soft).all():
            raise ValueError(f"Invalid prediction shape or values for {b}")
        pred = soft.argmax(1)
        saved = np.loadtxt(run / "test_labels.txt", dtype=int, ndmin=1)
        np.testing.assert_array_equal(saved, truth)
        assert len(pred) == len(truth) == metric["evaluated_sample_count"]
        assert abs(float(np.mean(pred == truth)) - metric["accuracy"]) < 1e-10
        source = str(path.relative_to(out))
        overall.append(
            dict(
                baseline=b,
                original_level="episode",
                grain="message segment",
                aggregation="direct",
                samples=len(truth),
                source=source,
                **{k: metric[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")},
            )
        )
        cm = np.zeros((len(labels), len(labels)), dtype=int)
        np.add.at(cm, (truth, pred), 1)
        matrices[b] = cm
        for i in range(len(labels)):
            support = int(cm[i].sum())
            per_class.append(
                dict(
                    baseline=b,
                    label=labels[str(i)],
                    support=support,
                    recall=float(cm[i, i] / support) if support else "",
                )
            )
        for s in sorted(set(scenarios.tolist())):
            mask = scenarios == s
            per_scenario.append(
                dict(
                    baseline=b,
                    scenario=s,
                    samples=int(mask.sum()),
                    accuracy=float(np.mean(pred[mask] == truth[mask])),
                )
            )
        pairs = Counter((int(t), int(q)) for t, q in zip(truth, pred) if t != q)
        for (t, q), count in pairs.most_common(8):
            confusions.append(
                dict(
                    baseline=b,
                    true=labels[str(t)],
                    predicted=labels[str(q)],
                    count=count,
                    share_of_true=count / int(cm[t].sum()),
                )
            )
        ar = dict(baseline=b, source=source)
        for engine in names:
            mask = engines == engine
            ar[f"{engine} Accuracy"] = float(np.mean(pred[mask] == truth[mask]))
        agents.append(ar)
    if not matrices:
        raise ValueError("No completed WF models in the specified run directory.")
    lines = [
        "# Jina Primitive Macro Group 识别",
        "",
        f"> 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}。仅记录本轮重跑结果，旧结果不沿用。",
        "",
        f"标签以本轮快照 `segments.jsonl` 的 `semantic_label` 为准（`semantic_field=primitive_label_group_label`），共 {len(labels)} 个真实类别；排除 synthetic `__prelude__`。",
        "",
        f"训练/验证/测试有效样本：{audit['splits']['train']['samples']}/{audit['splits']['val']['samples']}/{audit['splits']['test']['samples']}。仅训练集稀有类上采样至至少 200 条；上采样后 {audit['splits']['train']['resampled_samples']} 条。每 epoch 在验证集评估并保留 best checkpoint；测试集仅用于最终评测。",
        "",
        "协议策略仍为 `tcp`，不是标签缺失过滤。WF 使用原生方向/时间特征转换，不替换为统计特征。原始模型为 episode/trace 级，本实验输入单个 message segment。",
        "",
        "输入清单哈希、协议过滤与样本索引见 `audit.json`、`labels/*_rows.jsonl`。",
        "",
        "## 汇总指标",
    ]
    table(
        results,
        lines,
        [
            "baseline",
            "original_level",
            "grain",
            "aggregation",
            "samples",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "weighted_f1",
            "source",
        ],
        overall,
        "overall",
    )
    figure_root = results / "figures"
    figure_root.mkdir(exist_ok=True)
    if matrices:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ready = [r for r in overall if "accuracy" in r]
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(ready))
        ax.bar(x - 0.18, [r["accuracy"] for r in ready], 0.36, label="Accuracy", color="#287d9b")
        ax.bar(x + 0.18, [r["macro_f1"] for r in ready], 0.36, label="Macro-F1", color="#c76852")
        ax.set_xticks(x, [r["baseline"] for r in ready])
        ax.set_ylim(0, 1)
        ax.legend()
        ax.set_ylabel("Score")
        fig.tight_layout()
        fig.savefig(figure_root / f"{STEM}_overall.png", dpi=180)
        plt.close(fig)
        lines.extend(["", f"![Jina 总体指标](figures/{STEM}_overall.png)"])
    lines.extend(
        [
            "",
            "## 各 Scenario 下的 Macro Group 准确率",
            "",
            "各单元格仅在对应原始 Scenario 的测试 segment 上计算，直接分类，不作 flow 聚合。",
        ]
    )
    table(
        results,
        lines,
        ["baseline", "scenario", "samples", "accuracy"],
        per_scenario,
        "scenario_accuracy",
    )
    if matrices:
        ss = sorted(set(scenarios.tolist()))
        bs = list(matrices)
        grid = np.array(
            [
                [
                    next(
                        r["accuracy"] for r in per_scenario if r["baseline"] == b and r["scenario"] == s
                    )
                    for s in ss
                ]
                for b in bs
            ]
        )
        fig, ax = plt.subplots(figsize=(12, 5))
        im = ax.imshow(grid, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        ax.set_yticks(range(len(bs)), bs)
        ax.set_xticks(range(len(ss)), ss, rotation=25, ha="right")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(figure_root / f"{STEM}_scenario_accuracy.png", dpi=180)
        plt.close(fig)
        lines.extend(["", f"![Jina Scenario 准确率](figures/{STEM}_scenario_accuracy.png)"])
    lines.extend(
        [
            "",
            "## 误判诊断",
            "",
            "每个 baseline 列出最多八组非对角混淆；share_of_true 为该误判占真实类别的比例。",
        ]
    )
    table(
        results,
        lines,
        ["baseline", "true", "predicted", "count", "share_of_true"],
        confusions,
        "top_confusions",
    )
    if matrices:
        fig, axes = plt.subplots(
            (len(matrices) + 2) // 3, 3, figsize=(15, 4 * ((len(matrices) + 2) // 3)), squeeze=False
        )
        for ax, (b, cm) in zip(axes.flat, matrices.items()):
            denom = cm.sum(1, keepdims=True)
            norm = np.divide(cm, denom, out=np.zeros_like(cm, dtype=float), where=denom > 0)
            ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
            ax.set_title(b)
            ax.set_xlabel("Predicted label index")
            ax.set_ylabel("True label index")
        for ax in list(axes.flat)[len(matrices) :]:
            ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(figure_root / f"{STEM}_confusion.png", dpi=180)
        plt.close(fig)
        lines.extend(["", f"![Jina 混淆矩阵](figures/{STEM}_confusion.png)"])
    lines.extend(
        [
            "",
            "## Agent 维度准确率",
            "",
            "按 engine 分层计算同一已训练模型的测试准确率，不是 agent 身份分类。",
        ]
    )
    table(
        results,
        lines,
        ["baseline", *[f"{n} Accuracy" for n in names], "source"],
        agents,
        "agent_accuracy",
    )
    lines.extend(["", "## 各类别 Recall", "", "测试集中无样本的类别 recall 留空，不记作零。"])
    table(results, lines, ["baseline", "label", "recall", "support"], per_class, "per_class_recall")
    tmp = results / f"{STEM}.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(results / f"{STEM}.md")
    print("Report updated:", len(matrices), "completed models", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    report(parser.parse_args().run_root.resolve())
