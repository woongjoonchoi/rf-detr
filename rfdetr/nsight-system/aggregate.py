#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import re
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import pandas as pd

BACKEND_TOKEN_TO_LABEL = {
    "org": "eager",
    "torchcompile": "compile",
    "trt": "tensorrt",
}
BACKEND_ORDER = ["eager", "compile", "tensorrt"]
DECIMALS = 3

def sanitize_filename(name: str) -> str:
    # 안전한 파일명으로 변환
    return re.sub(r"[^A-Za-z0-9._\\-]+", "_", name).strip("_")

def parse_from_stem(stem: str) -> Tuple[str, Optional[int], Optional[str], Optional[str]]:
    """
    파일 stem에서 (group_key, batch_size, backend_label, precision) 추출
    - group_key: backend 토큰 앞의 접두부를 '-'로 이어붙인 문자열
    - batch_size: 정수
    - backend_label: 'eager' | 'compile' | 'tensorrt'
    - precision: 'fp16' | 'fp32' | 'bf16' | 'fp8' 등 (없으면 None)
    """
    parts = stem.split("-")

    # backend 토큰
    backend_idx = None
    backend_label = None
    for i, p in enumerate(parts):
        if p in BACKEND_TOKEN_TO_LABEL:
            backend_idx = i
            backend_label = BACKEND_TOKEN_TO_LABEL[p]
            break

    # batch 크기
    batch_size = None
    for i, p in enumerate(parts):
        if p == "batch" and i + 1 < len(parts):
            try:
                batch_size = int(parts[i + 1])
                break
            except ValueError:
                continue
        m = re.fullmatch(r"batch-(\d+)", p)
        if m:
            batch_size = int(m.group(1))
            break

    # precision (뒤쪽에 있을 확률이 높아 역순 탐색)
    precision = None
    for p in reversed(parts):
        if re.fullmatch(r"(?:fp(?:8|16|32)|bf16)", p):
            precision = p
            break

    # group_key: backend 토큰 앞의 접두부
    group_key = "-".join(parts[:backend_idx]) if backend_idx not in (None, 0) else stem

    return group_key, batch_size, backend_label, precision

def load_and_stats(csv_path: Path) -> Dict[str, float]:
    """
    dur_ms에 대해 mean/median/p50/p95 계산 (워밍업 제거 없음)
    """
    df = pd.read_csv(csv_path)
    if "dur_ms" not in df.columns:
        raise ValueError(f"'dur_ms' column not found in {csv_path}")
    s = pd.to_numeric(df["dur_ms"], errors="coerce").dropna()
    if s.empty:
        raise ValueError(f"No numeric 'dur_ms' values in {csv_path}")

    return {
        "mean": float(s.mean()),
        "median": float(s.median()),
        "p50": float(s.quantile(0.5, interpolation="linear")),
        "p95": float(s.quantile(0.95, interpolation="linear")),
    }

def format_for_output(pivot: pd.DataFrame) -> pd.DataFrame:
    """
    소수점 3자리, NaN은 빈칸으로 포맷
    """
    def fmt(x):
        if pd.isna(x):
            return ""
        return f"{x:.{DECIMALS}f}"
    return pivot.applymap(fmt)

def main():
    parser = argparse.ArgumentParser(
        description="Create batch_size x backend pivot tables (ms/iter) from NVTX CSVs."
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="CSV file paths (pass explicitly; shell/glob expansion is fine).",
    )
    parser.add_argument(
        "-o", "--outdir",
        required=True,
        help="Parent output directory. Subdirs mean/ median/ p50/ p95/ (and precision) will be created.",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    metrics = ["mean", "median", "p50", "p95"]

    # results[(group_key, precision_key)][(batch, backend)] = {metric: value}
    results: Dict[Tuple[str, str], Dict[Tuple[int, str], Dict[str, float]]] = {}

    seen_keys: set = set()
    for f in args.files:
        p = Path(f)
        stem = p.stem
        group_key, batch_size, backend_label, precision = parse_from_stem(stem)

        if batch_size is None or backend_label is None:
            continue

        precision_key = (precision or "unknown").lower()
        key = (group_key, precision_key, batch_size, backend_label)
        if key in seen_keys:
            # 같은 조합은 스킵
            continue

        stats = load_and_stats(p)

        results.setdefault((group_key, precision_key), {}).setdefault((batch_size, backend_label), {})
        results[(group_key, precision_key)][(batch_size, backend_label)] = stats
        seen_keys.add(key)

    if not results:
        print("No valid (group, precision, batch, backend) entries parsed. Nothing to do.")
        return

    saved_paths: List[Path] = []
    for metric in metrics:
        metric_dir = outdir / metric
        for (group_key, precision_key), kv in results.items():
            # rows: batch, cols: backend
            rows = []
            for (batch, backend), statdict in kv.items():
                if metric in statdict:
                    rows.append({"batch_size": int(batch), "backend": backend, metric: statdict[metric]})
            if not rows:
                continue

            tmp = pd.DataFrame(rows)
            pivot = (
                tmp.pivot_table(
                    index="batch_size",
                    columns="backend",
                    values=metric,
                    aggfunc="first",
                )
                .sort_index()
                .reindex(columns=BACKEND_ORDER)
            )
            pivot_formatted = format_for_output(pivot)

            # 경로: <outdir>/<metric>/<precision>/<group>.csv
            prec_dir = metric_dir / sanitize_filename(precision_key)
            prec_dir.mkdir(parents=True, exist_ok=True)

            safe_group = sanitize_filename(group_key)
            out_path = prec_dir / f"{safe_group}.csv"
            pivot_formatted.to_csv(out_path, index=True)
            saved_paths.append(out_path)

    print("Saved pivot tables:")
    for p in saved_paths:
        print(f" - {p}")

if __name__ == "__main__":
    main()
