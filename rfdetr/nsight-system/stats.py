#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import re
import sys
import pandas as pd

def detect_name_col(cols):
    lower = {c.lower(): c for c in cols}
    return lower.get("name") or lower.get("text")

_UNIT_PATTERNS = [
    (re.compile(r"\bns\b|\(ns\)|\[ns\]", re.I), 1e-6, 0),   # ns -> ms (priority 0)
    (re.compile(r"\bus\b|\busec\b|\(us\)|\[us\]", re.I), 1e-3, 1),  # us -> ms
    (re.compile(r"\bms\b|\bmsec\b|\(ms\)|\[ms\]", re.I), 1.0, 2),   # ms
    (re.compile(r"(^|[^a-z])s([^a-z]|$)|\bsec\b|\(s\)|\[s\]", re.I), 1e3, 3),  # s -> ms
]

def detect_duration_col(cols):
    cands = []
    for c in cols:
        if "duration" in c.lower():
            # 단위 판정
            chosen = None
            for pat, factor, pri in _UNIT_PATTERNS:
                if pat.search(c):
                    chosen = (c, factor, pri)
                    break
            if chosen is None:
                # 단위 미상 -> ns 가정
                chosen = (c, 1e-6, 9)
            cands.append(chosen)
    if not cands:
        return None, None
    # 우선순위(pri) 가장 낮은 값(가장 선호)을 선택
    cands.sort(key=lambda x: x[2])
    col, factor, _ = cands[0]
    return col, factor

def main():
    ap = argparse.ArgumentParser(description="Extract iterations* NVTX durations (ms) using pandas")
    ap.add_argument("--base", help="베이스 이름(예: 'run'이면 run_nvtx_gpu_proj_trace.csv를 찾음)")
    ap.add_argument("--input", help="nsys stats --report nvtx_gpu_proj_trace 결과 CSV 경로")
    ap.add_argument("-o", "--output", help="출력 CSV 경로(기본: <base>.csv 또는 <input>에서 유도)")
    args = ap.parse_args()

    if not args.input and not args.base:
        print("ERROR: --base 또는 --input 중 하나는 필요합니다.", file=sys.stderr)
        sys.exit(2)

    if args.input:
        input_csv = args.input
        base = args.base or os.path.splitext(os.path.basename(input_csv))[0].replace("_nvtx_gpu_proj_trace", "")
    else:
        base = args.base
        # 흔한 파일명: <base>_nvtx_gpu_proj_trace.csv
        input_csv = f"{base}_nvtx_gpu_proj_trace.csv"

    output_csv = args.output or f"{base}.csv"

    if not os.path.exists(input_csv):
        print(f"ERROR: 입력 CSV가 없습니다: {input_csv}", file=sys.stderr)
        sys.exit(1)

    # 읽기: dtype=str로 원문 보존(쉼표 천단위 등), 엔진은 기본(csv)
    df = pd.read_csv(input_csv, dtype=str, encoding="utf-8")

    if df.empty:
        pd.DataFrame(columns=["iteration", "dur_ms"]).to_csv(output_csv, index=False)
        print(f"OK: 0 rows -> {output_csv}")
        return

    name_col = detect_name_col(df.columns)
    if not name_col:
        print(f"ERROR: 'Name' 또는 'Text' 컬럼을 찾지 못했습니다. 컬럼들: {list(df.columns)}", file=sys.stderr)
        sys.exit(1)

    dur_col, to_ms = detect_duration_col(df.columns)
    if not dur_col:
        print(f"ERROR: 'Duration'이 포함된 컬럼을 찾지 못했습니다. 컬럼들: {list(df.columns)}", file=sys.stderr)
        sys.exit(1)

    # iterations* 필터(대소문자 무시)
    name_series = df[name_col].fillna("").astype(str)
    mask = name_series.str.lower().str.startswith("iterations")
    sub = df.loc[mask, [name_col, dur_col]].copy()

    if sub.empty:
        pd.DataFrame(columns=["iteration", "dur_ms"]).to_csv(output_csv, index=False)
        print(f"OK: 0 rows (iterations*) -> {output_csv}")
        return

    # 수치 변환: 쉼표 제거 후 to_numeric, errors='coerce'
    dur_num = pd.to_numeric(sub[dur_col].astype(str).str.replace(",", "", regex=False),
                            errors="coerce")
    sub["dur_ms"] = (dur_num * to_ms).round(3)

    # 최종 2컬럼
    out = sub.rename(columns={name_col: "iteration"})[["iteration", "dur_ms"]]

    # NaN 제거(있다면)
    out = out.dropna(subset=["dur_ms"])

    # 저장
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"OK: {len(out)} rows -> {output_csv}")
    print(f"(입력: {input_csv}, name_col: '{name_col}', duration_col: '{dur_col}')")

if __name__ == "__main__":
    main()
