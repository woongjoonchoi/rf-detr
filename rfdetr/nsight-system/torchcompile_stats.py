#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import sys
from pathlib import Path
import pandas as pd
from typing import Optional

def to_int(x: Optional[object]) -> Optional[int]:
    if x is None:
        return None
    try:
        return int(x)
    except (ValueError, TypeError):
        try:
            return int(float(x))
        except Exception:
            return None

def main():
    parser = argparse.ArgumentParser(
        description="Extract durations of CudaEvent with graphId=4 & graphExecId=5 from JSONL and export CSV."
    )
    parser.add_argument("input", help="Path to input JSONL file")
    parser.add_argument(
        "-o", "--output",
        help="Path to output CSV (default: <input_stem>_graph4_exec5_dur.csv)"
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"ERROR: input not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    out_path = Path(args.output) if args.output else in_path.with_name(
        in_path.stem + "_graph4_exec5_dur.csv"
    )

    durations_ms = []
    with in_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # 손상된 라인은 건너뜀
                continue

            ce = obj.get("CudaEvent")
            if not isinstance(ce, dict):
                continue

            g = ce.get("graph")
            if not isinstance(g, dict):
                continue

            gid = to_int(g.get("graphId"))
            gexec = to_int(g.get("graphExecId"))
            if gid != 4 or gexec != 5:
                continue

            start_ns = to_int(ce.get("startNs"))
            end_ns = to_int(ce.get("endNs"))
            if start_ns is None or end_ns is None:
                continue

            dur_ms = (end_ns - start_ns) * 1e-6
            if dur_ms < 0:
                continue

            durations_ms.append(dur_ms)

    df = pd.DataFrame({
        "row": range(len(durations_ms)),                 # 0부터 시작하는 연속 인덱스
        "dur_ms": pd.Series(durations_ms).round(3)       # 소수점 3자리
    })

    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")

if __name__ == "__main__":
    main()
