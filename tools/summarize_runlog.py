"""One-screen overview of all runs (works on the server or on a local clone of the runlogs branch).

  python tools/summarize_runlog.py [runlogs_dir] [--stale-minutes 20]

Flags runs that claim to be running but whose heartbeat (status.json last_update) is stale:
the process was probably killed (OOM, preemption, node reboot) without reaching its exit hook.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def last_row(path: Path, kind: str):
    if not path.is_file():
        return None
    row = None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("kind") == kind:
            row = r
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parents[1] / "runlogs"))
    p.add_argument("--stale-minutes", type=float, default=20)
    args = p.parse_args()
    root = Path(args.root)
    runs = sorted((d for d in root.iterdir() if (d / "status.json").is_file()), key=lambda d: d.name)
    if not runs:
        print(f"{root} 下没有运行记录")
        return
    now = time.time()
    for d in runs:
        st = json.loads((d / "status.json").read_text(encoding="utf-8"))
        try:
            age = (now - time.mktime(time.strptime(st.get("last_update", ""), "%Y-%m-%d %H:%M:%S"))) / 60
        except ValueError:
            age = float("nan")
        state = st.get("state")
        flag = ""
        if state == "running" and age > args.stale_minutes:
            flag = f"  <-- {age:.0f} 分钟无心跳，进程可能已被杀掉（OOM/抢占）；看 console_tail.log / events.log"
        exit_file = d / "exit.json"
        if exit_file.is_file():
            code = json.loads(exit_file.read_text(encoding="utf-8")).get("exit_code")
            if code not in (0, None):
                flag += f"  <-- 退出码 {code}"
        print(f"{d.name:40s} {state:12s} {st.get('phase')!s:10s} step {st.get('step')}/{st.get('max_steps') or '-'}"
              f"  eta {st.get('eta') or '-':>8s}  更新于 {age:5.1f} 分钟前{flag}")
        train = last_row(d / "metrics.jsonl", "train")
        if train:
            keys = [k for k in ("loss", "l1", "id", "neg", "cond", "gate_pos", "gate_neg", "delta_ratio", "step_s",
                                "data_wait", "mem_gb") if k in train]
            print("    train: " + "  ".join(f"{k}={train[k]:.4g}" for k in keys))
        val = last_row(d / "metrics.jsonl", "val")
        if val:
            gain = val.get("ours/face_psnr", float("nan")) - val.get("base/face_psnr", float("nan"))
            spec = val.get("ours/id_gt", float("nan")) - val.get("wrong/id_gt", float("nan"))
            print(f"    val@{val['step']}: PSNR-F ours-base {gain:+.3f} dB, id(ours-wrong) {spec:+.4f}, "
                  f"bg_delta {val.get('ours/bg_delta', float('nan')):.3f}")


if __name__ == "__main__":
    main()
