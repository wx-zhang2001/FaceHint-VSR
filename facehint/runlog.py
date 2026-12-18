"""Run logger: everything needed to judge a run from a GitHub page, without SSH.

runlogs/<run>/
  RUNLOG.md      human summary (Chinese): status, ETA, environment, automatic health
                 checks with suggestions, recent train metrics, validation history,
                 sample images, recent events, GPU usage
  status.json    machine-readable status / heartbeat
  metrics.jsonl  every logged row {"kind": train|val|test|oracle, "step": .., ...}
  events.log     timestamped events, warnings, errors (with tracebacks)
  gpu.jsonl      nvidia-smi samples (utilization / memory / temperature / power)
  config.json, env.json
  images/        latest sample strips (JPEG, size-capped)
runlogs/INDEX.md lists all runs with their status.

Only rank 0 writes (enabled=False elsewhere). Writes are atomic and cheap.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

from .utils import dumps, git_state, save_json

TRAIN_COLUMNS = ["loss", "l1", "lpips", "id", "hf", "hf_energy", "keep", "neg", "cond", "gate_pos", "gate_neg", "delta_ratio",
                 "grad_norm", "lr", "step_s", "data_wait", "mem_gb"]
VAL_COLUMNS = ["face_psnr", "face_psnr_later", "face_lpips", "id_gt", "hf_ratio", "bg_delta", "t_err", "psnr", "gate"]


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if abs(v) >= 1000 or (abs(v) < 1e-3 and v != 0):
            return f"{v:.2e}"
        return f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}"
    return str(v)


def _duration(seconds):
    seconds = int(max(seconds, 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def query_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
                              "temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue

        def num(x):
            try:
                return float(x)
            except ValueError:
                return None

        rows.append(dict(index=int(parts[0]), name=parts[1], util=num(parts[2]), mem_used=num(parts[3]),
                         mem_total=num(parts[4]), temp=num(parts[5]), power=num(parts[6])))
    return rows


class RunLogger:
    def __init__(self, run_dir, name, config: dict | None = None, enabled=True, gpu_interval=60,
                 render_every=60, repo_root=None, extra_env: dict | None = None):
        self.enabled = enabled
        if not enabled:
            return
        self.dir = Path(run_dir)
        (self.dir / "images").mkdir(parents=True, exist_ok=True)
        self.name, self.config = name, config or {}
        self.start = time.time()
        self.lock = threading.RLock()
        self.train_rows: deque = deque(maxlen=400)
        self.eval_rows: list = []
        self.events: deque = deque(maxlen=60)
        self.images: dict = {}
        self.gpu_last: list = []
        self.gpu_util: deque = deque(maxlen=120)
        self.status = dict(run=name, state="running", phase="init", step=0, max_steps=None,
                           started=_now(), last_update=_now(), host=socket.gethostname(), pid=os.getpid())
        self.render_every, self._last_render = render_every, 0.0
        self._finished = False
        repo_root = Path(repo_root or Path(__file__).resolve().parents[1])
        self.env = dict(host=socket.gethostname(), python=sys.version.split()[0], platform=platform.platform(),
                        argv=" ".join(sys.argv), cwd=os.getcwd(), git=git_state(repo_root),
                        gpus=[g["name"] for g in query_gpus()], **(extra_env or {}))
        try:
            import torch

            self.env.update(torch=torch.__version__, cuda=torch.version.cuda,
                            cudnn=torch.backends.cudnn.version() if torch.cuda.is_available() else None)
        except ImportError:
            pass
        restarted = self._restore()
        save_json(self.dir / "config.json", self.config)
        save_json(self.dir / "env.json", self.env)
        self.event(f"{'运行重启（沿用已有记录）' if restarted else '运行开始'} run={name} host={self.env['host']} "
                   f"git={self.env['git']['commit']}{'(有未提交修改)' if self.env['git']['dirty'] else ''}")
        self._stop = threading.Event()
        if gpu_interval:
            threading.Thread(target=self._gpu_loop, args=(gpu_interval,), daemon=True).start()
        self._prev_hook = sys.excepthook
        sys.excepthook = self._excepthook
        atexit.register(self._atexit)
        self.render(force=True)

    # ------------------------------------------------------------------ API
    def event(self, message: str, level: str = "info", echo: bool = True):
        if not self.enabled:
            return
        line = f"[{_now()}] [{level.upper()}] {message}"
        with self.lock:
            self.events.append(line)
            with open(self.dir / "events.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        if echo and level in ("warn", "error"):
            print(line, file=sys.stderr, flush=True)

    def set_status(self, **kwargs):
        if not self.enabled:
            return
        with self.lock:
            self.status.update(kwargs)
            self.status["last_update"] = _now()
        self.render()

    def log(self, step: int, kind: str = "train", **metrics):
        if not self.enabled:
            return
        row = dict(kind=kind, step=int(step), time=round(time.time() - self.start, 1), **metrics)
        with self.lock:
            with open(self.dir / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write(dumps(row) + "\n")
            (self.train_rows if kind == "train" else self.eval_rows).append(row)
            if kind == "train":
                self.status["step"] = int(step)
            self.status["last_update"] = _now()
        self.render()

    def image(self, name: str, array, caption: str = "", step: int | None = None):
        """Save an RGB uint8 image (downscaled to <= 1600 px wide)."""
        if not self.enabled:
            return
        try:
            from PIL import Image

            img = Image.fromarray(array)
            if img.width > 1600:
                img = img.resize((1600, round(img.height * 1600 / img.width)), Image.BICUBIC)
            path = self.dir / "images" / f"{name}.jpg"
            img.save(path, quality=85)
            with self.lock:
                self.images[name] = dict(path=f"images/{name}.jpg", caption=caption, step=step, time=_now())
                save_json(self.dir / "images.json", self.images)
        except Exception as error:   # never let logging kill training
            self.event(f"保存图片失败 {name}: {error}", "warn")

    def exception(self, error: BaseException):
        if not self.enabled:
            return
        tb = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        self.event(f"异常: {type(error).__name__}: {error}\n{tb}", "error")
        self.finish("failed", note=f"{type(error).__name__}: {error}")

    def finish(self, state="finished", note=""):
        if not self.enabled or self._finished:
            return
        self._finished = True
        self._stop.set()
        self.event(f"运行结束 state={state} {note}".strip(), "error" if state == "failed" else "info")
        self.set_status(state=state, finished=_now(), note=note, elapsed=_duration(time.time() - self.start))
        self.render(force=True)

    def rewind(self, step: int):
        """After --resume: forget rows logged past the checkpoint (they will be logged again)."""
        if not self.enabled:
            return
        with self.lock:
            kept = [r for r in self.train_rows if r["step"] <= step]
            self.train_rows.clear()
            self.train_rows.extend(kept)
            self.eval_rows = [r for r in self.eval_rows if r["step"] <= step]
            self.status["step"] = int(step)
        self.event(f"从 checkpoint step {step} 继续")

    # ------------------------------------------------------------ internals
    def _restore(self) -> bool:
        """A restarted run (same run dir) keeps its history; metrics.jsonl / events.log are append-only."""
        restarted = False
        metrics = self.dir / "metrics.jsonl"
        if metrics.is_file():
            for line in metrics.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                restarted = True
                (self.train_rows if row.get("kind") == "train" else self.eval_rows).append(row)
        events = self.dir / "events.log"
        if events.is_file():
            restarted = True
            self.events.extend(events.read_text(encoding="utf-8").splitlines()[-40:])
        images = self.dir / "images.json"
        if images.is_file():
            try:
                self.images.update(json.loads(images.read_text(encoding="utf-8")))
            except ValueError:
                pass
        old = self.dir / "status.json"
        if old.is_file():
            try:
                prev = json.loads(old.read_text(encoding="utf-8"))
                self.status["restarts"] = int(prev.get("restarts", 0)) + 1
                self.status["first_started"] = prev.get("first_started", prev.get("started"))
            except ValueError:
                pass
        return restarted

    def _excepthook(self, etype, value, tb):
        try:
            self.event("未捕获异常:\n" + "".join(traceback.format_exception(etype, value, tb)), "error")
            self.finish("failed", note=f"{etype.__name__}: {value}")
        except Exception:   # the log directory may be gone; never mask the original error
            pass
        finally:
            self._prev_hook(etype, value, tb)

    def _atexit(self):
        if not self._finished:
            try:
                self.finish("interrupted", note="进程退出但没有调用 finish()（可能被 kill / 抢占 / Ctrl-C）")
            except Exception:
                pass

    def _gpu_loop(self, interval):
        while not self._stop.wait(interval if self.gpu_last else 5):
            rows = query_gpus()
            if not rows:
                continue
            with self.lock:
                self.gpu_last = rows
                self.gpu_util.append(statistics.mean(r["util"] or 0 for r in rows))
                with open(self.dir / "gpu.jsonl", "a", encoding="utf-8") as f:
                    f.write(dumps(dict(time=_now(), gpus=rows)) + "\n")
            self.render()

    def _eta(self):
        step, total = self.status.get("step") or 0, self.status.get("max_steps")
        rows = [r for r in self.train_rows if "step_s" in r]
        if not total or not rows:
            return None
        per = statistics.median(r["step_s"] for r in rows[-50:])
        return _duration((total - step) * per)

    def health(self):
        """Automatic diagnosis -> [(level, finding, suggestion)]."""
        out = []
        rows = list(self.train_rows)
        if rows:
            last = rows[-30:]
            losses = [r.get("loss") for r in last if r.get("loss") is not None]
            if any(isinstance(v, float) and not math.isfinite(v) for v in losses):
                out.append(("错误", "loss 出现 NaN/Inf", "降低 --lr（如减半）、确认 bf16 autocast 正常、检查最近样本 meta；"
                                                         "必要时从上一个 checkpoint --resume"))
            waits = [r["data_wait"] for r in last if "data_wait" in r]
            if waits and statistics.mean(waits) > 0.3:
                out.append(("警告", f"数据等待占单步时间 {statistics.mean(waits):.0%}",
                            "提高 --workers（每卡 8~12）、减小 --crop-sizes，或把视频放到本地 SSD"))
            if len(rows) >= 50:
                dr = [r["delta_ratio"] for r in last if "delta_ratio" in r]
                step = rows[-1]["step"]
                if dr and step > 1000 and statistics.mean(dr) < 1e-3:
                    out.append(("警告", f"适配器写入量 |Δ|/|c| 只有 {statistics.mean(dr):.1e}",
                                "检查梯度是否回传到 adapter（grad_norm）、提高 --lr，或确认 face token 数量不为 0"))
                if dr and statistics.mean(dr) > 1.0:
                    out.append(("警告", f"写入量 |Δ|/|c| = {statistics.mean(dr):.2f} 偏大",
                                "可能产生伪影/身份漂移：提高 --w-keep、降低 --lr，或缩小 --strength 做推理对比"))
                gp = [r["gate_pos"] for r in last if r.get("gate_pos") is not None]
                gn = [r["gate_neg"] for r in last if r.get("gate_neg") is not None]
                if gp and gn and step > 2000 and statistics.mean(gn) > statistics.mean(gp) - 0.05:
                    out.append(("警告", f"错误参考的门控({statistics.mean(gn):.2f}) 没有低于正确参考"
                                       f"({statistics.mean(gp):.2f})", "提高 --w-neg 或 --neg-prob，确认负样本身份确实不同"))
                gn_all = [r["grad_norm"] for r in rows if r.get("grad_norm") is not None]
                if len(gn_all) > 20 and gn_all[-1] > 10 * statistics.median(gn_all):
                    out.append(("提示", f"最近梯度范数 {gn_all[-1]:.2f} 是中位数的 10 倍以上",
                                "偶发可忽略；若频繁出现，降低 --lr 或 --clip-grad"))
                n = len(rows)
                old = [r["loss"] for r in rows[n // 2: n * 3 // 4] if r.get("loss") is not None]
                new = [r["loss"] for r in rows[n * 3 // 4:] if r.get("loss") is not None]
                if old and new and step > 3000 and statistics.mean(new) > 0.995 * statistics.mean(old):
                    out.append(("提示", "最近 1/4 窗口 loss 不再下降", "看验证指标是否仍在提升；否则可降学习率或结束该阶段"))
            mems = [r["mem_gb"] for r in last if "mem_gb" in r]
            if mems and self.gpu_last:
                total = max((g["mem_total"] or 0) for g in self.gpu_last) / 1024
                if total and max(mems) > 0.93 * total:
                    out.append(("警告", f"显存峰值 {max(mems):.1f}/{total:.0f} GB 接近上限",
                                "减小 --crop-sizes 或 --decode-margin；e2e 阶段也可把 --grad-accum 调大、batch 调小"))
        if len(self.gpu_util) >= 5 and statistics.mean(self.gpu_util) < 50 and self.status.get("phase") == "train":
            out.append(("警告", f"GPU 平均利用率仅 {statistics.mean(self.gpu_util):.0f}%",
                        "多半是数据加载或 I/O 瓶颈：提高 --workers、检查 data_wait"))
        vals = [r for r in self.eval_rows if r["kind"] == "val"]
        if vals:
            v = vals[-1]
            gain = v.get("ours/face_psnr", float("nan")) - v.get("base/face_psnr", float("nan"))
            if math.isfinite(gain) and gain < 0:
                out.append(("警告", f"最新验证 PSNR-F 比 FlashVSR+ 基线低 {-gain:.2f} dB",
                            "提高 --w-l1/--w-keep，或减小 --w-lpips/--w-hf；检查样例图有无伪影"))
            spec = v.get("ours/id_gt", float("nan")) - v.get("wrong/id_gt", float("nan"))
            if math.isfinite(spec) and len(vals) >= 2 and spec < 0.005:
                out.append(("警告", "正确参考与错误参考的身份分几乎相同：模型没有用上参考",
                            "检查参考尺度匹配/几何是否正确（images 中的 ref 图）；提高 --w-id、--w-neg"))
            bg = v.get("ours/bg_delta", 0.0)
            if math.isfinite(bg) and bg > 0.5:
                out.append(("警告", f"人脸以外区域平均改变 {bg:.2f}/255", "提高 --w-keep；全场景和谐性要求该值接近 0"))
        if not out:
            out.append(("正常", "未发现异常", "-"))
        return out

    def render(self, force=False):
        if not self.enabled:
            return
        now = time.time()
        if not force and now - self._last_render < self.render_every:
            return
        with self.lock:
            self._last_render = now
            self.status["elapsed"] = _duration(now - self.start)
            self.status["eta"] = self._eta()
            save_json(self.dir / "status.json", self.status)
            (self.dir / "RUNLOG.md").write_text(self._markdown(), encoding="utf-8")
            self._update_index()

    def _table(self, rows, columns, limit):
        rows = rows[-limit:]
        cols = [c for c in columns if any(c in r for r in rows)]
        if not rows or not cols:
            return "_暂无_\n"
        head = "| step | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n"
        return head + "".join("| " + str(r["step"]) + " | " + " | ".join(_fmt(r.get(c)) for c in cols) + " |\n"
                              for r in rows)

    def _eval_table(self, kind, limit=20):
        rows = [r for r in self.eval_rows if r["kind"] == kind][-limit:]
        if not rows:
            return "_暂无_\n"
        conds = []
        for r in rows:
            for key in r:
                prefix, _, metric = key.partition("/")
                if metric in VAL_COLUMNS and prefix not in conds:
                    conds.append(prefix)
        conds.sort(key=lambda c: (c != "base", c != "ours", c != "wrong"))
        lines = ["| step | 指标 | " + " | ".join(conds) + " | ours-base |", "|" + "---|" * (len(conds) + 3)]
        for r in rows:
            label = f"{r['step']} {r['bucket']}" if r.get("bucket") else str(r["step"])
            if r.get("n") is not None:
                label += f" (n={r['n']})"
            for m in VAL_COLUMNS:
                if not any(f"{c}/{m}" in r for c in conds):
                    continue
                vals = [r.get(f"{c}/{m}") for c in conds]
                diff = (r.get(f"ours/{m}", float("nan")) - r.get(f"base/{m}", float("nan"))
                        if f"base/{m}" in r and f"ours/{m}" in r else None)
                lines.append(f"| {label} | {m} | " + " | ".join(_fmt(v) for v in vals) + f" | {_fmt(diff)} |")
        return "\n".join(lines) + "\n"

    def _markdown(self):
        s = self.status
        icon = {"running": "🟢 运行中", "finished": "✅ 完成", "failed": "❌ 失败", "interrupted": "⚠️ 中断"}
        parts = [f"# 运行记录：{self.name}\n",
                 f"**状态**：{icon.get(s['state'], s['state'])}　**阶段**：{s.get('phase')}　"
                 f"**步数**：{s.get('step')}/{s.get('max_steps') or '-'}　**已用时**：{s.get('elapsed')}　"
                 f"**预计剩余**：{s.get('eta') or '-'}\n",
                 f"开始 {s.get('first_started') or s['started']}　最后更新 {s['last_update']}　主机 {s['host']}　"
                 f"PID {s['pid']}" + (f"　重启 {s['restarts']} 次（本次 {s['started']}）" if s.get("restarts") else "")
                 + "\n"]
        if s.get("note"):
            parts.append(f"> 备注：{s['note']}\n")
        parts.append("\n## 自动诊断\n\n| 级别 | 发现 | 建议 |\n|---|---|---|\n")
        parts += [f"| {a} | {b} | {c} |\n" for a, b, c in self.health()]
        parts.append("\n## 验证（FlashVSR+ 基线 / FaceHint 正确参考 / 错误参考）\n\n")
        parts.append(self._eval_table("val"))
        for kind, title in (("test", "测试"), ("oracle", "Oracle 诊断")):
            if any(r["kind"] == kind for r in self.eval_rows):
                parts.append(f"\n## {title}\n\n" + self._eval_table(kind, 40))
        parts.append("\n## 最近训练指标\n\n" + self._table(list(self.train_rows), TRAIN_COLUMNS, 25))
        if self.images:
            parts.append("\n## 样例图（最新）\n\n")
            for name, info in sorted(self.images.items()):
                parts.append(f"**{name}** step={info['step']} {info['caption']}\n\n![{name}]({info['path']})\n\n")
        parts.append("\n## 最近事件\n\n```\n" + "\n".join(list(self.events)[-25:]) + "\n```\n")
        if self.gpu_last:
            parts.append("\n## GPU（最新采样）\n\n| GPU | 型号 | 利用率% | 显存 MiB | 温度 | 功耗 W |\n|---|---|---|---|---|---|\n")
            parts += [f"| {g['index']} | {g['name']} | {_fmt(g['util'])} | {_fmt(g['mem_used'])}/{_fmt(g['mem_total'])} "
                      f"| {_fmt(g['temp'])} | {_fmt(g['power'])} |\n" for g in self.gpu_last]
        env = self.env
        parts.append(f"\n## 环境\n\n- 命令：`{env['argv']}`\n- git：{env['git']}\n- python {env['python']}，"
                     f"torch {env.get('torch')}，CUDA {env.get('cuda')}\n- GPU：{', '.join(env['gpus']) or '-'}\n")
        extra = {k: v for k, v in env.items() if k not in ("argv", "git", "python", "torch", "cuda", "gpus", "cudnn",
                                                          "host", "platform", "cwd")}
        for k, v in extra.items():
            parts.append(f"- {k}：{v}\n")
        parts.append("\n<details><summary>完整配置</summary>\n\n```json\n"
                     + json.dumps(self.config, ensure_ascii=False, indent=2, default=str) + "\n```\n</details>\n")
        return "".join(parts)

    def _update_index(self):
        root = self.dir.parent
        lines = ["# 运行索引\n", "| 运行 | 状态 | 阶段 | 步数 | 最后更新 | 备注 |", "|---|---|---|---|---|---|"]
        for d in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
            status = d / "status.json"
            if not status.is_file():
                continue
            try:
                st = json.loads(status.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            lines.append(f"| [{d.name}]({d.name}/RUNLOG.md) | {st.get('state')} | {st.get('phase')} | "
                         f"{st.get('step')}/{st.get('max_steps') or '-'} | {st.get('last_update')} | "
                         f"{(st.get('note') or '')[:60]} |")
        try:
            (root / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:
            pass


class NullLogger(RunLogger):
    def __init__(self):   # noqa: D401 - disabled logger for non-zero ranks
        self.enabled = False
