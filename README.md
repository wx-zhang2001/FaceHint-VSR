# FaceHint-VSR

用一张 512×512 人脸近照，给**冻结的** FlashVSR+ Turbo 补人脸高频证据。适配器不生成人脸像素，全场景仍由 FlashVSR+ 超分。没有匹配上的参考时，输出与基线逐位相同。

方案说明（旧代码为什么不够、新方案怎么做）在 [docs/方案说明.md](docs/方案说明.md)。

## 目录

| 路径 | 作用 |
|---|---|
| `prepare_data.py` | 离线检测、跟踪、规范坐标、退化缓存 |
| `train.py` | 两阶段训练：`cond`（不跑 DiT）然后 `e2e`（一个可微 chunk） |
| `test.py` | 裁剪评测和全片评测 |
| `infer.py` | 单卡推理，可与基线并排写出对比视频 |
| `oracle.py` | 注入位置的上限实验 |
| `scripts/00`–`06` | 服务器上的检查、准备、训练、测试、演示、oracle |
| `tools/run_and_log.sh` | 控制台日志和 `runlogs/<name>/RUNLOG.md` |
| `tests/test_core_cpu.py` | 不依赖真实权重的 CPU 流程测试 |

## 服务器上怎么跑

四张 RTX PRO 5000（72 GB）。768p 视频当 GT，退化跟 FlashVSR+。先设 FlashVSR+ 的检出目录：

```bash
export FLASH_ROOT=/path/to/FlashVSR_Plus
bash scripts/00_check_env.sh
bash scripts/01_prepare_data.sh
bash scripts/02_train_cond.sh
bash scripts/03_train_e2e.sh
bash scripts/04_test.sh
bash scripts/06_oracle.sh
```

数据、权重和输出目录的默认值在 `scripts/env.sh`，都可以用环境变量覆盖。

本机没有权重时，可以只跑流程测试：

```bash
bash scripts/run_tests.sh
```

## 日志

每次 `scripts/*.sh` 都会在 `runlogs/<运行名>/` 写下 `RUNLOG.md`、`metrics.jsonl` 和 `events.log`。`tools/sync_runlogs.sh` 只同步这个目录。不要把密码或 token 写进仓库。
