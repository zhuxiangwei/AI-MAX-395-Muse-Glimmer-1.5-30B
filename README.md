# AI-MAX-395-Muse-Glimmer-1.5-30B — Muse-Glimmer 1.5 30B Q8_0 本地推理部署工程

AMD Ryzen AI Max+ 395（Strix Halo）128 GB 统一内存推理机上的 **Muse-Glimmer 1.5 30B Q8_0 推理后端**（Strata 引擎，文本 + 图片）。姊妹仓库：主仓 [AI-MAX-395](https://github.com/zhuxiangwei/AI-MAX-395)、[Mistral-5-Nano](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano)、[Hy4.1-flash](https://github.com/zhuxiangwei/AI-MAX-395-Hy4.1-flash)、[Inkling2mini](https://github.com/zhuxiangwei/AI-MAX-395-Inkling2mini)、[Qwen4-35B-A3B](https://github.com/zhuxiangwei/AI-MAX-395-Qwen4-35B-A3B)、[Qwen3.8](https://github.com/zhuxiangwei/AI-MAX-395-Qwen3.8)、[MiniMax-H3](https://github.com/zhuxiangwei/AI-MAX-395-MiniMax-H3)。

仓库内容：**推理服务（systemd user unit + 公共启动脚本）、模型部署要点、实测性能基线**。生产 run config 真源在推理机 `~/.config/strata/runs/strata-glimmer-q8.json`，含凭据与绝对路径，**不入库**。

> 已脱敏的公开副本：路径为占位符，无任何凭据。

**占位符约定**：

| 占位符 | 替换为 |
|--------|--------|
| `/home/user` | 实际部署用户的主目录（systemd **user** unit 里也可用 `%h`） |

---

## 1. 部署前提

- **APU**：AMD Ryzen AI Max+ 395 w/ Radeon 8060S（**gfx1151**），16C/32T；128 GB LPDDR5X 统一内存（CPU/GPU 共享），推理可用约 124 GB
- **GTT 124 GB**，GRUB 内核参数：
  `amd_iommu=off amdgpu.gttsize=126976 processor.max_cstate=1 ttm.pages_limit=32505856 ttm.page_pool_size=32505856 amdgpu.no_system_mem_limit=1`
- **ROCm 7.14.1**（`/opt/rocm/core-7.14`）
- **Strata** 0.2.44 / **Control** 0.1.96
- **互斥**：llamacpp / comfyui / strata inkling / mistral / glimmer / hy4 / qwen4 共 7 个 target 共用同一块统一内存/GTT，**同一时刻只跑一个**；切换走 `qie_ai strata glimmer`，需**整机重启**才能彻底归还 GTT

⚠️ **`ttm.pages_limit` 必须与 `amdgpu.gttsize` 对齐**（页数 = GiB × 262144）。另需 `amdgpu.no_system_mem_limit=1`。

---

## 2. Muse-Glimmer 1.5 30B Q8_0 · Strata

### 2.1 部署终态

| 项 | 值 |
|---|---|
| 模型 id | `muse-glimmer-1.5-30b-q8` |
| 权重 | `Muse-Glimmer-1.5-30B-Q8_0.gguf` **29.61 GB** + DFlash2 `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` **1.88 GB** + mmproj BF16 `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` **3.85 GB** |
| 引擎 | Strata 0.2.44 / Control 0.1.96 / `strata-glimmer` **0.1.94**（`hip-halo` 专包，Zero-BLAS，仅 gfx1151） |
| 服务 / 切换 | `strata-glimmer.service`（user 级，与其余四个 strata unit `Conflicts=` 两两互斥）；`qie_ai strata glimmer`，整机重启生效 |
| ctx / KV | **524288**（原生上限 1,048,576）；KV **fp16**（最高档） |
| 思考 / 预算 | 四档 `low / medium / high / xhigh`，默认 **xhigh**；`reasoning_budget_tokens 131072`（客户端 `max_tokens 196608`，回答保底 65536） |
| 采样 | temp 1.0 / top_p 0.95 / top_k 64 / min_p 0（模型卡官方值，无 penalty） |
| 视觉 | ✅ 图片输入，`--mmproj` + `--vision-mode gpu`；推理机不走外部视觉二进制 |
| 草稿 | DFlash-2 `--draft`（lossless）；接受率按语言/负载变化 |
| 会话缓存 | **无跨请求会话停车**（引擎无 convcache），仅 `--suffix` 前缀复用与可选 `--kv-spill-dir` |
| 目录 | `~/models/strata/muse-glimmer-1.5-30b/`（Q8_0 在役 + BF16 备用 + DFlash2 + mmproj-BF16）；tokenizer 同目录 `glimmer-tokenizer/` |
| run config | `~/.config/strata/runs/strata-glimmer-q8.json`（真源在推理机） |

- run config 关键字段：`model_name = muse-glimmer-1.5-30b-q8`、`drafting` DFlash-2、`reasoning_effort = xhigh`、`sampling` 如上。
- ⚠️ **不要在 prefill 中途 kill 服务**：GPU/KFD 状态搞脏后只能整机重启。
- ⚠️ 各 strata unit 的 enabled/active 状态不固定，由 `qie_ai` 切换决定，同一时刻最多一个 enabled。

### 2.2 实测性能

数据来自 2026-12-26 下午引擎 0.1.94 首次真实长会话（单一会话 134 请求 / 入档 120，ctx 上限 524,288；零截断 / 零取消 / 零错误）。

| 指标 | 值 |
|---|---|
| 请求 / 生成 tokens | 134 / 50,872（入档 120） |
| 加权 TG | **8.71 t/s**（含 prefill，生成量以 thinking 为主） |
| prompt 中位 / 最大 | 149,467 / 201,444 token |
| 首 token 响应中位 | 2.5 s（缓存命中段 1 s，冷读最大 81 s） |
| 整请求响应中位 | 21.0 s |
| 内存 | 恒定 **40.8 GB**（32.7%） |
| 截断 | 0 |

扣除 prefill 的 thinking 末段速率：0–48K 为 **13–25 t/s**，160–208K 降到 **6–9 t/s**。64–144K 段思考占生成量 67%–95%。分档数值起伏受任务构成影响（144–160K 38 条、192–208K 12 条回升为短回答/低思考占比差异，不是衰减反转；0–16K 仅 2 条）。

**12-28 同提示词横评补充**（391 字 + 同图 1778×789，56 请求 / 24,200 tokens / 42.8 min）：忙时内存 **45.3 GB**、首请求冷读填充 **465.9 t/s**（9,318 token / 20 s，含首次视觉编码 13.05 s，扣除后 ≈1,331 t/s）、纯解码 **17.3**（首请求）/ **10.5**（整轮加权）；零取消零截断。

**选型定位**：30B Q8_0 + 视觉 + 40.8 GB 低内存占用档；明显省内存，但加权 TG 偏低（8.71 t/s），不适合作为高吞吐主力。另有 14 条缺完整 prompt 行未入档、33 次 `reasoning not remembered/restored`（客户端 reasoning 状态未续上，不影响 KV 前缀复用）。

---

## 3. 安装与文件清单

| 文件 | 部署位置 | 用途 |
|------|---------|------|
| `strata-glimmer.service` | `~/.config/systemd/user/strata-glimmer.service` | user 级服务 unit（与其余四个 strata `Conflicts=` 互斥） |
| `strata-serve.sh` | `~/scripts/strata-serve.sh` | 读 Control `active.json` 后 exec 活动组件的 `strata serve` |
| `rocm-wait-devices.sh` | `~/scripts/rocm-wait-devices.sh` | ExecStartPre：等待 `/dev/kfd`、`/dev/dri/renderD*` |
| `logrotate-strata` | `~/.config/logrotate/strata` | 轮转 `~/logs/strata/*.log`（远端文件名无 `logrotate-` 前缀） |
| run config | `~/.config/strata/runs/strata-glimmer-q8.json` | 推理机本地真源，不入库 |

```bash
install -Dm644 strata-glimmer.service ~/.config/systemd/user/strata-glimmer.service
install -Dm755 strata-serve.sh rocm-wait-devices.sh ~/scripts/
install -Dm644 logrotate-strata ~/.config/logrotate/strata
chmod 600 ~/.config/strata/runs/strata-glimmer-q8.json

systemctl --user daemon-reload
# 推荐：在 WSL 用 qie_ai strata glimmer 切换（改自启 + 重启）
systemctl --user start strata-glimmer.service
curl -s http://127.0.0.1:8080/v1/models    # 401 = 活着
```

日志：`~/logs/strata/run-glimmer.log`（服务输出；引擎另写 config `log` 字段指定路径）。客户端模型名切到 `lan-llm/muse-glimmer-1.5-30b-q8`，传错报 `model_not_found`。

---

*硬件：AMD Ryzen AI Max+ 395 · 128 GB 统一内存（GTT 124G）· ROCm 7.14.1 · Strata 0.2.44 / Control 0.1.96 / strata-glimmer 0.1.94（hip-halo）· Muse-Glimmer 1.5 30B Q8_0 @ 512K + DFlash2 + mmproj BF16*
