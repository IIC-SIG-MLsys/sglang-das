# AGENTS.md — `IIC-SIG-MLsys/sglang-das`（Hygon HCU / BW1000）

本文件面向接入本仓库的 AI Agent（Codex / Claude / Antigravity 等），用于快速建立代码地图、环境约束、PR 工作流与性能/精度验收红线。

> **先读文档**：完整依赖版本矩阵、外部算子/传输库编译命令、16 卡 BW1000 1P1D 启动配置及最新基线数据均维护在 [`README_HCU.md#bw1000-deepseek-v41-pd`](README_HCU.md#bw1000-deepseek-v41-pd)；阶段路线图与历史验收记录见 [Roadmap Issue #25](https://github.com/IIC-SIG-MLsys/sglang-das/issues/25)。改动文档站（Mintlify）时请改看 [`docs/AGENTS.md`](docs/AGENTS.md)。

---

## 1. 仓库定位与分支拓扑

- **`origin`**（`IIC-SIG-MLsys/sglang-das`）：本优化分支主仓库，面向海光 HCU / **BW1000（`gfx936`）** 持续做推理性能优化与验收。
- **`hygon`**（`HYGON-AI/sglang-das`）：海光官方上游仓库，按需合入其最新主干改进。
- **核心目标场景**：`DeepSeek-V4.1-Flash` INT4-W4A8 在 16 卡 BW1000（2×8，1P1D 分离：Prefill `CP8/TP8/EP8` + Decode `DP8/TP8/EP8` + `DSPARK` 投机解码 + Mooncake 天龙 SHCA RDMA），运行基线为 **DTK `26.04.1` / PyTorch `2.11.0` / Python `3.10`**。

---

## 2. BW1000 / DeepSeek-V4.1 热点代码地图

修改核心路径前优先查阅以下位置，避免全仓盲搜：

| 领域 | 关键文件 / 目录 |
|---|---|
| 模型与边界层 | `python/sglang/srt/models/deepseek_v4.py`、`deepseek_v4_boundary.py`、`deepseek_v4_mhc.py`、`deepseek_v4_dspark.py`、`deepseek_v4_replay_tail.py` |
| MLA / FlashMLA 后端 | `python/sglang/srt/layers/attention/deepseek_v4_backend.py`（含 `compact_gather` 与旧 `flash_mla` 回退） |
| 稀疏 Prefill / FP4 Indexer | `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`、`python/sglang/kernels/ops/attention/dsv4/`、`python/sglang/kernels/jit/csrc/deepseek_v4/fused_fp4_mqa.cuh` |
| Prefill CP 通信与缓存 | `python/sglang/srt/layers/utils/hcu_cp_utils.py`、`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` |
| 量化与 INT8 `hipBLASLt` | `python/sglang/srt/layers/quantization/w8a8_int8.py`、`dsv41_channelwise_fp8.py`、`python/sglang/kernels/ops/gemm/dsv41_int8.py` |
| AOT 原生算子（`sglang-kernel`） | `python/sglang/kernels/aot/setup_hip.py`、`csrc/gemm/int8_gemm_kernel.cu`、`csrc/gemm/int8_gemm_hipblaslt.h` |
| PD Router（`sglang-router`） | `sgl-model-gateway/`（Python 绑定在 `sgl-model-gateway/bindings/python/`） |
| HCU / DSV4.1 单元测试 | `test/registered/unit/layers/attention/test_dsv4*`、`test/registered/unit/models/test_dsv4*`、`test/registered/hcu/unit/` |

---

## 3. 编码规范与 HCU / `gfx936` 硬性避坑指南

编码风格沿用仓库既有的 `.claude/rules/`（重点遵循 `general-code-style.md`、`no-getattr-defensive.md`、`schedule-batch-out-of-place-mutation.md`、`forward-batch-init-new-purity.md`、`unit-test-admission.md`、`kernel-benchmark.md`、`modify-component-must-read.md`）与 `.agents/skills/`。在此基础上，HCU 改动必须严格遵守：

1. **严格兼容 Python 3.10**：生产容器为 Python 3.10，禁止引入 3.11+ 特性（如 `contextlib.ExitStack.enterContext`）以及 f-string 表达式内使用反斜杠。
2. **原生扩展改动必须重编并核验加载路径**：
   - 修改 `python/sglang/kernels/aot/csrc/` 后必须用 `AMDGPU_TARGET=gfx936 PYTORCH_ROCM_ARCH=gfx936 python3 setup_hip.py bdist_wheel` 重编 `sglang-kernel`；
   - 修改 `sgl-model-gateway/` 后必须用 `maturin build --profile ci` 重编 `sglang-router`；
   - 通过 `/hcu-deps` 挂载覆盖镜像旧依赖（`lightop` / `sgl_kernel` / `triton` / `mooncake`）后，**必须检查线上 `sglang::scheduler` 进程的 `/proc/<pid>/maps`**，确认没有任何 `/usr/local/...` 旧版 `.so` 回退。
3. **保留旧版 wheel 兼容守卫**：不可破坏针对旧版 `flash_mla 1.2.0`（缺失 BF16 `extra_kv`，由 `compact_gather` 或 FP8 路径兜底）及旧版 `lightop` 的运行时探测与回退逻辑。
4. **实验性算子默认显式开关 + 安全退回**：新增 `gfx936` 融合核或路径切换应通过环境变量（`SGLANG_HCU_*` / `SGLANG_OPT_*`）门控，明确排除确定性推理、batch-invariant、CUDA Graph 捕获等不适用场景，并在异常时可安全退回既有实现。
5. **Router 挂载模型目录**：部署 PD Router 时必须只读挂载与 Worker 一致的模型路径，否则 `AddTokenizer` 无法加载。
6. **仓库卫生红线**：严禁向仓库提交任何内网 IP、宿主机私密路径、SSH 配置、Token 或凭据。

---

## 4. Git、上游同步与 PR 工作流

- **分支与 PR**：所有代码与文档改动一律从最新 `main` 切出独立分支（`perf/...`、`fix/...`、`docs/...`、`sync/...`），通过 PR 提交并完成审查与验证后再合并，不直接向 `main` 强推。
- **同步 `HYGON-AI/sglang-das`**：
  1. 在独立 `sync/...` 分支合并 `hygon/main`；
  2. 解决冲突时务必保留本仓库的 BW1000 专有优化（如 PR #27–#35）与配套单测；
  3. 同步后运行 DSV4.1 / HCU 单元测试并在实机上核验兼容性（特别是 `lightop` / `flash_mla` 签名变化）；
  4. 重大性能/依赖/架构变更合并后，将实测数据与 Commit SHA 同步更新到 [Roadmap #25](https://github.com/IIC-SIG-MLsys/sglang-das/issues/25) 与 [`README_HCU.md`](README_HCU.md)。

---

## 5. 分层验收与科学诚实标准

任何性能优化、算子替换或外部依赖升级，在宣称收益或合并前须按层级完成验收：

1. **Tier 1 — 单元测试与单核微基准**：
   - 运行相关 `pytest`（`test/registered/unit/...`、`test/registered/hcu/unit/`）；
   - 算子/编译器改动须在同卡做 A/B 微基准，同时输出耗时对比与数值误差（`max_abs_err` / `allclose` / Top-K 精确一致率）。
2. **Tier 2 — 16 卡 BW1000 E2E（热态 3 轮）**：
   - 必须先做 Warmup（完成 Triton/HIP JIT、CUDA Graph 与 RDMA QP 建链），再跑 **热态 3 轮中位数**，覆盖 `4k-cold-c1`、`4k-cold-c16`、`prefill-32k-c1`、`128k-cold`、`128k-hbm`、`400k-cold`、`400k-hbm`、`decode-c64`；
   - 禁止用冷启动首轮或单轮抖动代替稳定态中位数，必要时核对 Prometheus `per_stage_req_latency` 与 `kv_transfer_*` 分解定位瓶颈。
3. **Tier 3 — 长上下文、流式与精度门禁**：
   - **长上下文检索**：150K NIAH 与 250K NIAH 均须通过；
   - **流式协议**：嵌入式 `data: [DONE]` SSE 校验须通过；
   - **全量精度**：1,319 题 5-shot GSM8K（`parallel=64, max_new_tokens=512`）准确率须保持在基线波动区间（`88.4%–89.1%`）内且无异常 `invalid` 飙升。
4. **诚实汇报与可回滚原则**：
   - 无收益、存在抖动或发生回退时如实记录精确数据，绝不粉饰或选择性报数；
   - 依赖与代码部署一律使用隔离目录（如 `kernel-deps-*`），保留上一版已验证基线目录，确保随时可一键回滚。
