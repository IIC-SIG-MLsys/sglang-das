# <div align="center"><strong>SGLang HCU 0.5.18</strong></div>

> 本文档适用于 `release/20260825_v0.5.18` 分支及其 HCU 适配版本。
> 模型部署示例和硬件适配说明请参考 [HYGON-AI/inference-cookbook-das](https://github.com/HYGON-AI/inference-cookbook-das)。

> 已验证镜像：`42.228.13.241:5000/jenkins/model_test_env/sglang:0.5.18-ubuntu22.04-dtk2604-py3.10-sf_b075-20260831-0154`。该镜像使用 Torch 2.11.0、`sglang 0.5.18` 和 `sglang-kernel 0.4.6.post1`；BW1000/天龙网卡环境应优先使用带 `sf` 标识的镜像。

## sglang_hcu简介
SGLang是一个用于大型语言模型和多模态模型的高性能服务框架，旨在在从单个GPU到大型分布式集群的各种设置中提供低延迟和高吞吐量的推理，我们基于开源社区做了HCU平台的适配和针对性的优化。
其核心功能包括：快速运行时：通过RadixAttention提供高效的服务，用于前缀缓存、零开销CPU调度器、预填充解码分解、推测解码、连续批处理、分页注意力、张量/流水线/专家/数据并行性、结构化输出、分块预填充、量化（FP4/FP8/INT4/AWQ/GPTQ）和多LoRA批处理。
广泛的模型支持：支持各种语言模型（Llama、Qwen、DeepSeek、Kimi、GLM、GPT、Gemma、Mistral等）、嵌入模型（e5-Mistral、gte、mcdse）、奖励模型（Skywork）和扩散模型（WAN、Qwen-Image），易于扩展以添加新模型。与大多数Hugging Face模型和OpenAI API兼容。
强化学习和训练后主干：SGLang是一个经过验证的全球推广后端，具有原生强化学习集成，并被AReaL、Miles、slime、Tunix、verl等知名训练后框架采用。

## 使用源码编译方式安装
提供2种环境准备方式:

1. 使用 0.5.18 HCU 基础镜像，正式镜像当前基线为 Python 3.10、PyTorch 2.11.0 和 DTK 26.04（`DTK-26.04-rc4`）。如果要复现 PR HCU wheel CI，则按 workflow 使用 PyTorch 2.10.0。

2. 如果使用现有 Python 环境，请先安装与 Python、DTK 和系统架构匹配的 PyTorch 2.11.0 HCU wheel；复现 PR wheel CI 时使用 2.10.0。HCU PyTorch wheel 可从 [OpenDAS PyTorch 仓库](https://cancon.hpccube.com:65024/4/main/pytorch) 获取。安装示例：
```shell
pip install <匹配的torch-2.11.0 HCU wheel>
pip install setuptools wheel
```

### 源码编译安装
```shell
git clone https://github.com/HYGON-AI/sglang-das.git
cd sglang-das
git checkout release/20260825_v0.5.18
```
安装依赖:
```shell
pip install -r requirements_hcu.txt
```

### 源码编译安装
进入仓库根目录后：
```shell
# 编译并安装 HCU sgl-kernel
cd python/sglang/kernels/aot
python setup_hip.py install
cd ../../../..

# 方式一：构建并安装 sglang wheel
cd python
python -m build --wheel --no-isolation -Cfeatures=all_hip
pip install dist/sglang-*.whl --no-deps
cd ..

# 方式二：以 editable 模式安装源码
pip install -e "python[srt]" --no-deps --no-build-isolation
```

### 运行基础环境准备
1、使用上面所选的 Python 3.10、PyTorch 版本和 DTK 26.04 HCU 基础环境。

2、根据上面所选的 PyTorch 版本（正式 0.5.18 镜像使用 2.11.0，PR wheel CI 使用 2.10.0）、Python 3.10、DTK 26.04 和系统架构下载对应的 HCU 依赖包:
- flash_attn: [https://cancon.hpccube.com:65024/4/main/flash_attn](https://cancon.hpccube.com:65024/4/main/flash_attn)
- flash_mla: [https://download.sourcefind.cn:65024/4/main/flash_mla](https://download.sourcefind.cn:65024/4/main/flash_mla)
- lightop: [https://download.sourcefind.cn:65024/4/main/lightop](https://download.sourcefind.cn:65024/4/main/lightop)
- triton: [https://cancon.hpccube.com:65024/4/main/triton](https://cancon.hpccube.com:65024/4/main/triton)
- vllm: [https://download.sourcefind.cn:65024/4/main/vllm](https://download.sourcefind.cn:65024/4/main/vllm)

### 注意事项
+ 若使用 pip install 下载安装过慢,可添加源:-i  https://mirrors.huaweicloud.com/artifactory/pypi-public/simple

## 验证
- python -c "import sglang; print(sglang.\_\_version__)",

### BW1000 DeepSeek-V4.1 FP4 Indexer

在 `gfx936` 的 eager prefill 上，设置 `SGLANG_HCU_OPT_DSV41_FUSED_FP4_MQA=1`
可为 dense batch 启用 HIP JIT 路径。每个有查询且 KV 非空的请求都需达到
压缩后索引位置数门槛。候选源层默认为 81,920
（`SGLANG_HCU_OPT_DSV41_FUSED_FP4_MQA_SOURCE_MIN_K`），普通 dense 层默认为 131,072
（`SGLANG_HCU_OPT_DSV41_FUSED_FP4_MQA_MIN_K`）。开关默认值为 `0`，使用 LightOp。
新路径每 8 个位置输出一个最大值，再对排名前
512 的块重新打分以选出 512 个 token。候选源层另外生成 2,048 个块的表，优先
保留包含最新位置的块。确定性推理、batch-invariant 模式、图捕获和候选消费层
沿用既有路径。首次启用会验证 LightOp 的并列排序规则并编译 JIT，失败时回退
到原有 dense 路径。

<a id="bw1000-deepseek-v41-pd"></a>

## BW1000（gfx936）16 卡 DeepSeek-V4.1-Flash INT4-W4A8 PD 部署与依赖矩阵

本节记录 `IIC-SIG-MLsys/sglang-das` 在 **2×8 卡海光 BW1000（`gfx936` / DTK `26.04.1-72cu-0915` / 天龙 SHCA RDMA，1P1D 分离）** 上验证通过的完整软件栈版本、外部依赖源码编译方法、启动脚本配置及实测性能/精度基线（持续进展见 [Roadmap #25](https://github.com/IIC-SIG-MLsys/sglang-das/issues/25)）。

### 1. 基础镜像与核心依赖版本矩阵

| 组件 | 仓库地址 | 分支 / 已验证 Commit | 镜像内置旧版 (`sf_b075`) | 升级后实测版本 | 说明 |
|---|---|---|---|---|---|
| **基础镜像** | Harbor (`harbor.sourcefind.cn:5443/hcu/admin/base/sglang`) | `0.5.18-ubuntu22.04-dtk26041-py3.10-sf_b075` | DTK `26.04.1-72cu-0915`, PyTorch `2.11.0`, Python `3.10` | 保持基础镜像不变，通过 `/hcu-deps` 只读挂载覆盖 | 无侵入式升级，支持秒级切换/回滚 |
| **`sglang` 运行时** | [IIC-SIG-MLsys/sglang-das](https://github.com/IIC-SIG-MLsys/sglang-das)（同步自 [HYGON-AI/sglang-das](https://github.com/HYGON-AI/sglang-das)） | `main @ 57ce5139a4`（含上游 [`f4f913da31`](https://github.com/HYGON-AI/sglang-das/commit/f4f913da31) + PR #27–#35） | `0.5.18` (2026-10-21) | 本仓库 `main` 源码挂载 `/source:ro` | 含 BW1000 Prefill CP、Fused FP4 MQA、Compact BF16 Gather、静态 INT8 BLAS 表等优化 |
| **`sglang-kernel`** | [IIC-SIG-MLsys/sglang-das](https://github.com/IIC-SIG-MLsys/sglang-das) (`python/sglang/kernels/aot`) | `main @ 57ce5139a4` | `0.4.6.post1` (2026-10-21) | `0.4.10` (`sglang_kernel-0.4.10-cp39-abi3-linux_x86_64.whl`) | 编入 PR #30 `int8_gemm_kernel.cu` / `int8_gemm_hipblaslt.h` RAII 与静态 `gfx936` algo 表 |
| **`sglang-router`** | [IIC-SIG-MLsys/sglang-das](https://github.com/IIC-SIG-MLsys/sglang-das) (`sgl-model-gateway/bindings/python`) | `main @ 57ce5139a4` | `0.3.2` 旧编译版 | `0.3.2` (`ci` profile 重编，含 `56080a6d` 流式 `[DONE]` 修复) | Router 需挂载模型目录 `:ro` 使 `AddTokenizer` 正常加载 |
| **`lightop`** | [HYGON-AI/lightop](https://github.com/HYGON-AI/lightop) | `master @` [`7a03faada7`](https://github.com/HYGON-AI/lightop/commit/7a03faada7) | `0.6.0` (2026-10/11 旧版) | `0.6.0+das.dtk26041` | 领先旧版 33 个提交，解锁 `dsv4_gather_upconvert_compact_k_cache_paged` 与最新 W8A8/融合算子（其后上游提交仅涉及 `gfx938` MiniMax 3.1） |
| **`triton`** | [HYGON-AI/triton-das](https://github.com/HYGON-AI/triton-das) | `release/3.6.x @` [`5813acb6e0`](https://github.com/HYGON-AI/triton-das/commit/5813acb6e0) | `3.6.0+...261017.g46f0be` | `3.6.0+staging` | 领先镜像 53+ 提交（最新 HEAD），含 64-bank LDS、异步 global-to-LDS 与 MMAC 指令优化 |
| **`mooncake`** | [HYGON-AI/mooncake-das](https://github.com/HYGON-AI/mooncake-das) | `v0.3.14_dev @` [`91e20693ce`](https://github.com/HYGON-AI/mooncake-das/commit/91e20693ce) | `0.3.13.post1+...260922.g466e70` | `0.3.14+das.opt1.dtk26041.g91e206` | 最新 HEAD，开启 SHCA + HyLink + HIP + etcd，worker-owned CQ 轮询与 RDMA slice 流水线 |
| **`megamoe`** | 闭源预编译目录（`/megamoe-gfx936`） | `gfx936` 预编译包 | 镜像 2026-10-08 旧版 | 外挂 2026-11-18 重编版 | Prefill MoE 主力后端（`PREFILL_MOE_BACKEND=megamoe`） |
| **DTK BLAS** | 闭源基础镜像内置（`/opt/dtk`） | `DTK-26.04-blas-nightly-1021` | `2026-10-21` | 同左（待获取海光 `gemm_asm_gfx936_80cu_20261111` 调优包后升级） | 83-shape sweep 证实当前 BLAS 下 W8A8/INT8 静态表已逼近上限 |

> 其他镜像内置组件现状：`deep-ep-shca`（镜像 `1.1.1+261023` 比公开 [HYGON-AI/DeepEP-das](https://github.com/HYGON-AI/DeepEP-das) 更新）；`flash_mla`（`1.2.0`，公开 [HYGON-AI/FlashMLA-das](https://github.com/HYGON-AI/FlashMLA-das) 同样缺少 BF16 `extra_kv`，已由 PR #35 + `lightop@7a03faada7` 的 `compact_gather` 绕过）；`aiter` 在 `SGLANG_USE_AITER=0` 配置下不走 MoE/Attn 主路径。

### 2. 依赖源码编译与 `/hcu-deps` 无侵入打包

所有 wheel 均在同款基础镜像 `sf_b075` 容器内（需挂载 `/opt/hyhal:/opt/hyhal:ro` 及 GPU 设备 `/dev/kfd /dev/dri`）面向 `gfx936` 编译，避免污染系统环境：

```bash
# 1) 编译 sglang-kernel 0.4.10（在 sglang-das 仓库根目录）
cd python/sglang/kernels/aot
AMDGPU_TARGET=gfx936 PYTORCH_ROCM_ARCH=gfx936 python3 setup_hip.py bdist_wheel

# 2) 编译 sglang-router 0.3.2（需 Rust 工具链与 maturin）
cd sgl-model-gateway/bindings/python
maturin build --profile ci --out dist

# 3) 编译 HYGON-AI/lightop @ 7a03faada7
git clone https://github.com/HYGON-AI/lightop.git && cd lightop && git checkout 7a03faada7
PYTORCH_ROCM_ARCH=gfx936 pip wheel --no-build-isolation --no-deps -w dist .

# 4) 编译 HYGON-AI/triton-das @ 5813acb6e0（复用海光预编译 LLVM 477070d9，详见 triton-das 仓库 cmake/llvm-hash.txt）
git clone -b release/3.6.x https://github.com/HYGON-AI/triton-das.git && cd triton-das && git checkout 5813acb6e0
TRITON_OFFLINE_BUILD=1 TRITON_BUILD_PROTON=OFF LLVM_SYSPATH="${LLVM_SYSPATH}" \
  pip wheel --no-build-isolation --no-deps -w dist .

# 5) 编译 HYGON-AI/mooncake-das @ 91e20693ce（需 Go 1.25+、pybind11 子模块；离线环境可预备 alibaba/yalantinglibs）
git clone -b v0.3.14_dev --recursive https://github.com/HYGON-AI/mooncake-das.git
cd mooncake-das && git checkout 91e20693ce
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DUSE_SHCA=ON -DUSE_HYLINK=ON -DUSE_HIP=ON -DUSE_CUDA=OFF \
  -DENABLE_MULTI_PROTOCOL=ON -DUSE_ETCD=ON -DSTORE_USE_ETCD=ON \
  -DBUILD_UNIT_TESTS=OFF -DBUILD_SHARED_LIBS=ON \
  -DFETCHCONTENT_SOURCE_DIR_YALANTINGLIBS="${YALANTINGLIBS_SRC}"
cmake --build build -j"$(nproc)"
./scripts/build_wheel.sh 3.10 dist
```

将上述 wheel 安装到宿主机独立目录（Prefill/Decode 共享 `kernel-deps`，Router 单独 `router-deps`）：

```bash
# 在 sf_b075 容器内解包到独立目标目录（无需修改容器镜像）
pip install --no-deps --no-compile --target "${EXP_DIR}/kernel-deps" \
  lightop-*.whl sglang_kernel-*.whl triton-*.whl mooncake_transfer_engine_shca-*.whl

pip install --no-deps --no-compile --target "${EXP_DIR}/router-deps" \
  sglang_router-*.whl
```

> **上线核验（强烈建议）**：服务就绪后在 Prefill/Decode 容器内执行 `grep -E "/usr/local/.*(triton|mooncake|lightop|sgl_kernel)" /proc/$(pgrep -f "sglang::scheduler" | head -n 1)/maps`，确认输出为空且全部从 `/hcu-deps` 加载。

### 3. 16 卡（1P1D）生产启动配置

以下为两节点 16×BW1000 部署 `DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8` 的完整启动模板（按需替换 `PREFILL_IP`、`DECODE_IP`、`MODEL_PATH`、`EXP_DIR`、`SRC_DIR`、`IMAGE`）。

#### 3.1 Prefill 节点（Node 1，8×BW1000）

容器启动命令：

```bash
docker run -d --name dcu-p1-exp-prefill \
  --network host --ipc private --shm-size 214748364800 \
  --cap-add CAP_IPC_LOCK --cap-add CAP_SYS_NICE \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri --device /dev/infiniband \
  -v "${EXP_DIR}/kernel-deps:/hcu-deps:ro" \
  -v "${MEGAMOE_DIR}:/megamoe-gfx936:ro" \
  -v "${MODEL_PATH}:/hygon/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8:ro" \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "${EXP_DIR}:/exp" \
  -v "${SRC_DIR}:/source:ro" \
  -e PD_NODE_IP="${PREFILL_IP}" \
  -e BOOTSTRAP_PORT=31998 \
  -e PYTHONPATH="/source/python:/hcu-deps:/megamoe-gfx936" \
  -e PREFILL_MOE_BACKEND=megamoe \
  -e MEGA_MOE_RUNTIME=megamoe \
  -e EP_REDUNDANT_EXPERTS=0 \
  -e INIT_EXPERT_LOCATION=/exp/eplb_dump/prefill_eplb_red0.json \
  -e SGLANG_OPT_DSV41_CP_SWA_RANK_MAJOR_STORE=1 \
  -e SGLANG_OPT_DSV41_CP_LOCAL_COMPRESSOR_PROJECTION=1 \
  -e SGLANG_OPT_INT8_WO_A_FUSED_INVROPE=1 \
  -e SGLANG_HCU_PARALLEL_KV_ALLOC_EXTEND=1 \
  -e SGLANG_HCU_OPT_DSV41_FUSED_FP4_MQA=1 \
  "${IMAGE}" /exp/prefill.sh 31083
```

`/exp/prefill.sh` 核心环境变量与 `sglang serve` 参数：

```bash
#!/bin/bash
set -euo pipefail
ulimit -c 0
mkdir -p /var/log/hylog /exp/eplb_dump

export NCCL_SOCKET_IFNAME=eno1
export GLOO_SOCKET_IFNAME=eno1
export MOONCAKE_LOCAL_HOSTNAME="${PD_NODE_IP:?}"
export MOONCAKE_PROTOCOL=rdma
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/exp/eplb_dump

export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false
export SGLANG_USE_AITER=0
export SGLANG_USE_AITER_AG=0
export SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT=1
export SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE=1
export SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=1
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
export SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION=1
export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=1
export SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=1
export SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1
export LIGHTOP_PREFILL_SPARSE_PREP_FUSION=3
export SGLANG_DSV4_HC_BF16X3_MIN_ROWS=4096
export SGLANG_HCU_MEGA_MOE_RUNTIME="${MEGA_MOE_RUNTIME:-megamoe}"
export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=4096
export SGLANG_DSV41_PAGED_MQA_LOGITS_FREE_MEM_FRACTION=0.05
export SGLANG_KVALLOC_KERNEL=0
export HSA_USERPTR_FOR_PAGED_MEM=0
export SGLANG_HCU_DSV41_BF16_MAIN_PROJ_PREPACK=1

export NCCL_NET_PLUGIN=shca
export NCCL_IB_HCA=shca_0,shca_1,shca_2,shca_3
export ROCSHMEM_MAX_NUM_CONTEXTS=48
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export UCX_NET_DEVICES=shca_0,shca_1,shca_2,shca_3
export MC_ALLOWED_IBV_DEVICES=shca_0,shca_1,shca_2,shca_3
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1

exec sglang serve \
    --model-path /hygon/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8 \
    --tp-size 8 --ep-size 8 \
    --enable-prefill-cp --attn-cp-size 8 \
    --reasoning-parser auto --tool-call-parser auto \
    --cp-strategy interleave \
    --enable-cp-cache-layer-split \
    --enable-decoder-swa-bounded-replay \
    --ep-num-redundant-experts "${EP_REDUNDANT_EXPERTS:-0}" \
    --init-expert-location "${INIT_EXPERT_LOCATION:-trivial}" \
    ${EXTRA_SGLANG_ARGS:-} \
    --host "$PD_NODE_IP" --port "${1:-31083}" \
    --trust-remote-code --enable-metrics \
    --cuda-graph-backend-prefill disabled \
    --enable-cache-report --mem-fraction-static 0.85 \
    --cpu-offload-gb 0 --dist-timeout 1800 \
    --max-running-requests 32 \
    --deepep-mode normal --moe-a2a-backend "${PREFILL_MOE_BACKEND:-megamoe}" \
    --disaggregation-ib-device shca_0,shca_1,shca_2,shca_3 \
    --chunked-prefill-size 32768 --max-prefill-tokens 32768 \
    --disaggregation-mode prefill \
    --disaggregation-bootstrap-port "${BOOTSTRAP_PORT:-31998}" \
    --disaggregation-transfer-backend mooncake \
    --speculative-algorithm DSPARK --speculative-dspark-block-size 5 \
    --speculative-moe-a2a-backend deepep --speculative-moe-runner-backend deep_gemm
```

#### 3.2 Decode 节点（Node 2，8×BW1000）

容器启动命令：

```bash
docker run -d --name dcu-p1-exp-decode \
  --network host --ipc private --shm-size 214748364800 \
  --cap-add CAP_IPC_LOCK --cap-add CAP_SYS_NICE \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri --device /dev/infiniband \
  -v "${EXP_DIR}/kernel-deps:/hcu-deps:ro" \
  -v "${MODEL_PATH}:/hygon/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8:ro" \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "${EXP_DIR}:/exp" \
  -v "${SRC_DIR}:/source:ro" \
  -e PD_NODE_IP="${DECODE_IP}" \
  -e BOOTSTRAP_PORT=31998 \
  -e PYTHONPATH="/source/python:/hcu-deps" \
  -e INIT_EXPERT_LOCATION=/exp/eplb_dump/decode_eplb_red0.json \
  -e SGLANG_HCU_PARALLEL_KV_ALLOC_EXTEND=1 \
  "${IMAGE}" /exp/decode.sh 31084
```

`/exp/decode.sh` 核心环境变量与 `sglang serve` 参数：

```bash
#!/bin/bash
set -euo pipefail
ulimit -c 0
mkdir -p /var/log/hylog /exp/eplb_dump

export NCCL_SOCKET_IFNAME=eno1
export GLOO_SOCKET_IFNAME=eno1
export MOONCAKE_LOCAL_HOSTNAME="${PD_NODE_IP:?}"
export MOONCAKE_PROTOCOL=rdma
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/exp/eplb_dump

export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false
export SGLANG_USE_AITER=0
export SGLANG_USE_AITER_AG=0
export SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT=1
export SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE=1
export SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=1
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
export SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION=1
export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=1
export SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=1
export SGLANG_HCU_OPT_ENGRAM_GATE=1
export SGLANG_USE_W4A8_MASKED_HIPC=1
export HSA_USERPTR_FOR_PAGED_MEM=0

export NCCL_NET_PLUGIN=shca
export NCCL_IB_HCA=shca_0,shca_1,shca_2,shca_3
export ROCSHMEM_MAX_NUM_CONTEXTS=48
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export UCX_NET_DEVICES=shca_0,shca_1,shca_2,shca_3
export MC_ALLOWED_IBV_DEVICES=shca_0,shca_1,shca_2,shca_3
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1
export SGLANG_HEALTH_CHECK_TIMEOUT=10000
export SGLANG_HCU_FUSED_MHC_BOUNDARY=1
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=lightop

exec sglang serve \
    --model-path /hygon/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8 \
    --tp-size 8 --dp 8 --ep 8 \
    --reasoning-parser auto --tool-call-parser auto \
    --enable-dp-attention --enable-dp-lm-head --enable-single-batch-overlap \
    --host "$PD_NODE_IP" --port "${1:-31084}" \
    --trust-remote-code --enable-metrics \
    --mem-fraction-static 0.86 \
    --ep-num-redundant-experts 0 \
    --init-expert-location "${INIT_EXPERT_LOCATION:-trivial}" \
    ${EXTRA_SGLANG_ARGS:-} \
    --cpu-offload-gb 0 --dist-timeout 1800 \
    --moe-runner-backend deep_gemm --moe-a2a-backend deepep --deepep-mode low_latency \
    --disable-custom-all-reduce \
    --max-running-requests 64 --cuda-graph-max-bs-decode 64 \
    --speculative-algorithm DSPARK --speculative-dspark-block-size 5 \
    --speculative-moe-a2a-backend deepep --speculative-moe-runner-backend deep_gemm \
    --disaggregation-ib-device shca_0,shca_1,shca_2,shca_3 \
    --disaggregation-mode decode --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port "${BOOTSTRAP_PORT:-31998}"
```

#### 3.3 PD Router（Node 1，待 Prefill/Decode 均返回 HTTP 200 后启动）

```bash
docker run -d --name dcu-p1-exp-router \
  --network host \
  -v "${EXP_DIR}/router-deps:/router-deps:ro" \
  -v "${MODEL_PATH}:/hygon/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8:ro" \
  -e PYTHONPATH="/router-deps" \
  "${IMAGE}" \
  python3 -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill "http://${PREFILL_IP}:31083" 31998 \
    --decode "http://${DECODE_IP}:31084" \
    --host "${PREFILL_IP}" --port 31085 \
    --prometheus-port 31086 \
    --request-timeout-secs 600
```

> Router 挂载与 Worker 一致的只读模型路径 `/hygon/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8:ro`，确保 `AddTokenizer` 成功加载 `vocab_size=128000`。

#### 3.4 关键优化开关速查

| 环境变量 | 生效角色 | 作用 |
|---|---|---|
| `SGLANG_HCU_OPT_DSV41_FUSED_FP4_MQA=1` | Prefill | PR #33：长上下文（`>=81,920 / 131,072`）启用 `gfx936` HIP JIT 融合 FP4 MQA 分块打分与两阶段精确 Top-K |
| `SGLANG_OPT_DSV41_CP_SWA_RANK_MAJOR_STORE=1` | Prefill | PR #27：CP SWA KV cache rank-major 存储布局，消除冗余拷贝 |
| `SGLANG_OPT_DSV41_CP_LOCAL_COMPRESSOR_PROJECTION=1` | Prefill | PR #27：CP 局部压缩投影，减少跨卡通信量 |
| `SGLANG_OPT_INT8_WO_A_FUSED_INVROPE=1` | Prefill | PR #31：INT8 `wo_a` 融合逆 RoPE 路径 |
| `SGLANG_HCU_PARALLEL_KV_ALLOC_EXTEND=1` | Prefill / Decode | 并行 KV page 分配与扩展 |
| `LIGHTOP_PREFILL_SPARSE_PREP_FUSION=3` | Prefill | LightOp 稀疏 Prefill 前处理融合 |
| `SGLANG_HCU_DSV41_BF16_MAIN_PROJ_PREPACK=1` | Prefill | BF16 主投影权重预打包 |
| `SGLANG_HCU_FUSED_MHC_BOUNDARY=1` | Decode | mHC 边界融合 |
| `SGLANG_OPT_BF16_FP32_GEMM_ALGO=lightop` | Decode | BF16/FP32 GEMM 优先走 LightOp |
| `MC_ENABLE_DEST_DEVICE_AFFINITY=1` | Prefill / Decode | Mooncake RDMA 目标卡亲和性 |

### 4. 实测性能与精度基线（16 卡 BW1000，Step 2 完整软件栈）

在 `2×8` 卡 BW1000（`DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8`，热态 3 轮中位数）实测结果：

| 场景 | TTFT (`p50`) | TPOT (`p50`) | 输出吞吐 | 备注 |
|---|---:|---:|---:|---|
| `4k-cold-c1` (`4096 -> 256`) | `316.4 ms` | `4.96 ms` | `162.0 tok/s` | 单并发低延迟 |
| `4k-cold-c16` (`4096 -> 256, c=16`) | `1,466.1 ms` | `6.69 ms` | `1,270.8 tok/s` | 对比 MEGA v3 TPOT `-10.6%` |
| `prefill-32k-c1` (`32768 -> 128`) | `620.8 ms` | `5.17 ms` | `99.7 tok/s` | 单块 32K Prefill |
| `128k-cold` (`131073 -> 64`) | `2,393.9 ms` | `6.18 ms` | `23.0 tok/s` | KV RDMA 传输 `9.70 ms` |
| `128k-hbm` (`130816` 命中) | `339.2 ms` | `6.18 ms` | `87.8 tok/s` | 热态 KV RDMA `8.99–11.28 ms` |
| `400k-cold` (`409600 -> 64`) | `7,271.9 ms` | `5.39 ms` | `8.4 tok/s` | 657 MB KV RDMA 仅 `16.51 ms`（4×SHCA 聚合 `41.9 GB/s`） |
| `400k-hbm` (`409344/409601` 命中) | `425.6 ms` | `5.44 ms` | — | 较冷启动加速 **`17.1×`** |
| `decode-c64` (`128 -> 512, c=64`) | `1,170.4 ms` | `19.71 ms` | `2,266.6 tok/s` | 峰值 `2,368.2 tok/s` |

- **长上下文检索**：150K NIAH（`ALPHA-73918-ZETA`，`1.78 s`）与 250K NIAH（`OMEGA-48205-DELTA`，`3.70 s`）均通过。
- **精度验收**：全量 1,319 题 5-shot GSM8K（`parallel=64, max_new_tokens=512`）准确率 **`88.40%`**（`1,166/1,319`，`invalid=2`，耗时 `61.3 s`，`1,884.8 tok/s`，与基线 `88.4%–89.1%` 一致）。
- **流式协议**：嵌入式 `data: [DONE]` SSE 流式校验通过。

## 手动无人值守大模型测试

仓库提供独立 workflow `Manual HCU Unattended Model Test`（文件：`.github/workflows/hcu-manual-model-test.yml`），用于在 HCU runner 上手动启动长时间模型验证任务。它只支持 `workflow_dispatch`，不会在 `pull_request`、`push` 或 `schedule` 时自动触发，因此不属于 PR gate。

使用方式：进入 GitHub Actions，选择 `Manual HCU Unattended Model Test`，点击 `Run workflow`。GitHub 页面上的分支下拉框决定默认测试 ref；也可以通过 `test_branch` 输入分支、tag、ref 或 SHA 覆盖。默认 suite 为 `nightly-hcu-accuracy`，可通过 `suite` 改成 `nightly-hcu`、`nightly-hcu-vlm`、`nightly-hcu-4-gpu` 等已注册 HCU suite。若只跑单个文件，填写 `include_file`，例如 `test/registered/hcu/accuracy/bw1100/test_gsm8k_eval_hcu.py`。

常用输入包括：`timeout_per_file`（默认 4200 秒，沿用现有 HCU accuracy 长测配置）、`auto_partition_id` 和 `auto_partition_size`（必须成对填写）、`continue_on_error`（默认 true，表示 `run_suite.py` 内部尽量继续跑后续文件，但 workflow 仍会在最终失败时显示失败）、`runner_label`、`container_name` 和 `image`。`model_name` 会传给 `SGLANG_HCU_GSM8K_MODEL`、`SGLANG_HCU_MMLU_MODEL` 和 `SGLANG_TEST_DEFAULT_MODEL_NAME`，可用于测试其它本地模型路径，例如 `/public/opendas/DL_DATA/llm-models/vllm-gptq-models/qwen2.5/Qwen2.5-7B`。`run_suite.py` 尚无 `--model-name` 过滤参数，因此这里通过测试文件已支持的环境变量选择模型。

快速验证其它模型时，可填写 `model_name`，并将 `eval_num_examples` 设为较小值（例如 `10`）；也可用 `include_file` 只跑 `test/registered/hcu/accuracy/bw1100/test_gsm8k_eval_hcu.py` 或 `test/registered/hcu/accuracy/bw1100/test_mmlu_eval_hcu.py`。如模型精度阈值不同，可通过 `gsm8k_threshold`、`mmlu_threshold` 临时覆盖。`mmlu_num_threads` 默认 128，这是在 HCU runner 上手动验证过的稳定配置。

该 workflow 默认会在测试前从所选 ref 重新编译并安装 `sgl-kernel`（`rebuild_sgl_kernel: true`），避免 checkout 出来的 `sglang` 源码与镜像里预装的 `sgl-kernel` 扩展包接口不匹配。如果明确使用镜像内完全匹配的包，可手动关闭该选项。

运行结束后，可在 workflow 日志中查看测试 ref、runner label、容器名、suite、include_file、model_name、timeout、分片配置和最终执行命令。job summary 会展示本次配置和结果；artifact `hcu-manual-model-test-<run_id>` 会上传 `summary.md`、最终命令和 `run.log`。

## PD 分离

### Requirements

```bash
pip list | grep mooncake-transfer-engine
```

### Usage

#### Normal

**加载环境变量：**

```bash
export MC_TOPO_FILE_FORCE=./mc_topo.config
export MC_ALLOWED_IBV_DEVICES=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
#export MC_IB_GID_INDEX=0 #Roce网络需要设置
```
mc_topo.config

```YAML
0000:9f:00.0 mlx5_2 hip:0
0000:57:00.0 mlx5_3 hip:1
0000:5e:00.0 mlx5_4 hip:2
0000:05:00.0 mlx5_5 hip:3
0000:e5:00.0 mlx5_6 hip:4
0000:c1:00.0 mlx5_7 hip:5
0000:cc:00.0 mlx5_8 hip:6
0000:b1:00.0 mlx5_9 hip:7
```
**DeepSeek-R1-Channel-INT8 模型示例**

##### prefill
```bash
python -m sglang.launch_server \
  --model-path DeepSeek-R1-Channel-INT8 \
  --disaggregation-ib-device mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9 \
  --disaggregation-mode prefill \
  --host ${prefill_ip} \
  --port 30000 \
  --trust-remote-code \
  --dist-init-addr ${prefill_master_ip}:5000 \
  --nnodes 1 \
  --node-rank 0 \
  --tp-size 2 \
  --pp-size 4 \
  --mem-fraction-static 0.9 \
  --attention-backend hcu_mla
```

##### decode
```bash
python -m sglang.launch_server \
  --model-path DeepSeek-R1-Channel-INT8  \
  --disaggregation-ib-device mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9 \
  --disaggregation-mode decode \
  --host ${decode_ip} \
  --port 30000 \
  --trust-remote-code \
  --dist-init-addr ${decode_master_ip}:5000 \
  --nnodes 1 \
  --node-rank 0 \
  --tp-size 8 \
  --mem-fraction-static 0.9 \
  --attention-backend hcu_mla \
  --dtype bfloat16 \
  --quantization slimquant_marlin
```
##### 启动路由：
```bash
python3 -m sglang_router.launch_router --pd-disaggregation --prefill http://${prefill_ip}:30000 --decode http://${decode_ip}:30000 --policy round_robin --port 30002
```
##### 验证输出结果
在另一个终端中，使用以下命令验证输出结果：
```bash
curl -X POST http://localhost:30002/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "prompt": "介绍一下深度学习的发展",
    "max_tokens": 300,
    "temperature": 0
  }'
```
#### low_latency （使用deepep）
prefill部分同上面normal部分的prefill

##### decode
```bash
# deep_ep
#export ROCSHMEM_DISABLE_HDP_FLUSH=1 #xdp使用
export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export ROCSHMEM_HEAP_SIZE=3173741824
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export DEEPEP_ENABLE_LL_DISPATCH_OPT=1
export ROCSHMEM_ALLOWED_IBV_DEVICES=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export ROCSHMEM_TOPO_FILE_FORCE=./topo.config   // 与上面文件一致

# mooncake
export MC_TOPO_FILE_FORCE=./mc_topo.config      // 与上面文件一致
export MC_ALLOWED_IBV_DEVICES=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
#export MC_IB_GID_INDEX=0 #Roce网络需要设置
```
topo.config

```YAML
0000:9f:00.0 mlx5_2 2
0000:57:00.0 mlx5_3 3
0000:5e:00.0 mlx5_4 4
0000:05:00.0 mlx5_5 5
0000:e5:00.0 mlx5_6 6
0000:c1:00.0 mlx5_7 7
0000:cc:00.0 mlx5_8 8
0000:b1:00.0 mlx5_9 9
```
单机ep8dp2部署示例
```bash
python3 -m sglang.launch_server --model-path DeepSeek-R1-Channel-INT8 \
--disaggregation-mode decode --quantization slimquant_marlin \
--kv-cache-dtype fp8_e4m3 --host ${decode_ip} --port 30000 --trust-remote-code \
--dist-init-addr ${decode_master_ip}:5000 --nnodes 1 --node-rank 0 --dtype bfloat16  \
--tp-size 8 --dp-size 2 --mem-fraction-static 0.85 \
--moe-dense-tp-size 1 --enable-dp-lm-head \
--attention-backend hcu_mla --enable-dp-attention --moe-a2a-backend deepep  \
--ep-size 8 --deepep-mode low_latency \
--disaggregation-ib-device mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
```
多机ep16dp16部署示例
```bash
#node1 作为主节点
python3 -m sglang.launch_server --model-path DeepSeek-R1-Channel-INT8 \
--disaggregation-mode decode --quantization slimquant_marlin \
--kv-cache-dtype fp8_e4m3 --host ${node1_ip} --port 30000 --trust-remote-code \
--dist-init-addr ${node1_ip}:5000 --nnodes 2 --node-rank 0 --dtype bfloat16  \
--tp-size 16 --dp-size 16 --mem-fraction-static 0.85 \
--moe-dense-tp-size 1 --enable-dp-lm-head \
--attention-backend hcu_mla --enable-dp-attention --moe-a2a-backend deepep  \
--ep-size 16 --deepep-mode low_latency \
--disaggregation-ib-device mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9

#node2
python3 -m sglang.launch_server --model-path DeepSeek-R1-Channel-INT8 \
--disaggregation-mode decode --quantization slimquant_marlin \
--kv-cache-dtype fp8_e4m3 --host ${node2_ip} --port 30000 --trust-remote-code \
--dist-init-addr ${node1_ip}:5000 --nnodes 2 --node-rank 1 --dtype bfloat16  \
--tp-size 16 --dp-size 16 --mem-fraction-static 0.85 \
--moe-dense-tp-size 1 --enable-dp-lm-head \
--attention-backend hcu_mla --enable-dp-attention --moe-a2a-backend deepep  \
--ep-size 16 --deepep-mode low_latency \
--disaggregation-ib-device mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
```

##### 启动路由：
```bash
python3 -m sglang_router.launch_router --pd-disaggregation --prefill http://${prefill_ip}:30000 --decode http://${decode_ip}:30000 --policy round_robin --port 30002
```
##### 验证输出结果
在另一个终端中，使用以下命令验证输出结果：
```bash
curl -X POST http://localhost:30002/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "prompt": "介绍一下深度学习的发展",
    "max_tokens": 300,
    "temperature": 0
  }'
```

## Known Issue
- 无

## 参考资料
- [HCU 模型部署 Cookbook](https://github.com/HYGON-AI/inference-cookbook-das)
- [README_ORIGIN](README_ORIGIN.md)
- [SGLang 上游项目](https://github.com/sgl-project/sglang)

## License

本仓库基于 [SGLang](https://github.com/sgl-project/sglang) `release/20260825_v0.5.18` 版本进行 HCU 平台适配和优化，上游项目采用 Apache License, Version 2.0。

Hygon Information Technology Co., Ltd. 对 HCU 适配、修改和新增贡献部分同样采用 Apache License, Version 2.0。

本仓库保留上游 SGLang 项目的版权声明和许可证条款，详见 `LICENSE` 和 `THIRD_PARTY_NOTICES.md`。
