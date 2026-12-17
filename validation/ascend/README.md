# Probing 0.2.7 昇腾适配与验证

本次工作基于 DeepLink-org/probing 的 v1.0alpha（提交 `1d8ea5fd12d2f25d9122555ff2aa99d3f76c04c8`）。Probing 从运行中的分布式训练作业采集设备、Python、PyTorch 和通信数据，经 DataFusion 暴露为 SQL 表。用户可通过 CLI、Web 和 MCP 查询同一批数据，用于定位慢 rank、模块耗时、内存增长和通信等待。[上游代码](https://github.com/DeepLink-org/probing/tree/1d8ea5fd12d2f25d9122555ff2aa99d3f76c04c8)

## 2026-12-12 双 rank 注册修复（2ascend）

在同一镜像、物理卡 6 和 7 上，旧包默认 torchrun 只登记 rank 0。使用 Gloo 的 CPU 回归也复现了同样问题。Probing 把 TCPStore 的校验命令和校验值分开发送，PyTorch 2.9 的 libuv 后端在校验值尚未收齐时就可能消耗新连接的首次命令状态。对同一台机器的本地 TCPStore 做 50 次握手，分开发送成功 18 次，首字节后延迟 2 ms 成功 0 次，合并写入成功 50 次。非 libuv 对照三种方式均成功 50 次。[PyTorch 2.9 对应实现](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/csrc/distributed/c10d/TCPStoreLibUvBackend.cpp#L684-L701)

2ascend 从本次源码重编 Linux 原生核心，客户端合并写入握手并检查回包，仅在握手被断开时重连一次。沿用 0.2.7 的 Web 静态资源和 1ascend 的 Python、通信插件。另修复 MCP 有初始化响应但调用工具返回 -32601 的问题，服务端现在会把工具请求交给现有路由。

默认 torchrun 连续 3 次独立启动均通过双卡 HCCL AllReduce、全局 Flight Recorder 查询、MCP `list_cluster_nodes` 和 `cluster_query`。每次都查到 rank 0、1，`nodes_queried=2`，`partial=false`，无失败成员和丢弃批次。原非 libuv 脚本复测也通过。针对新包运行 core 与 spec 回归共 72 项通过，构建机另通过 1 项 TCPStore 单测。此次只验收了单机双卡及相关接口，后文全量测试与性能数字来自 1ascend。

安装后用下列命令在隔离的双卡容器中复测。端口 18216 需可用。

```bash
PROBING=2 PROBING_PORT=18216 PROBING_ADVERTISE_ADDR=127.0.0.1 \
  TORCH_HCCL_TRACE_BUFFER_SIZE=1024 torchrun --nproc-per-node=2 validation/ascend/federation.py
```

## 测试环境与安装

| 项目 | 实测环境 |
| --- | --- |
| 节点和设备 | Linux x86_64，Ascend 910B2C，首次测试使用物理卡 0、1，注册修复复测使用 6、7 |
| 镜像 | quay.io/ascend/vllm-ascend:v0.18.0rc1，Ascend Docker Runtime |
| 运行时 | Python 3.11.14，PyTorch 2.9.0+cpu 配 torch_npu 2.9.0.post1+gitdc51c2d，CANN 8.5.1 |
| 驱动 | npu-smi 报告 25.0.rc1.1 |
| 历史测试包（本仓库不附二进制） | dist/probing-0.2.7-2ascend-cp38-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl |
| SHA-256 | 07202af5267780f5f75f74c632dbef849771622648892fbcee455624d4255a60 |

从本仓库构建的 wheel 名称与哈希可能与上表不同。安装后重新启动相应作业即可加载新核心。

在已配置上述 Ascend 运行时的容器内，可从项目根目录安装，并用自己的训练入口替换下方的 train.py。

```bash
PROBING=0 python -m pip install --no-deps --force-reinstall dist/probing-0.2.7-*.whl
PROBING=1 PROBING_TORCH_PROFILING=0.01,backward=on python train.py
```

按上游 HCCL 采集方式，需要通信底层事件时，在训练进程环境中设置以下变量，并开启 CANN profiling。容器测试使用了 torch_npu profiler 的 Level1。还需要把以下命令中的 CANN 路径指向镜像内的真实库。

```bash
export PROBING_HCCL_PROFAPI_REAL=/usr/local/Ascend/ascend-toolkit/latest/lib64/libprofapi.so
export LD_LIBRARY_PATH="$(PROBING=0 python -m probing.hccl --shim-dir):${LD_LIBRARY_PATH:-}"
```

## 首次适配的改动和实测范围（1ascend）

| 功能 | 适配与核验 |
| --- | --- |
| 设备与内存 | 复用上游 DCMI / npu-smi 设备后端。PyTorch 分配器采样、进程显存以及原有 REPL 内存命令使用 Ascend 数据源。SQL 实测可查两张卡、当前进程的显存占用，以及分配器记录。原表名 `python.cuda_memory` 沿用。 |
| 长时间模块采样 | TorchProbe 在 NPU 记录设备事件；单次分配器快照提供当前分配、保留和两个峰值。真实训练产生 forward、backward 和 step 相关遥测。 |
| 短窗口 profiler | 使用 torch_npu 硬件时间线，区分 CPU 算子、物理设备工作和分析轨道。验证了单步采集、SQL 热点、时间线导出及非零内核时间。 |
| 异步算子计时 | 使用独立 stream 和 NPU ExternalEvent。测试在主机侧等待 50 ms，设备计时仍为微秒量级，并保留运算结果。 |
| HCCL 通信 | 两个 rank 分别输入 1 和 2，AllReduce 后两端均为 3。每个 rank 的 Flight Recorder 均返回一条 collective 记录和一个进程组。 |
| MSProf 原生采集 | 对照镜像头文件编译 C++ 探针核对结构体大小和偏移。修复前任务表未生成；修复后 Level1 测试能读出 host_ops、collectives、tasks，包含 Reduce_Inline、Memcpy、Notify_Record、Notify_Wait。compact 记录的 count=2、data_type=4 与输入的两个 FP32 元素吻合。 |
| Web、MCP 与联邦 SQL | Web 首页与 MCP initialize 均返回 HTTP 200。在显式创建的非 libuv TCPStore 下，单机两进程查询 `global.python.torch_nccl_flight_record` 返回 rank 0、1。 |
| 退出与资源释放 | 首轮完整启动测试在退出时发生 SIGSEGV。按 TID 定位到 GC 采样线程，修正 GC 和设备采样线程的停机顺序，加入停止、重新启动回归测试。最终安装包连续三次完成训练、SQL、短窗口采集及正常退出。 |
| 自动化测试 | 268 项 Python 单测通过；全套 Python regression 在该环境 301 项通过、7 项跳过；HCCL shim 的 12 项 Rust 单测在构建机通过。跳过项包括 Megatron、vLLM 真实推理、Darwin 自动 mock 及三个 CUDA 硬件测试。 |

以下内容是历史测试摘要。公开仓库提供验证脚本，不含运行环境中的原始日志。

## 验收边界

1ascend 和官方 0.2.7 曾在默认 torchrun 上复现单成员问题，2ascend 的复测结果见上文。非 libuv 对照可用 `PROBING=0 python validation/ascend/run_federation.py` 运行。

本次硬件结论适用于单节点 910B2C 的这组软件版本。单机双 rank、SQL 契约和联邦查询代码的回归测试不能覆盖跨物理节点的 HCCL 网络、910C、aarch64、生产级模型或长时间稳定性。没有实测浏览器交互和运行中进程的 attach 路径。

上游 `nccl.proxy_ops` 与 `nccl.net_qp` 使用 NVIDIA 的 NCCL 插件事件。HCCL 可提供实测的算子、任务、通知和对端 rank；本次没有可用于逐字段核对 NCCL ProxyStep、QP 或逐阶段等待分解的同语义数据。因此依赖这些字段的 NCCL 专属诊断仍不能宣称与 CUDA 环境完全等价。常规 AllReduce 测试也不足以覆盖 MC2 和 context-id 表。

## 性能对照（1ascend）

在同一张 910B2C 上，以 batch 512、1024→2048→1024 的 FP16 MLP、SGD 和固定种子运行训练。每组执行 100 步，在组边界同步设备。每个进程预热 40 步，测量 9 组，每种配置启动 3 个独立进程。三种配置按轮换顺序运行。实测从独立安装路径加载上游 wheel 和交付 wheel，脚本对导入路径作了断言。

| 同卡训练配置 | 27 组步耗时中位数 | 三次进程内中位数，ms/步 |
| --- | ---: | --- |
| 已安装适配包，关闭模块探针 | 0.457 ms | 0.435、0.457、0.471 |
| 上游 0.2.7，在 NPU 上挂同样的模块探针 | 0.763 ms | 0.763、0.754、0.789 |
| 适配版，开启模块探针 | 0.713 ms | 0.718、0.717、0.700 |

两个开启探针的配置都使用 1% 步采样并启用 backward 采集。上游在 NPU 上走主机计时回退，适配包采集 NPU 设备事件及分配器数据。适配同时消除了 post hook 重复计算后丢弃的内存快照，并避免为解析并行角色而读取每个无关环境变量的值。九个进程的最终 loss 均为 0.055479153990745544。适配版相对同配置上游的中位步耗时下降 6.6%，相对关闭模块探针上升 56.0%。这个微型负载的对照不构成对大模型、任意采样率或跨机训练的性能保证。[测试脚本](benchmark.py)

两卡 4 MiB FP32 AllReduce 使用相同输入，预热 30 次后每组连续执行 100 次，在组边界同步并取两端耗时的较大值。按原生、加载 shim、加载 shim、原生的顺序启动四个作业，每种配置共 18 组。原生库为 0.23201 ms/次，加载 shim 为 0.23188 ms/次（中位数）。已从进程映射核验两种配置实际加载的库。两端同时启用 Level1 详细采集后，原生库为 0.23362 ms/次，加载 shim 为 0.23408 ms/次（+0.20%）。两次对照均测量通信循环，未计入 profiler 启停和 trace 导出。[测试脚本](hccl_benchmark.py)
