# Probing-New · 分布式训练诊断与 Ascend 适配

在训练进程中用 SQL 查各个 rank 的性能数据，定位慢卡、通信等待、内存增长与卡住的训练步骤。人可以从 CLI 或 Web 调查，[Probing-Agent](https://github.com/banzhijiangshan/Probing-Agent) 可以通过同一套 MCP 读接口自主取证。

本仓库基于 [DeepLink-org/probing 的 v1.0alpha](https://github.com/DeepLink-org/probing/tree/1d8ea5fd12d2f25d9122555ff2aa99d3f76c04c8)，包版本沿用 `0.2.7`。保留原有 Git 历史与 [Apache-2.0 许可证](LICENSE)。下文区分上游已有能力和本分支的改动。

[双卡验证记录](validation/ascend/README.md) · [接口契约](probing/server/API.md) · [分布式查询](docs/src/design/distributed.zh.md) · [上游中文说明](README.cn.md) · [English upstream guide](README.upstream.md)

## 能做什么

| 入口 | 功能 |
| --- | --- |
| 训练进程 | 自动启动或按 PID 注入探针。查询 Python 调用栈、进程与设备、显存、训练步和模块，按需启用详细分析，支持 REPL、热点与时间线 |
| SQL | 用 DataFusion 检索进程内表，使用 `global.` 联邦视图或 `cluster_query` 扇出。按 `_rank`、`_host` 区分数据来源。支持自定义 Python `@table` |
| 分布式通信 | 检查集合通信、进程组和 Flight Recorder。NVIDIA 路径保留 NCCL 分析，Ascend 路径使用 HCCL、CANN 和 torch_npu |
| CLI 和 Web | 运行健康检查、慢 rank、长期掉队、阻塞、显存与通信技能。Web Investigate 可根据问题和页面上下文选择技能 |
| MCP | 提供表说明、技能发现和执行、本地与集群查询，可被外部 Agent 调用。无需部署模型即可使用 SQL 和诊断技能 |

## 这个分支改了什么

1. **NPU 计时与内存**。在设备上记录事件，接入 NPU 异步计时、分配器快照、模块采样和 REPL。复用原有字段，包括兼容表名 `python.cuda_memory`。调整采样线程退出顺序和重复快照。
2. **短窗口 profiler**。解析 torch_npu 时间线，区分 CPU 自耗时、硬件内核、通信与分析轨道，向现有热点查询提供数据。
3. **HCCL 采集**。修正 MSProf 记录解析、类型和任务名映射，补全 host ops、collectives 与 tasks，并随 Linux wheel 校验 shim。启用底层事件还需要 CANN profiling，见[接入步骤](validation/ascend/README.md)。
4. **默认 torchrun 成员登记**。合并 TCPStore 校验帧并检查响应，处理握手断连。修复双卡 AllReduce 成功却只有 rank 0 登记的已复现问题。
5. **MCP 工具派发**。修复初始化成功而工具调用返回 `-32601` 的路径，用真实工具调用覆盖回归测试。
6. **训练端按需采样**。通过[优化器采样窗口](docs/src/api-reference.zh.md#训练线程临时调采样)短时调整步率和层率，保留原生自适应与人工改动的优先权。修复调低步率时层率回到 100% 的问题。
7. **MCP 表结构**。修复 `describe_tables` 与 schema 资源的列类型查询，区分已登记的列和只有文档说明的列。

## 从源码构建

建议在与训练环境同架构的 Linux 容器中构建。准备 Git、Make、C/C++ 工具链、Rust stable、Python、pip 与对应版本的 PyTorch、torch_npu、CANN 和驱动。已有兼容运行时可以用 `--system-site-packages` 复用。直接从 PyPI 安装同版本号不能确保包含上述改动。

```bash
git clone https://github.com/banzhijiangshan/Probing-New.git
cd Probing-New
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
rustup target add wasm32-unknown-unknown
cargo install dioxus-cli --version 0.7.9 --locked
make frontend
make wheel
make install-wheel
PROBING=0 python -c "import probing, probing._core; print(probing.__file__)"
```

`make frontend` 生成嵌入式 Web 资源。`make wheel` 在 `dist/` 生成本机 wheel 并校验内容。换训练镜像时请选择相同架构的 wheel，不要混用旧构建。

## 在两张 Ascend 卡上跑通

以下命令应在已分配两个空闲逻辑设备的隔离容器中执行。先确认 `npu-smi info` 和 `torch.npu.device_count()`。测试程序会实际执行 HCCL AllReduce，查询成员、全局 Flight Recorder 和 MCP，并在完成后退出。

```bash
PROBING=2 PROBING_PORT=18216 PROBING_ADVERTISE_ADDR=127.0.0.1 \
  PROBING_MCP_ALLOW_WRITE=0 TORCH_HCCL_TRACE_BUFFER_SIZE=1024 \
  torchrun --nproc-per-node=2 validation/ascend/federation.py
```

应看到两端 `[2.0, 2.0]`，`FEDERATION [0, 1]`，`MCP list_cluster_nodes [0, 1]`，且查询 `nodes_queried=2`、`partial=false`，无失败成员或丢批。调度器预期成员数必须独立核对。仅凭查询成功无法排除某个 rank 从未登记。

要查看页面或接入 Agent，用自己的长时间运行入口替换 `train.py`。同机双卡示例只使用回环地址做节点通告，跨机需要设置各 peer 可达的地址。请在可信网络内使用，避免对公网开放诊断端口。

```bash
PROBING=2 PROBING_PORT=18216 PROBING_ADVERTISE_ADDR=127.0.0.1 \
  PROBING_MCP_ALLOW_WRITE=0 TORCH_HCCL_TRACE_BUFFER_SIZE=1024 \
  torchrun --nproc-per-node=2 train.py
```

- 训练期间在同机访问 `http://127.0.0.1:18216/`。远程作业可用 SSH 转发到自己的回环端口。
- `probing skill list` 列出[内置技能](python/probing/bundled_skills/catalog.yaml)。用 `probing -t <PID> skill run health_overview` 检查单进程，或 `probing -t <PID> skill run slow_rank --global` 做全局检查。按技能说明打开所需采集项。
- MCP 地址为 `http://127.0.0.1:18216/mcp`。只读工具有 `list_cluster_nodes`、`describe_tables`、`list_skills`、`plan_skill`、`run_skill`、`query` 和 `cluster_query`。`set_config` 与 `eval_python` 需要显式写授权。本项目的 Agent 接入示例不需要它们。
- 切换到 [Probing-Agent](https://github.com/banzhijiangshan/Probing-Agent) 根目录，运行 `python3 -m agent --url http://127.0.0.1:18216/mcp --expected 2 --format md`。要做训练阶段诊断或 V12 按需取栈，按其 README 注册对应的训练表。

## 验证与限制

```bash
cargo test --locked -p probing-store -p probing-hccl-profapi --lib
PROBING=0 python -m pytest tests/unit/probing/profiling/test_ascend_profile.py -q
PROBING=1 python -m pytest tests/regression/core/test_torchrun_cluster.py tests/regression/spec/ -q
```

Python 回归需要已安装的本分支 wheel 和[测试依赖](tests/README.md)。[双卡记录](validation/ascend/README.md) 列出了历史镜像、版本、测试范围和性能对照。通信循环的开销、模块采样的额外步时、SQL 延迟是不同指标。单机短测无法保证任意集群与模型的吞吐。

HCCL 没有经逐字段验证的 `nccl.proxy_ops` 或 `nccl.net_qp` 同义数据。依赖 NCCL ProxyStep、QP 或等待细分的技能仍有平台限制。跨机网络、生产模型、长期稳定性需单独验证。
