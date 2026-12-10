> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# crank-quench-depth

船用大型曲轴中频感应淬硬层深微批分片聚合与数值对齐引擎（纯 Python 3.11 标准库实现）。

本工程面向船用低速柴油机大型曲轴（如 6S70MC 系列主轴颈与曲柄销）中频感应扫描淬火场景，对多感应圈分片（coil zone shards）采集的频率、喷淋压力、奥氏体化高温计温度及热梯度数据进行因果热循环过滤、偏移中心化标准化、双分量补偿分片归约、微批梯度累计、过热裂纹隔离门控以及 SQLite WAL 乐观锁版本账本管理，确保单条流式、微批、全批、乱序、多感应圈分片与含空冷/填充槽位输入在数值上严格一致。

## 本地运行与探测

本工程零第三方依赖，仅依赖 Python 3.11 标准库，可直接在宿主机执行单元测试与 CLI 探测：

```bash
# 运行标准库 unittest 全量测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 兼容 pytest 快捷执行
pytest -q

# 1) 样例曲轴热循环对齐与一致性诊断
PYTHONPATH=src python3 -m crank_quench_depth.cli demo

# 2) 吞吐、P95 延迟与峰值内存基准测试
PYTHONPATH=src python3 -m crank_quench_depth.cli bench --items 120 --batches 6

# 3) 六种分片拓扑数值一致性、迟到分片撤销与回滚版本隔离回放
PYTHONPATH=src python3 -m crank_quench_depth.cli fault-replay --items 36

# 4) 本地启动标准库 HTTP 诊断服务
PYTHONPATH=src python3 -m crank_quench_depth.cli serve --host 127.0.0.1 --port 8080
```

## 模块架构与核心职责

系统按无环有向依赖关系划分为七个独立业务子包（位于 `src/crank_quench_depth/`），跨模块仅通过公开契约（`contracts`）与服务门面（`service`）衔接：

| 子包目录 | 职责说明 |
| --- | --- |
| `journal_scan_in` | 主轴颈/曲柄销感应扫描接入、热循环因果时间窗截断、空冷/填充/禁用/哨兵槽位零贡献隔离、按曲拐-轴颈-感应圈规范排序 |
| `calibration_ledger` | 全局、结合律可合并的淬硬层深校准注册表：仅基于在册良件（已剔除隔离件）维护补偿加权矩与对数域热梯度配分，保证分批/分圈/乱序提交与干净整批严格同值，支持检查点持久化与历史恢复 |
| `case_depth_norm` | 感应频率、淬火喷淋压力与高温计温度偏移中心化精确标准化、零方差与空曲拐保护、极端热梯度安全权重缩放（Decimal 高精度诊断路径） |
| `coil_shard_merge` | 双分量 `(hi, lo)` 补偿对与按感应圈分区排序的规范归约器，保障任意切分/乱序一致及迟到分片精确抵消；奇偶校验 SHA 仅覆盖数值内容、不含单调围栏版本 |
| `inductor_grad_acc` | 淬硬层深预测模型微批梯度累计、有效全批归约后全局 L2 范数裁剪、扫频遍次学习率衰减与工艺规格版本围栏 |
| `crack_risk_gate` | 两阶段门控：先按原始物理阈值做与统计无关的硬隔离（过热轴颈不进入校准基线），再做全局软衰减/隔离；含极端热应力分值防上溢/下溢对数域归一化与过期规格版本拒绝 |
| `quench_wal_store` | SQLite WAL 持久化检查点账本（`quench_specs` 同点持久化模型/分片/校准、`journal_commits`、`crack_holds` 含 `origin` 来源），支持 `BEGIN IMMEDIATE` 乐观锁、幂等键、整批撤销、迟到隔离与单调版本回滚 |
| `hardness_verifier` | 单条/微批/全批/乱序/多感应圈/填充六拓扑数值对齐校验、故障回放验证与 `tracemalloc` 线性内存基线探测 |

顶层编排与接口层：
- `pipeline.py`：协调扫描接入、标准化、裂纹门控、分片归约、微批梯度步进及 WAL 账本事务，并在撤销或回滚后向全部下游状态模块同步单调版本围栏。
- `http_api.py`：基于 `http.server.ThreadingHTTPServer` 的无框架诊断控制 API。
- `cli.py`：提供 `demo`、`bench`、`fault-replay`、`serve` 四个子命令。

## HTTP 诊断与控制 API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务存活检查与当前激活工艺规格版本 |
| `GET` | `/routes` | 返回可用 HTTP 路由目录 |
| `GET` | `/api/v1/quench/specs` | 查询当前激活检查点、历史版本链、提交日志与活跃裂纹隔离单 |
| `POST` | `/api/v1/quench/commit` | 提交曲轴中频扫描批次（支持 `expected_spec_version` 乐观锁与 `batch_key` 幂等重放） |
| `POST` | `/api/v1/quench/retract` | 撤销迟到或异常的感应分片提交并精确抵消其分片贡献 |
| `POST` | `/api/v1/quench/holds` | 迟到过热隔离记录生效，失效受影响旧校准并重算，无关轴颈结果不变 |
| `POST` | `/api/v1/quench/rollback` | 回滚至历史检查点并递增单调围栏版本号，隔离过期下游累计器 |

## 后续演进方向（二期规划）

当前版本聚焦于单机单库标准库核心算法与数值对齐验证，二期可沿以下方向自然扩展：
1. **多工艺配方分段模型**：针对不同材质曲轴（如 42CrMo 与 34CrNiMo6）按钢种与轴颈直径维护独立的淬硬层深参数表与独立特征归一化基线。
2. **历史检查点快照压缩与归档**：当 `journal_commits` 累积至数万批次时，支持按曲轴号与热处理炉次生成压缩基线快照并归档已撤销历史分片。
3. **多通道热电偶校准漂移补偿**：在扫描接入层增加高温计发射率校准曲线与冷却液温度漂移标定接口，支持在线传感器标定系数热更新。

## 容器化部署（可选）

如需要在容器环境中运行 HTTP 诊断服务，可使用根目录提供的单服务配置（映射宿主机端口 `18432` 至容器 `8080`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18432/healthz
docker compose down
```
