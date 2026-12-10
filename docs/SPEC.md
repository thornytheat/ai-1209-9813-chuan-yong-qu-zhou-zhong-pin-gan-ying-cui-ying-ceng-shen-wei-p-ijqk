# 数据契约与接口规范（SPEC）

## 1. 感应扫描记录契约（`JournalScanRecord`）

每条曲轴轴颈中频感应扫描遥测记录包含以下字段：

| 字段名 | 类型 | 约束与说明 |
| --- | --- | --- |
| `record_id` | `str` | 非空唯一采样标识；同一窗口内按规范排序去重 |
| `crankshaft_id` | `str` | 曲轴编号（如 `MAN-6S70MC-S01`） |
| `throw_id` | `int` | 非负曲拐编号（如 `1..6`） |
| `journal_kind` | `str` | 仅允许 `main`（主轴颈）或 `pin`（曲柄销） |
| `coil_zone` | `str` | 非空感应圈分区编号（如 `Z1-MAIN-FORE`） |
| `pass_index` | `int` | 非负感应扫描遍次 |
| `scan_ts_ms` | `int` | 扫描采样毫秒时间戳；须满足 `min_window_ms <= scan_ts_ms <= cycle_cutoff_ms` |
| `inductor_khz` | `float` | 中频电源频率（kHz），默认有效范围 `[0.25, 40.0]` |
| `spray_bar` | `float` | 淬火喷淋水压（bar），默认有效范围 `[0.0, 60.0]` |
| `pyro_temp_c` | `float` | 奥氏体化表面高温计温度（°C），默认有效范围 `[200.0, 1600.0]` |
| `thermal_grad_c_mm` | `float` | 轴颈表层热梯度（°C/mm），有限浮点数 |
| `target_depth_mm` | `float` | 目标或实测有效淬硬层深度（mm），有限浮点数 |
| `sample_weight` | `float` | 正实数采样权重；`<= 0` 时被剔除 |
| `slot_mode` | `str` | 仅允许 `active`、`air_cool`、`padding`、`disabled`；非 `active` 零贡献 |
| `spec_version` | `int` | `>= 1` 的工艺规格版本号，用于门控与累计器围栏校验 |

## 2. 数据库表契约（SQLite WAL）

### 2.1 `quench_specs`
存储工艺规格与模型/分片/校准检查点版本链：
- `spec_version INTEGER PRIMARY KEY`（单调递增，初始化为 `1`）
- `parent_version INTEGER NOT NULL`
- `event_kind TEXT NOT NULL`（`init` / `commit` / `retract` / `hold` / `rollback`）
- `target_rollback_version INTEGER`（仅回滚事件非空）
- `model_json TEXT NOT NULL`（序列化 `InductorModelState`）
- `shard_digest_json TEXT NOT NULL`（序列化 `CoilShardDigest`）
- `calibration_json TEXT NOT NULL`（序列化全局 `CalibrationState`，与模型/分片同检查点持久化）
- `is_active INTEGER NOT NULL`（任意时刻仅一条激活记录为 `1`）
- `created_at_ms INTEGER NOT NULL`
- `note TEXT NOT NULL`

### 2.2 `journal_commits`
存储幂等批次提交记录：
- `batch_key TEXT PRIMARY KEY`
- `payload_sha256 TEXT NOT NULL`
- `spec_version INTEGER NOT NULL REFERENCES quench_specs(spec_version)`
- `crankshaft_id TEXT NOT NULL`
- `active_count INTEGER NOT NULL`
- `global_mean_depth_mm REAL NOT NULL`
- `status TEXT NOT NULL`（`committed` / `retracted`）
- `fragment_json TEXT NOT NULL`
- `created_at_ms INTEGER NOT NULL`
- `retracted_at_ms INTEGER`

### 2.3 `crack_holds`
存储过热与裂纹风险隔离单：
- `hold_id INTEGER PRIMARY KEY AUTOINCREMENT`
- `batch_key TEXT NOT NULL`
- `record_id TEXT NOT NULL`
- `crankshaft_id TEXT NOT NULL`
- `throw_id INTEGER NOT NULL`
- `coil_zone TEXT NOT NULL`
- `spec_version INTEGER NOT NULL REFERENCES quench_specs(spec_version)`
- `pyro_temp_c REAL NOT NULL`
- `thermal_grad_c_mm REAL NOT NULL`
- `stress_score REAL NOT NULL`
- `stress_prob REAL NOT NULL`
- `reason TEXT NOT NULL`
- `status TEXT NOT NULL`（`active` / `superseded`）
- `origin TEXT NOT NULL`（`commit`：提交期硬隔离；`late_hold`：迟到隔离记录）

## 3. HTTP 接口契约

### `GET /healthz`
- 返回 `200 OK`：`{"status": "ok", "service": "crank_quench_depth", "active_spec_version": 1}`

### `GET /routes`
- 返回 `200 OK`：`{"routes": [{"method": ..., "path": ..., "summary": ...}, ...]}`

### `GET /api/v1/quench/specs`
- 返回 `200 OK`：包含 `active_spec_version`、`journal_mode`、`active_checkpoint`、`live_shard_zones`、`checkpoints`、`commits`、`active_crack_holds`。

### `POST /api/v1/quench/commit`
- 请求体：`{"batch_key": "...", "cycle_cutoff_ms": 1700000500000, "expected_spec_version": 1, "micro_batch_size": 4, "records": [...]}`
- 返回：首次提交返回 `201 Created`，相同 `batch_key` 且载荷一致的幂等重放返回 `200 OK`（`idempotent_replay: true`）；版本冲突或幂等载荷冲突返回 `409 Conflict`；字段校验失败返回 `400 Bad Request`。

### `POST /api/v1/quench/retract`
- 请求体：`{"batch_key": "...", "expected_spec_version": 2, "note": "..."}`
- 返回 `200 OK`：包含 `previous_spec_version`、`new_spec_version`、`already_retracted` 与更新后的 `checkpoint`。

### `POST /api/v1/quench/holds`
- 请求体：`{"batch_key": "...", "record_ids": ["..."], "expected_spec_version": 2, "note": "..."}`
- 迟到过热/裂纹隔离记录生效：受影响的旧校准在新单调 `spec_version` 下失效并重算，无关轴颈结果保持不变。
- 首次隔离返回 `201 Created`（含 `newly_held_record_ids`、`affected_record_count`、`unaffected_active_count`）；全部记录已隔离的幂等重放返回 `200 OK`（`idempotent_replay: true`）；未知批次或记录返回 `4xx`。

### `POST /api/v1/quench/rollback`
- 请求体：`{"target_version": 1, "expected_spec_version": 2, "reason": "..."}`
- 返回 `200 OK`：包含 `rolled_back_from`、`restored_from_version`、`new_spec_version`、`invalidated_batch_keys` 与恢复后的 `checkpoint`。

## 4. CLI 子命令规范

| 子命令 | 参数 | 输出格式 |
| --- | --- | --- |
| `demo` | `--sample <json>` | 结构化 JSON，含提交摘要、丢弃计数、一致率检验与激活版本 |
| `bench` | `--items N --batches B` | 结构化 JSON，含 `throughput_items_per_sec`、`p95_ms`、`peak_memory_kb` |
| `fault-replay` | `--items N` | 结构化 JSON，含六拓扑一致性明细、撤销/回滚隔离结果与线性内存探测点 |
| `serve` | `--host H --port P --db PATH` | 启动 `ThreadingHTTPServer` 监听指定地址与 SQLite 路径 |

## 5. 二期契约扩展说明

后续可在不破坏 v1 响应字段的前提下扩展：
- 为 `POST /api/v1/quench/commit` 增加可选 `alloy_grade` 字段用于多材质参数路由；
- 新增 `GET /api/v1/quench/holds` 按曲轴号与状态分页筛选隔离记录。
