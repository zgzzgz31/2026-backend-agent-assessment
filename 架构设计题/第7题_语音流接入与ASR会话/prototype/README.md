# 第 7 题可运行原型：硬件主板语音流接入与 ASR 会话网关

本目录是 [第7题_硬件主板语音流接入与ASR会话设计.md](../第7题_硬件主板语音流接入与ASR会话设计.md) 的单机可运行验证原型，独立隔离于工作区其他代码。

## 目录结构

```text
prototype/
├── pytest.ini                      # 独立测试配置（阻断向上读取上级 pyproject.toml）
├── requirements.txt                # 极简依赖（FastAPI / Uvicorn / WebSockets / PyJWT / Pytest）
├── voice_gateway/
│   ├── protocol.py                 # 40 字节 Big-Endian 二进制头 + RFC 9562 UUIDv7 + HMAC 规范串
│   ├── buffers.py                  # 定长乱序窗 PendingWindow[W] + 有界 RingBuffer[B] + TTL 缓存
│   ├── store.py                    # SQLite（默认 :memory:，文件库开启 WAL + BEGIN IMMEDIATE）槽位互斥、唯一落库与 Outbox 原子领取
│   ├── asr_and_dialogue.py         # Mock 流式 ASR 引擎 + 己方投递适配器 (Fast-Path / 原子领取 / UNKNOWN 止损) + Mock 对话服务
│   ├── turn_manager.py             # 单轮状态机、合并延迟 ACK、rwnd 背压、VAD 截止、空闲与残缺超时防误投、ASR 超时熔断、RESUME 与在途 PLAY 路由
│   ├── app.py                      # FastAPI 服务：首页演示台、/api/demo/*、/v1/devices/auth、/v1/voice、/ws/monitor
│   ├── demo_runner.py              # 5 个一键演练场景后端驱动器（复用模拟硬件协议客户端）
│   ├── device_client.py            # 本地 HTTP + WebSocket 硬件模拟器客户端（pytest 与演示台共用）
│   └── static/
│       └── index.html              # 零依赖原生三栏可视化演示台（含 A/B 问内核实时透视）
└── tests/
    └── test_voice_gateway.py       # 单元测试 + 验收场景 + 边界回归测试（共 25 项） + 5 场景演示台端到端测试
```

## 验证范围与原型边界

* 默认 `GatewayRuntime` 使用内存 SQLite（`db_path=":memory:"`），仅在传入文件型路径时开启 `WAL`（见 `app.py`、`store.py`）。
* 本地自动化测试基于真实本地 HTTP/WS 协议栈与 Mock ASR、Mock 对话服务，用于验证协议编解码、帧序重组、背压唤醒、断网恢复、VAD 截止、残缺超时不入下游、在途播报重连路由和原子领取状态流转。
* 真实语音识别准确率、磁盘持久化崩溃恢复、跨节点后台补偿与生产端到端时延不在本原型实测范围内。

## 快速运行

### 1. 启动服务并打开浏览器可视化演示台

```bash
cd "架构设计题/第7题_语音流接入与ASR会话/prototype"
python -m uvicorn voice_gateway.app:app --host 127.0.0.1 --port 8000
```

启动后浏览器打开 **`http://127.0.0.1:8000`**，即可看到三栏实时内核演示台：
* **左侧**：5 个一键场景按钮（① 正常全链路说话、② 乱序+重复+丢包 NACK、③ 断网续传+旧 `epoch=1` 幽灵包拦截、④ 并发 `DEVICE_BUSY`+跨连接无死锁重试、⑤ 背压 `rwnd=0` 唤醒+`UNKNOWN` 止损）+ 权威 DB 槽位表 `device_slot`；
* **中间**：实时流式识别文本、对话服务调用次数校验（`= 1`）、ASR 实收帧序检验条、协议交互时间线；
* **右侧（A/B 问内核透视）**：轮次状态机、`sentSeq / nextSeq / epoch / rwnd` 仪表盘、`Pending[W=10]` 乱序槽位格子矩阵、`RingBuffer[B]` 水位条。

### 2. 运行全量自动化验收测试

```bash
cd "架构设计题/第7题_语音流接入与ASR会话/prototype"
python -m pytest
```

* 健康检查：`GET http://127.0.0.1:8000/health`
* 内部状态快照：`GET http://127.0.0.1:8000/debug/state`
* 设备鉴权：`POST http://127.0.0.1:8000/v1/devices/auth`（预置设备：`dev_10001 / SN20260001 / secret_dev_10001`）
* 语音接入：`WS ws://127.0.0.1:8000/v1/voice`（携带 `Authorization: Bearer <token>`）
* 只读内核监控流：`WS ws://127.0.0.1:8000/ws/monitor`
