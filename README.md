[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# ScriptAssistant（剧本助手）

一句话：**把一段灵感变成一份可以开工的漫剧包**。灵感 → 剧本（多版本留痕）→ 分镜 → 角色卡澄清 → ComfyUI 出图 → 一键导出 zip。

- 后端：FastAPI 8800 + SQLAlchemy 2 async + MySQL（9 表），LLM 可在设置页配置（默认 DeepSeek `deepseek-flash`，`.env` 兜底）
- 前端：Vite + Vue3 + pinia，端口 5173，三栏工作台（对话创作 / 剧本·分镜 / 角色卡·资产）
- 出图：本地 ComfyUI（可选，离线有 dry_run / 手动导入兜底）

## 快速启动

```bash
# 1) 后端（先配好 backend/.env，见下表）
cd backend
uv sync                     # 首次安装依赖
uv run uvicorn app.main:app --port 8800 --reload

# 2) 前端
cd frontend
npm install                 # 首次；若 vite 起不来：npm install-scripts approve esbuild && npm rebuild esbuild
npm run dev                 # 打开 http://localhost:5173（127.0.0.1 也可）

# 3) 本地 ComfyUI（可选，出图才需要）
# Comfy Desktop 启动在 127.0.0.1:8188；模型清单走「工坊」或直接用已验收模板 workflows/*.json

# 4) 零成本走查（不打真实 LLM）：起一个指向 mock 的后端实例（8801），主服务 8800 不受影响
cd backend && uv run uvicorn scripts.mock_llm_server:app --port 9999   # :9999 假 LLM
cd backend && LLM_BASE_URL=http://127.0.0.1:9999/v1 LLM_API_KEY=mock uv run uvicorn app.main:app --port 8801
# 浏览器走查：cd frontend && VITE_API_TARGET=http://127.0.0.1:8801 npm run dev；走完关掉两个进程即可，.env 不用改
```

测试（全程零成本，不碰真实 LLM / ComfyUI）：

```bash
cd backend && uv run pytest -q        # 当前 250 passed / 250
```

## 一键导入样例数据

不用自己跑 LLM、不用装 ComfyUI，clone 下来就能看到完整链路长什么样。仓库自带一份
可直接入库的样例数据：**项目 + 5 版剧本 + 12 场景 + 48 分镜 + 7 角色卡 + 46 资产
+ 13 次澄清会话 + 193 条 agent 对话日志 + 4 份项目工作流**。

```bash
cd backend
uv run python scripts/seed_demo.py     # 导到独立库 script_assistant_demo，不碰你 .env 里的库
```

然后用这个 `DATABASE_URL` 启动后端就能浏览：

```
DATABASE_URL=mysql+asyncmy://root:123456@127.0.0.1:3306/script_assistant_demo?charset=utf8mb4
```

样例图（缩略版，46 张）在 `backend/data/assets/demo/`，详情见
[backend/seed/README.md](backend/seed/README.md)。

## 配置（backend/.env）

| 键 | 说明 |
|---|---|
| `DATABASE_URL` | MySQL 连接串（asyncmy 驱动；库表首次启动自动创建并幂等补列） |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | DeepSeek 官方 = `https://api.deepseek.com`（不带 /v1）+ `deepseek-flash`；**设置页保存的模型配置优先，.env 仅兜底** |
| `LLM_CONTEXT_WINDOW` | 上下文窗口（tokens，默认 1000000），设置页可改，前端占用环使用 |
| `COMFYUI_BASE_URL` | 本地 ComfyUI 地址（不出图可不配） |
| `COMFYUI_MODELS_DIR` | 模型库目录（工坊探测/下载用） |
| `HF_ENDPOINT` | 模型下载镜像（默认 hf-mirror；Civitai 本机不可达） |

> LLM 花费红线：开发与验证一律走 mock；真实调用前先报次数与预估费用（详见 docs/05 与 README 同级约定）。

## 文档索引（docs/）

| 文档 | 内容 | 什么时候读 |
|---|---|---|
| [00-文档规范](docs/00-文档规范.md) | 文档怎么写、事实源原则 | 新会话开工前 |
| [01-架构设计](docs/01-架构设计.md) | harness 定性、六步流程、边界表、阶段状态 | 想理解整体设计 |
| [02-数据库设计](docs/02-数据库设计.md) | 9 表结构与变更记录 | 改表/排障 |
| [03-ComfyUI对接](docs/03-ComfyUI对接.md) | 协议层/工坊/模板对接细节 | 出图相关问题 |
| [04-接口文档](docs/04-接口文档.md) | 全部 API 契约（SSE 事件序列、错误码） | 对接/联调 |
| [05-迭代记录](docs/05-迭代记录.md) | 每轮做了什么/验收数字/遗留（**新会话先读最新一条**） | 开工/复盘 |
| [06-测试文档](docs/06-测试文档.md) | 测试策略、用例清单、环境坑（防复发） | 写测试/踩坑先查 |
| [07-代码导读](docs/07-代码导读.md) | 读码顺序 + 六步/出图/导出链路运作逻辑 | 想快速看懂代码 |
| [08-剧集要素调研](docs/08-剧集要素调研.md) | 分镜执行字段调研依据 | 了解字段来源 |
| [09/10-P3/P4 实施方案](docs/) | 两轮实施的方案与验收记录 | 回溯实施决策 |
| [deliveries/](docs/deliveries/) | 每阶段交付说明（实跑数字、遗留坑） | 快速了解阶段产出 |

## 目录

```
backend/     FastAPI 应用（app/routers 服务层、tests/ 250 条、workflows/ 出图模板、scripts/ 工具脚本、seed/ 样例数据）
frontend/    Vue3 工作台（src/views 两页面、src/components 三栏、src/stores 状态、src/api SSE 解析）
docs/        全部设计与实施文档（事实源在代码，文档是同步快照）
output/      验收归档（缓存命中日志等）
```

## 已知坑（先查 docs/06 再动手）

本机 Privoxy 代理会劫持 127.0.0.1 请求（LLMClient 已自动绕过）；JSON 列浅拷贝原地变异会让 UPDATE 被吞（必须 deepcopy）；SSE data 只能编码一次；npm 拦 esbuild postinstall；Vite 7 默认只绑 IPv6（已用 host:true 双栈修复）。
