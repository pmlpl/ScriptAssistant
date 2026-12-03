# 样例数据（seed）

这里放的是一份**可直接入库的样例数据**，让 clone 下来的人不用自己跑一遍 LLM、
不用装 ComfyUI，就能看到完整的六步链路长什么样。

## 用法

```bash
cd backend
uv run python scripts/seed_demo.py
```

默认导入到**独立库** `script_assistant_demo`，不会碰 `.env` 里配置的业务库。
导入完用这个 `DATABASE_URL` 启动后端就能浏览：

```
DATABASE_URL=mysql+asyncmy://root:123456@127.0.0.1:3306/script_assistant_demo?charset=utf8mb4
```

常用参数：

| 参数 | 作用 |
|---|---|
| `--reset` | 清空 demo 库全部表后重导（demo 库是本脚本专用库，整库清空） |
| `--into-current` | 导到 `.env` 里配置的库，而不是独立 demo 库 |

## 内容清单

数据源是 `demo_project.json`（抽自真实运行的一号项目「远城合租」，已脱敏）：

| 内容 | 数量 | 说明 |
|---|---|---|
| 项目 | 1 | 含 `style_config`（日系漫剧画风锚点） |
| 剧本版本 | 5 | v1~v5，完整正文，可看版本留痕 |
| 场景 | 12 | 带 `visual_prompt`（空间/光线/道具锚点） |
| 分镜 | 48 | 带 `image_prompt_en` 英文出图 tag、景别/运镜/时长/转场/音效 |
| 角色卡 | 7 | 带 `anchor` 锚点串、`props` 道具、负向提示词、基准图引用 |
| 资产 | 46 | 32 镜头图 + 13 角色图 + 1 工作流样图，指向 `backend/data/assets/demo/` |
| 澄清会话 | 13 | agent 的 clarify 回路（问答 + 状态机） |
| 对话日志 | 193 | 完整的 agent 对话流水，含 usage / 版本 / 状态元数据 |
| 出图工作流 | 4 | 项目私有工作流（含 P10 dynamic_mask 双人锁脸） |

> 5 份**全局**工作流不在这里 —— 应用启动时会自动从 `backend/workflows/*.json`
> 导入成全局资产（`app/services/workflow_assets.py: seed_from_files`），不用重复塞。

## 脱敏说明

导出会**整表排除** `app_settings`，因为该表存着用户保存的 LLM 配置，
里面包含 `api_key`。LLM 配置只应该来自 `.env` 或设置页，绝不能进版本库。

图片做了等比缩小（长边 ≤720）再转 JPEG，原图 102MB → 仓库里约 5.6MB。

## 文件

```
backend/
  seed/
    demo_project.json     # 样例数据本体（UTF-8，JSON）
    README.md             # 本文件
  scripts/
    seed_demo.py          # 入库脚本（幂等，可重复跑）
  data/assets/demo/       # 样例图（缩略版 JPEG）
```
