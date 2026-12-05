# ComfyUI 对接

> 版本: v0.5 | 最后同步: 2026-12-02 | 对应代码: P6.2（导出界面工作流） | 状态: 有效
> 事实源：`backend/app/comfy/`、`backend/app/forge/` 与 `backend/workflows/*.json`。实施方案与用户决策见 docs/09。

## 前置条件

- 本机运行 ComfyUI（桌面端启动后本身就是 API 服务器，无需额外插件），默认地址 `http://127.0.0.1:8188`，`.env` 可配 `COMFYUI_BASE_URL`。
- 出图能力完全由 ComfyUI 侧的工作流和模型决定，本项目**只负责组装提示词、提交、取图**。
- `.env` 新增（P3）：`COMFYUI_MODELS_DIR`（工坊下载落这里）、`HF_ENDPOINT`（默认 hf-mirror）、`CIVITAI_TOKEN`（可空）；P7 新增 `COMFYUI_DIR`（ComfyUI 安装目录，装节点包用）。

## 本机实探（2026-12-01）

| 项 | 实测 |
|---|---|
| ComfyUI | 0.47.0（Comfy Desktop standalone；2026-12-02 为省 C 盘重装到 D 盘，模型库随之迁到 D 盘独立目录），节点以 /object_info 实测为准 |
| GPU / RAM | RTX 3060 Laptop **6GB** VRAM / 32GB RAM → **lite 档**（SD1.5 / SDXL 均可跑） |
| 模型目录 | 由 `COMFYUI_MODELS_DIR` 指定（Comfy Desktop 默认在用户数据目录，如 `<Comfy-Desktop>/ComfyUI-Shared/models`，换盘安装后按 instance-model-paths yaml 的 base_path 填） |
| 模型源 | HF 官方直连超时，hf-mirror 可达；**anything-v5（diffusers 目录）** 与 **animagine-xl-4.0（单文件 6.46GB）** 均已实测 ungated 可拉 |

## 对接方式（HTTP API，官方内置）

```
POST {base}/prompt                      提交工作流（API 格式 JSON）→ prompt_id
GET  {base}/history/{prompt_id}         轮询：{} = 还在队列；{id:{outputs,status}} = 结束
GET  {base}/view?filename=&subfolder=&type=   取图片字节
GET  {base}/system_stats / /queue / /object_info / /models/{folder}
POST {base}/interrupt
```

封装在 `app/comfy/client.py::ComfyClient`：本机地址自动 `trust_env=False`（Privoxy 坑），异常统一为 `ComfyOffline`（连不上 → 503 "ComfyUI 未就绪"）/ `ComfyJobError`（执行失败 → 502）/ `ComfyError`。`wait()` 轮询 history 直到结束。

出图节点用 **PreviewImage（type=temp）**，不往用户 ComfyUI output 目录堆图；harness 取字节后自己落 `data/assets/{project_id}/`。

## 分层铁律

| 层 | 认什么 | 不认什么 |
|---|---|---|
| `app/comfy/`（client / templates / validator） | JSON、节点、字节 | 项目、角色、镜头 |
| `app/forge/`（catalog / decider / builder / downloader / forge） | 硬件、模型、节点图 | 项目、角色、镜头 |
| `app/services/prompt_factory.py` + `image_service.py` | 角色卡、镜头、画风、模板名 | 节点图怎么连 |

## 工作流模板

存放：`backend/workflows/*.json`，格式 `{name, kind, hardware_tier, created_at, decision, default_negative, workflow}`。

**模板不是人工预置的**：由 `forge/builder.py::build_txt2img(decision)` 确定性生成（带占位符），在工坊真出样图、用户验收 OK 后才 `save_template` 落盘；同名覆盖。出图时 `templates.render()` 替换占位符后提交。

### P8 角色参考图注入（IP-Adapter）

模板里不预置 IP-Adapter 节点，而是**渲染后动态注入**（参考图每个角色不同）：

```
LoadImage(参考图) → IPAdapterUnifiedLoader(PLUS FACE (portraits)) → IPAdapterAdvanced → 采样/修脸节点的 MODEL
```

- 参考图经 ComfyUI 官方 `POST /upload/image` 放入 input 目录，`LoadImage` 用它返回的文件名。
- 依赖：`ComfyUI_IPAdapter_plus` 节点包、`models/ipadapter/ip-adapter-plus_sdxl_vit-h.safetensors` 与 `ip-adapter-plus-face_sdxl_vit-h.safetensors`、`models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors`。
- **CLIP Vision 文件名必须是 `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors`**（HF 原始文件叫 `model.safetensors`，插件按固定名匹配，不改名会报 `ClipVision model not found`）。
- 参考图要求：单人、正面、干净背景。三视图拼贴稿会把白底当画风、把拼贴边界当构图，出图被洗色并长出竖条。

### P9 助手自主决策层（环境探查 / 读工作流 / 查节点 / 提交自构图）

P8 之前，助手只能按「模板 + 参数」出图；P9 给它四个新工具，让它自己看环境、自己读工作流结构、自己重排并提交一份自构的 API 图。

| 工具 | 读/写 | 事实源 | 返回 |
|---|---|---|---|
| `inspect_environment` | 只读 | `/system_stats` + `/object_info` 各 Loader 枚举 + `custom_nodes` 目录 + 库里工作流/角色参考图 | GPU/显存/模型清单/节点包/当前工作流/能做什么+缺什么 |
| `read_workflow` | 只读 | 工作流资产图 或 磁盘模板图 | **结构摘要**：节点 id / class_type / 每个输入是「连到哪个节点」还是「字面值」+ 结构标记；传 `node_id` 可单查一个节点 |
| `list_nodes` | 只读 | `/object_info` | 关键词过滤后的 class_type + 必填/可选输入名 + 输出名（不传关键词只给分类统计） |
| `submit_workflow` | **可写** | 自构 API 图 | 跑一次（约 120-150 秒），成功存成**新**工作流资产 + 图片；失败回传 `node_errors` |

实现：`app/comfy/inspect.py`（协议层只读事实）+ `app/services/environment_service.py`（业务编排）。

**为什么不直接给全量 JSON**：一份 `hires_regions` 图有 20+ 节点，全量进上下文会挤掉对话；摘要 + 按节点单查是刻意设计。

#### 模型清单只能从枚举取

`/models/{folder}` 只认顶层目录——`ultralytics/bbox` 这种子目录直接 404。所以模型清单一律从各 Loader 节点的枚举里读（`CheckpointLoaderSimple.ckpt_name`、`UltralyticsDetectorProvider.model_name`…），两种下拉形状都要认：

- 经典枚举 `[["a.pt","b.pt"]]`
- COMBO 枚举 `["COMBO", {"options": []}]`（新版 ComfyUI 的下拉；空 options = 没装这类模型）

#### 检测模型必须落在 ComfyUI **实例**目录

实机日志（Impact Subpack 启动时打的）：

```
[Impact Subpack] ultralytics_bbox: <ComfyUI 安装目录>\models\ultralytics\bbox
```

它只注册了**实例目录**（这套 ComfyUI 没有 `download_model_base`），共享目录那份不会被扫到——P7 下到共享目录的 `hand_yolov8n.pt` 就是「装了但 ComfyUI 认不出」。因此 `installs._model_dest_dir()` 规定：`ultralytics/*` 落 `COMFYUI_DIR/models/`，其余模型目录（checkpoints / loras / ipadapter / clip_vision）走共享目录 `COMFYUI_MODELS_DIR/`。

**模型文件不用重启 ComfyUI**：`folder_paths.get_filename_list()` 按目录 mtime 失效缓存，文件落盘后下一次 `/object_info` 请求就能枚举到（新装**节点包**才必须重启——ComfyUI 只在启动时扫 `custom_nodes`）。

#### submit_workflow 的五道护栏

1. **只新建**：永远新建一份资产（同名会被拒），不改任何已有/启用中的模板；新建即 `draft`，要不要启用由模型显式调 `activate_workflow`。
2. **提交前校验**：用 `app/comfy/validator.py` 对照实机 `/object_info` 校验（节点存在 / 必填项 / 连线槽位与类型 / 枚举值 / 数值范围），不合法不提交。
3. **节点白名单**：`class_type` 必须在实机 `/object_info` 里（ComfyUI 对不存在的节点也返回 200 + 空对象，所以只能看返回体）。
4. **占位符拦截**：底稿的图带 `{{prompt}}/{{seed}}/{{width}}/{{height}}`，不填实值直接拦下（seed/尺寸要整数，ComfyUI 校验会拒）。
5. **失败回传 `node_errors`**：400 的 `node_errors` 结构化带回；执行期错误给 `{node_id, node_type, message}`。

出图额度沿用 `MAX_GENERATIONS_PER_TURN = 3`（`submit_workflow` 真出图，计入额度）；工具轮沿用 `MAX_TOOL_ROUNDS = 8`。

#### 参考图自动补传

自构图里 `LoadImage` 的 `image` 写 `char_{角色id}_{资产id}.png`（`inspect_environment` 的 `comfy_input_name` 给的就是它），`submit_workflow` 会在提交前把对应资产上传到 ComfyUI input 目录——底稿资产还没上传过时也能直接跑。

### P11 portrait 守卫（参考图必须忠实于角色卡）

锁脸的前提是**参考图就是那个人**。参考图一旦跑偏，锁的就是另一个人——所以 portrait 的提示词要「守」着角色卡：

| 守卫 | 做法 | 实测踩过的坑 |
|---|---|---|
| 发色 | **正向**加 Danbooru 式独立 tag（`black hair`），放在提示词最前面 | 负面挡颜色会**反向触发**：挡 brown 出棕发、挡 blonde 出金发、挡 white 出白发 |
| 发型长度 | 负面挡冲突长度（短/及肩/长分别处理） | CLIP 不认 "waist-length hair"，真正起作用的是 "long hair" |
| 画风 | 正向加 `anime screencap, soft shading`，负面加 `photorealistic, 3d render, thick painting` | 参考图跑成厚涂写实 → IP-Adapter 把这套画风整张带进镜头图 |
| 构图 | 正向加 `headshot, face closeup, bust shot, facing front`，负面加 `full body, full length, standing, side view`；角色卡里的体型/腿/鞋词要**剥掉** | 角色卡里的「1.78m tall / slim figure」把 portrait 拉成全身像，脸太小没法当参考 |
| 人数 | 负面加 `multiple people, two people, duplicate, twin, split image` | "symmetrical face" 会被 CLIP 理解成「两个对称的人」→ 出了双人构图 |
| 背景 | 负面加 `complex background, gradient background, yellow background, outdoors` | 暖光 + 驼色外套 → 黄绿背景 |

**三条反直觉的经验**（都写在 `prompt_factory._hair_guard` 的注释里）：

1. **负面里不能出现任何颜色词**——CLIP 的负面绑定不稳：为了「黑发角色不许白发」而挡 white/silver/gray，结果林川出了白发线稿；挡 brown 出棕发、挡 blonde 出金发。颜色只能靠**正向**的 Danbooru tag 强化。
2. **`clean lineart` 会把画风变成黑白线稿**——压写实靠 `photorealistic / 3d render / thick painting`，不靠 clean lineart。
3. **中文负面词会被整条丢弃**——`english_tags` 只保留纯 ASCII；中文负面词等于没写，模型收不到任何约束（P11 把三个角色的中文负面词转成了英文）。

另外：角色提示词生成（`SYSTEM_CHAR_PROMPT`）现在明确要求 `negative` 必须是纯英文，从源头堵住这个问题。

### P10 dynamic_mask 模式（按人分块的动态 mask + 区域 IP-Adapter）

P8 留下的「双人同图锁两张脸」在 P10 有了确定性的解法：**不是让模型手搓图，而是给 builder 加一个模式**（`forge/builder.py::build_dynamic_mask`）。

它把两件事同时换掉：

| P8 的做法 | 为什么不行 | dynamic_mask 的做法 |
|---|---|---|
| 两组参考串在一条 MODEL 链上（`IPAdapterAdvanced` 链式） | IP-Adapter 是**模型级**条件，两张参考互相稀释（男主修好、女主被带跑） | 每张参考图带**自己的 mask** 走 `IPAdapterRegionalConditioning` → `IPAdapterCombineParams` → `IPAdapterFromParams`（逐张应用，各自的注意力只在自己那块区域） |
| 固定左右半幅 `attn_mask` | 在已经切开的画布上再切一次，跨中线的人物被切碎（崩坏 + 重影） | mask 来自**人物检测框**（yolov8n.pt 的 person 类），跟着人走，不切人 |

关键节点链：

```
40 UltralyticsDetectorProvider(bbox/yolov8n.pt)
41 BboxDetectorSEGS(threshold, dilation)         ← 框出每个人
42 ImpactSEGSLabelFilter(labels="person")        ← 只留人
43 ImpactSEGSOrderedFilter(target="x1", order=False)  ← 按画面从左到右排序
44/45 ImpactSEGSPicker(picks="1"/"2")           ← 1-based；越界静默跳过
46/47 SegsToCombinedMask                          ← 每人一块 mask
48/49 LoadImage(参考图) → 50 IPAdapterUnifiedLoader(PLUS FACE)
51/52 IPAdapterRegionalConditioning(image=各自参考图, mask=各自 mask, positive=各自那一半的角色文本)
53 IPAdapterCombineParams → 54 IPAdapterFromParams → MODEL
```

**参考图 ↔ 人的对应是确定的**：靠 `ImpactSEGSOrderedFilter` 的 `target="x1"`（按左边框排序 = 画面从左到右），
不靠检测返回顺序；参考图顺序 = 画面从左到右 = `prompt2`（左半）/`prompt3`（右半）的角色顺序。

**两段采样**：

1. 阶段 1 = `hires_regions` 那套（左右分栏区域采样，P4.9 验证过：单条 conditioning 写两个角色只会画一个）→ 出基础图；
2. 阶段 2 = 以阶段 1 的**高清 latent** 为底，`denoise≈0.4` 低强度重采样，正向 = 全局提示词 + 每个人「自己的区域文本 × 自己的 mask」。

`IPAdapterRegionalConditioning` 同时做两件事：文本 conditioning 按该人的 mask 加权（`conditioning_set_values` 写 mask），
IP-Adapter 的注意力也只在该人区域（`attn_mask` 逐图生效）。

**依赖与坑**：

- 需要 `models/ultralytics/bbox/yolov8n.pt`（通用 COCO 模型，含 person 类）——**必须落 ComfyUI 实例目录**（见上文）。
- **ultralytics ≥8.3 的模型需要 `omegaconf`**（P10 实机：节点报 `No module named 'omegaconf'`）。
  adetailer 的老模型（face/hand_yolov8）不需要，所以 P6.1 装完 Impact Pack 没暴露这个坑。补装：`pip install omegaconf`（254KB，纯 Python，不用重启 ComfyUI）。
- 图里 `LoadImage` 引用的参考图是**烘进图里**的（`char_{角色id}_{资产id}.png`），提交前由 `image_service.upload_graph_ref_images()` 补传到 ComfyUI input；图里已经有 IP-Adapter 节点时，P8 的 `inject_character_ref` 不再叠加（否则变成两条参考链）。

### P12 本地生视频（Wan 2.1）——**P14 已整体撤出**

P12 曾用 ComfyUI 原生 Wan 2.1 Fun Camera 1.3B 打通「静帧 → 运镜 → mp4」（6GB 靠 dynamic VRAM loading 顶住，单镜 2 秒 / 185 秒出片）。**P14 起本地视频整体从产品撤出**（动态漫画成片 + Wan 单镜都删了）：6GB 显存每镜只有 2 秒，拼起来仍是动态漫画，不是能用的视频；产品边界收为**做到生图**。

**现在视频走哪**：不生成本地视频，改为导出**视频平台素材包**——`POST /projects/{id}/export` 包内的 `video_prompts.json`（逐镜首帧图 + 画面/运镜提示词 + 负面 + 时长），直接喂即梦 / 可灵 / LibTV 这类图生视频平台，由平台出片。运镜（分镜表 `camera_move`）映射为平台英文短句（推→slow push in / 移→tracking shot …），见 `services/exporter.py::_motion_prompt`。

> 历史实现（Wan 节点链 / ffmpeg 拼接的 AAC 累积坑 / `asyncio.to_thread` 假死坑）都在 git 历史的 `video_service.py` / `build_dynamic_video` 里，需要时可翻回。已下载的 Wan 模型（13.34GB）不再被产品引用，可手动清理腾盘。

### 占位符约定（2026-12-01 P3 统一，原 docs/01 `{{w}}/{{h}}` 作废）
| 占位符 | 含义 | 替换类型 |
|---|---|---|
| `{{prompt}}` | 正向提示词（模板质量前缀 + 业务拼接） | 字符串 |
| `{{negative}}` | 负向提示词（模板默认负向 + 角色负向） | 字符串 |
| `{{seed}}` | 随机种子（落 assets.seed 便于复现） | 整值 → int |
| `{{width}}` / `{{height}}` | 尺寸（来自 decision） | 整值 → int |

缺参 / 未知占位符 / 渲染后残留 → `ValueError`，不合法不出手。

## 工作流工坊（workflow_forge）

```
探测硬件(/system_stats: VRAM/RAM) → 定档位（≥12G mid / 其余 lite，catalog.hardware_tier）
  → 探测本地模型(/models/*) 与清单对照
  → 缺模型 → 下载(HF 镜像断点续传；Civitai 无 token 返回 needs_token)
  → 决策：RuleDecider（档位表，零成本）| LLMDecider（DeepSeek，用户点名才调）
  → builder 确定性生成节点图 → render → 对照 /object_info 校验（节点/必填/连线/枚举）
  → 真出样图 → 用户验收
      OK → POST /comfy/forge/templates/accept 存为命名模板
      不OK → feedback 带着不满，换 decider=llm 调参重出
```

### 关键设计

- **LLM 不手写 JSON**：`decider` 只产 `DecisionSpec`（模型/分辨率/采样参数/质量前缀/负向/理由），节点图由 `builder` 代码组装。
- **只用真实存在的资源**：节点以 `/object_info` 为准（`validator.py` 四类校验），模型以本机 `/models/*` + 清单为准；`_finalize` 会拒绝选了本地不存在模型 / 不可用采样器的决策。
- **硬件档位**：VRAM ≥12G → mid（SDXL/FLUX 量化版清单占位，未核实）；否则 lite（SD1.5 / SDXL 均可，SDXL 在 6G 上单图 40-50 秒）。
- **模型下载**：`downloader.py` 自实现 httpx Range 续传（`.part` 半成品续传、按 API size 校验），远端走系统代理；下载落 `COMFYUI_MODELS_DIR/{folder}/{model_path}`，完成后核实 ComfyUI 已识别。
- **验收即质量门**：样图不过用户这关，模板不入库；验收后样图自动清理。

## 提示词拼接规则（`services/prompt_factory.py`，业务层）

- **只留英文词条**（P4.9 起）：CLIP 是英文训练的，中文（含负向"女性化/长发"、纯中文画风）切成碎片只占额度添噪。appearance_prompt「中文 + 英文 tag」按逗号切词条只留 ASCII；画风锚点串同理；中文描述留在库里给人看。
- **多角色**（P4.9）：角色之间用 `BREAK` 分段（ComfyUI 原生分段编码）防身份串味，并按人数补 `2people, 1girl, 1boy` 标签；双人镜头走区域模板（左右各半画布，`ConditioningSetArea` strength 0.75）。
- **角色图**：appearance_prompt 英文词条 + 三视图 tag（`character sheet, multiple views, front/side/back view, full body, standing, white background`）+ 画风英文词条。
- **镜头图**：`shots.image_prompt_en` + 画风在前，各角色 appearance 英文词条 BREAK 分段在后。涉及角色由请求 `character_ids` 决定，缺省按角色名匹配 image_desc/dialogue。
- **负向**：模板 `default_negative`（英文）+ 角色 `negative_prompt`（只留英文词条）。
- 锚点串 / `image_prompt_en` **逐字原样**，只拼接不改写。最终正向落 `assets.prompt`（镜头同时落 `shots.prompt`）。
- ComfyUI 层不感知以上任何业务规则。

## 兜底：手动导入模式

- API 不可用：`POST /characters/{id}/generate` / `/shots/{id}/generate` 带 `"dry_run": true` → 返回填好提示词的 API 格式工作流 JSON，用户手动拖进 ComfyUI 运行。
- 图手动放进 `data/assets/{project_id}/` 后，`POST /assets/import` 登记进 assets（multipart）。
- ComfyUI 掉线：所有出图端点返回 503 `ComfyUI 未就绪`。

## 导出界面工作流（P6.2）

**同一份图有两个格式，不能混用**：

| | API 格式 | 界面（UI）格式 |
|---|---|---|
| 结构 | `{"3": {class_type, inputs}}` | `{nodes: [{id, type, pos, widgets_values, inputs}], links: [...], version: 0.4}` |
| 谁认 | ComfyUI 后端 `/prompt`（我们出图走这条） | 桌面端编辑器「打开工作流」 |
| 直接互喂的后果 | 拖进编辑器 → `TypeError: e is not iterable`（前端 `flattenWorkflowNodes` 直接 `for...of workflow.nodes`） | 提交 `/prompt` 会被拒 |

`app/comfy/ui_export.py::to_ui_workflow(graph, object_info, numeric)` 负责 API → UI 转换，供 `GET /api/workflows/{id}/ui.json` 使用；节点规格以实机 `/object_info` 为准，ComfyUI 不在线时无法导出（409/503）。

转换里两个非显然规则（真机踩出来的，见 docs/06）：

1. **widgets 按 required → optional 顺序**排列；没有被连线的输入都进 `widgets_values`，连线输入只进 `node.inputs`。
2. **名字是 `seed` / `noise_seed` 的 widget，后面无条件追加一个 `"fixed"`**——即使 `/object_info` 没写 `control_after_generate`（FaceDetailer 就是这种）。少这一个值，后面所有参数整体左移一位，Queue 时报 `bbox_threshold` 越界、`cfg` 收到采样器名等一串错。
3. 可选 socket（如 `sam_model_opt`）不导出为输入槽；可选 widget（`inpaint_model` / `noise_mask_feather` 等）留给前端补默认值。

导出只用于「给人看、给人手调」，**不参与出图链路**：出图仍用 API 格式 + 占位符渲染。

## 失败与重试

- 提交失败（不在线）：503 "ComfyUI 未就绪"。
- 执行失败（节点报错 / OOM）：502，detail 含节点号与异常文本（从 history.status.messages 提取）。
- 出图不满意：按 shot / character 维度重抽（再次 POST，不传 seed 即随机），旧图保留在 assets，不覆盖。
- 超时：`settings.comfyui_timeout`（600s）内 history 未结束 → ComfyError。

## 变更记录

| 日期 | 变更 | 原因 |
|---|---|---|
| 2026-11-30 | 初版对接方案 | 架构设计 v0.1 定稿 |
| 2026-11-30 | 确认官方 API 内置；新增手动导入兜底模式 | 用户提问后联网核实 |
| 2026-11-30 | 新增工作流工坊（workflow_forge）方案 | 用户要求：助手自主搭建高质量工作流，显存感知 + 模型自动下载 + 验收后存模板复用 |
| 2026-12-01 | P3 落地：comfy/ 协议层 + forge/ 工坊 + 提示词工厂；占位符统一 `{{width}}/{{height}}`；出图节点改 PreviewImage；本机实探（6GB → lite 档，anything-v5）；合并本文档重复的"变更记录"标题 | P3 出图闭环 |
| 2026-12-02 | **对接层无变更**：P4 批量出图（串行）与导出均复用 `image_service` 单张链路与既有模板；ComfyUI 协议/工坊/模板零改动 | P4 导出层 + 前端承载 |
| 2026-12-02 | P6.1 引入自定义节点：`ComfyUI-Impact-Pack` + `ComfyUI-Impact-Subpack`（装进 ComfyUI 自带 .venv，依赖 ultralytics/opencv 等）；检测模型 `models/ultralytics/bbox/{face_yolov8m,hand_yolov8s}.pt`；节点 `FaceDetailer` + `UltralyticsDetectorProvider` 已在 `/object_info` 可见；协议/校验逻辑不变（校验自动覆盖自定义节点） | 手指/脸崩需要修脸节点 |
| 2026-12-02 | P6.2 新增 `ui_export.py` + `GET /workflows/{id}/ui.json`：把我们的 API 图转成桌面端能打开的 UI 格式（此前用户拖 API JSON 进 ComfyUI 直接报 `e is not iterable`）；真机验证节点/连线/widgets 全部对齐（Queue 通过） | 用户要在 ComfyUI 里打开我们产出的工作流 |
| 2026-12-03 | **P9 自主决策层**：新增 `app/comfy/inspect.py`（只读事实：模型枚举 / 节点目录 / 图结构摘要）与 `app/services/environment_service.py`（inspect_environment / read_workflow / list_nodes / submit_workflow 五道护栏）；`installs._model_dest_dir()` 把检测模型改落 ComfyUI **实例**目录（Impact Subpack 只扫那里）；校验器补 COMBO 枚举校验；`ComfyError` 带结构化 `details`（node_errors） | 让助手自己看环境、判断缺口、自己重排工作流，解决 P8 遗留的「双人两张脸锁不住」 |
| 2026-12-03 | **P10 dynamic_mask 模式**：`forge/builder.py` 新增 `build_dynamic_mask()`（检测框出每个人 → 每人一块 mask + 一张参考图的区域 IP-Adapter 条件 → 低强度重采样）；`wait()` 改为按节点 id 从大到小取图（多段工作流取最终产出）；`image_service.upload_graph_ref_images()` 提交前补传图里烘进去的参考图；`build_workflow`/`/workflows` 放开 `mode=dynamic_mask` | 补上 P8 的结构缺口：让「一张图锁两张脸」有确定性的做法 |
| 2026-12-04 | **P14 割视频 + 锁脸参数**：`build_dynamic_video` / `_camera_pose` 删除（本地视频撤出，见上节）；`build_dynamic_mask` 锁脸默认 `image_weight` 0.85→**0.65**、`weight_type` linear→**style transfer**（旧值把参考图画风连脸推进镜头，盖掉项目日系风；`composition` 不在本节点合法枚举内，真机只有 `["linear","style transfer"]`）；新增 `workflow_assets.refresh_lock_defaults()` 启动时幂等重渲已启用 dynamic_mask 资产的旧 graph | 产品收为「做到生图」；双人锁脸「像别人/画风漂」的最后一刀 |
