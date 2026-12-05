"""对话工具（P4.7 读 / P5.2 读写）：模型自己决定查什么、建什么工作流、出什么图。

工具只是能力清单，不规定先做什么后做什么——顺序由模型按当前项目状态自己判断。
"""
import json
import re
import time
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.tables import (
    Asset,
    Character,
    ClarifySession,
    Project,
    Scene,
    ScriptVersion,
    Shot,
    Workflow,
)

READ_TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "list_characters",
            "description": "列出项目角色（名字 + 一句话简介）。不确定角色名时先调用它。",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_character",
            "description": "读取一个角色的完整设定（小传/外貌锚点/道具/形象提示词/基准图）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "角色名，可部分匹配"},
                    "id": {"type": "integer", "description": "角色 id（知道时可用）"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_storyboard",
            "description": "读取分镜：不传 scene_seq 返回场景列表与镜头数；传 scene_seq 返回该场景镜头明细。",
            "parameters": {
                "type": "object",
                "properties": {
                    "scene_seq": {"type": "integer", "description": "场景序号（从 1 开始）"}
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_assets",
            "description": "读取已生成的资产（角色图/镜头图），可按 kind 或 ref_id 过滤。",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["character", "shot"]},
                    "ref_id": {"type": "integer", "description": "角色 id 或镜头 id"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_image",
            "description": (
                "看图：读一张已生成图片的真实参数（实际像素、种子、模型、采样、提示词、用的哪份工作流），"
                "用来判断问题出在参数还是提示词。不传定位参数时看本项目最新一张。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "asset_id": {"type": "integer", "description": "资产 id（知道时最准）"},
                    "kind": {"type": "string", "enum": ["character", "shot"]},
                    "ref_id": {"type": "integer", "description": "角色 id 或镜头 id"},
                    "scene_seq": {"type": "integer"},
                    "shot_seq": {"type": "integer"},
                    "name": {"type": "string", "description": "角色名，可部分匹配"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_clarify_history",
            "description": "读取已确认的澄清问答（创作要素/角色/镜头），避免重复追问。",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "script / character:{id} / shot:{id}；不传返回最近几条",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网检索（DeepSeek 搜索）。用途：找 ComfyUI 自定义节点包、辅助模型、"
                "官方文档或报错原因。返回 title/url/summary/date/authority，可在回答里引用来源。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索词，支持 site:/lang:/after: 语法"},
                    "count": {"type": "integer", "description": "返回条数 1-10，默认 5"},
                    "need_content": {"type": "boolean", "description": "是否返回网页正文（更耗 token）"},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_url",
            "description": "抓取单个网页正文（Markdown）。用于读 GitHub README / 模型卡，确认安装步骤与文件名。",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "http(s) 网页地址"}},
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_installs",
            "description": (
                "查询「装了什么、装成没成」：已装节点包、辅助模型、最近提案与安装/下载任务"
                "（含日志尾巴）。判断安装结果必须用它，不要凭对话记忆猜。"
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_environment",
            "description": (
                "查这台机器真实的出图环境（只读，一次查全）：GPU 型号与显存、已装的底模/LoRA/VAE/"
                "IP-Adapter/CLIP Vision/ControlNet/检测模型清单、已装节点包、当前项目启用的工作流"
                "与角色参考图，以及「能做哪些 / 还缺什么」。"
                "问「我现在能做什么、缺什么」「以我的显存能开多大」「缺什么模型」时先调它，"
                "不要凭记忆报环境。"
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_workflow",
            "description": (
                "读一份工作流的结构摘要（只读，不返回全量 JSON）：每个节点的 id / 类型，"
                "以及它的每个输入是「连到哪个节点」还是「字面值」；另附结构标记"
                "（区域条件 / 潜空间放大 / 修脸 / IP-Adapter / 检测…）。"
                "workflow_id 或 name 取工作流资产，template 取磁盘模板文件。"
                "要看某个节点的具体参数，再传 node_id 单查。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "workflow_id": {"type": "integer", "description": "工作流资产 id"},
                    "name": {"type": "string", "description": "工作流名，可部分匹配"},
                    "template": {"type": "string", "description": "磁盘模板文件名，如 shot_hires2"},
                    "node_id": {"type": "string", "description": "只看某个节点（如 \"30\"）"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_nodes",
            "description": (
                "在实机已加载的节点里按关键词找可编排的节点（只读）：返回 class_type、"
                "必填/可选输入名、输出名。实机有 1300+ 节点，不传 keyword 只给分类统计。"
                "找「人物检测 / 掩膜合成 / IP-Adapter 区域条件」这类节点用它。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "关键词，如 mask / detector / ipadapter"},
                    "limit": {"type": "integer", "description": "最多返回几个，默认 25"},
                },
                "additionalProperties": False,
            },
        },
    },
]

ACTION_TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "submit_workflow",
            "description": (
                "提交一份自构的 API 格式工作流跑一次（约 2 分钟），成功后存成**新的**工作流资产"
                "并返回图片。护栏：只新建资产、不改已有模板；提交前自动对照实机 /object_info 校验，"
                "不合法不提交；失败会把 ComfyUI 的 node_errors 原样带回来。"
                "graph 可以是完整图；给了 base_workflow_id/base_name 时 graph 是叠加层——"
                "同 id 节点覆盖底稿、新节点追加、\"_drop\": [\"30\"] 删掉底稿节点。"
                "底稿里的 {{prompt}}/{{seed}}/{{width}}/{{height}} 必须先换成实值（seed 与尺寸要整数），"
                "否则会被拦下。图里用 LoadImage 引角色参考图时，image 写 inspect_environment 给的 "
                "comfy_input_name，本工具会自动补传。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "新建的工作流资产名（不能与已有同名）"},
                    "graph": {"type": "object", "description": "API 格式节点图，或叠加到底稿上的改动"},
                    "base_workflow_id": {"type": "integer", "description": "底稿工作流资产 id"},
                    "base_name": {"type": "string", "description": "底稿工作流名"},
                    "kind": {"type": "string", "enum": ["shot", "character"], "description": "默认 shot"},
                    "shot_id": {"type": "integer", "description": "可选：把产出图挂到某个镜头上"},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_workflows",
            "description": "列出可用工作流资产（全局 + 本项目），含模式/状态/模型/样图。出图前先查。",
            "parameters": {
                "type": "object",
                "properties": {"kind": {"type": "string", "enum": ["character", "shot"]}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_workflow",
            "description": (
                "按需求新建一份工作流并默认启用。mode 由你判断：单人镜头/角色用 hires，"
                "两人及以上出镜用 hires_regions（左右分栏，避免人物混体），"
                "要「一张图锁两张脸」用 dynamic_mask（检测框出每个人 + 每人一张参考图的区域条件），"
                "只要快可用 txt2img。"
                "参数不传则按模型架构取默认值。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["character", "shot"]},
                    "mode": {
                        "type": "string",
                        "enum": ["txt2img", "hires", "hires_regions", "dynamic_mask"],
                    },
                    "name": {"type": "string", "description": "资产名，缺省自动生成"},
                    "model_id": {"type": "string", "description": "模型清单 id，缺省 animagine-xl-4.0"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                    "steps": {"type": "integer"},
                    "cfg": {"type": "number"},
                    "upscale_by": {"type": "number", "description": "高清放大倍数，SDXL 建议 1.2"},
                    "hires_denoise": {"type": "number", "description": "二段去噪强度，0.4-0.6"},
                    "region_strength": {"type": "number", "description": "区域条件强度，0.7-0.8"},
                    "char_refs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "dynamic_mask 专用：两张角色参考图的 ComfyUI input 文件名，"
                        "顺序=画面从左到右（inspect_environment 的 character_refs[].comfy_input_name）",
                    },
                    "detector": {
                        "type": "string",
                        "description": "dynamic_mask 专用：人物检测模型，默认 bbox/yolov8n.pt",
                    },
                    "detector_threshold": {"type": "number", "description": "检测阈值，默认 0.5"},
                    "lock_denoise": {
                        "type": "number",
                        "description": "dynamic_mask 专用：锁脸段重采样强度，默认 0.4（越大越改脸也越跑偏）",
                    },
                    "lock_image_weight": {
                        "type": "number",
                        "description": "dynamic_mask 专用：参考图影响强度，默认 0.85",
                    },
                    "face_detail": {
                        "type": "boolean",
                        "description": "是否加修脸段（FaceDetailer，需要 Impact Pack + 检测模型）",
                    },
                    "face_denoise": {"type": "number", "description": "修脸去噪强度，0.3-0.5"},
                    "hand_detail": {
                        "type": "boolean",
                        "description": "是否加修手段（hand_yolov8s，手部特写/手指崩时开）",
                    },
                    "hand_denoise": {"type": "number", "description": "修手去噪强度，0.4-0.6"},
                    "activate": {"type": "boolean", "description": "是否建完即启用，默认 true"},
                },
                "required": ["kind", "mode"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "activate_workflow",
            "description": "启用/停用某份工作流（同用途同模式互斥）。可用 id 或名字指定，缺省取当前启用的那份。",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string", "description": "工作流名，可部分匹配"},
                    "kind": {"type": "string", "enum": ["character", "shot"]},
                    "active": {"type": "boolean", "description": "true 启用 / false 停用，默认 true"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_workflow",
            "description": (
                "按用户对成图的意见改一份现有工作流：只传要改的项，版本自动 +1，节点图按新参数重建。"
                "改完用 sample_workflow 重出样图对比；用户评价写进 feedback 留档（下次可查）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string", "description": "工作流名，可部分匹配；缺省取当前启用的那份"},
                    "kind": {"type": "string", "enum": ["character", "shot"]},
                    "mode": {"type": "string", "enum": ["txt2img", "hires", "hires_regions"]},
                    "model_id": {"type": "string", "description": "换模型（会按新架构重取默认分辨率/步数）"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                    "steps": {"type": "integer"},
                    "cfg": {"type": "number"},
                    "upscale_by": {"type": "number"},
                    "hires_denoise": {"type": "number"},
                    "region_strength": {"type": "number"},
                    "freeu": {"type": "boolean"},
                    "face_detail": {"type": "boolean", "description": "开关修脸段"},
                    "face_denoise": {"type": "number", "description": "修脸去噪强度，0.3-0.5"},
                    "hand_detail": {"type": "boolean", "description": "开关修手段（手部特写、手指崩时开）"},
                    "hand_denoise": {"type": "number", "description": "修手去噪强度，0.4-0.6"},
                    "positive_prefix": {"type": "string", "description": "英文质量/光影前缀 tag"},
                    "negative": {"type": "string", "description": "英文负向 tag"},
                    "feedback": {"type": "string", "description": "这轮对成图的评价，如「脸崩、偏糊」"},
                    "activate": {"type": "boolean", "description": "改完即启用，默认 true"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_shot_prompt",
            "description": (
                "改镜头的英文出图 tag（image_prompt_en）：人物、服装、动作、道具不对时用它，"
                "改完重出这个镜头即可生效。用完整替换，不是追加。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "shot_id": {"type": "integer"},
                    "scene_seq": {"type": "integer"},
                    "shot_seq": {"type": "integer"},
                    "image_prompt_en": {
                        "type": "string",
                        "description": "完整的新 tag：英文、逗号分隔；人数/人物/服装/动作/道具按重要性往前放",
                    },
                },
                "required": ["image_prompt_en"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_character_prompt",
            "description": (
                "改角色形象资产（appearance_prompt / negative_prompt / anchor）：人物长相、穿搭、年龄不符时用它。"
                "改完角色图和含该角色的镜头要重出才生效。只传要改的字段。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "character_id": {"type": "integer"},
                    "name": {"type": "string", "description": "角色名，可部分匹配"},
                    "appearance_prompt": {"type": "string", "description": "完整替换，英文 tag"},
                    "negative_prompt": {"type": "string", "description": "完整替换，英文 tag"},
                    "anchor": {"type": "string", "description": "中文外貌锚点（给人和后续澄清用）"},
                    "regenerate": {
                        "type": "boolean",
                        "description": "改了 appearance_prompt 后是否立刻重出基准图，默认 true（约 40-90 秒）",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sample_workflow",
            "description": "用某份工作流的参数真出一张样图（约 40-90 秒），用于验收质量。",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "seed": {"type": "integer"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_shot_image",
            "description": "给某个镜头出图（约 40-120 秒），默认按镜头人数自动选启用中的工作流；要强制某份就传 workflow_id/name。",
            "parameters": {
                "type": "object",
                "properties": {
                    "shot_id": {"type": "integer"},
                    "scene_seq": {"type": "integer", "description": "场景序号，从 1 开始"},
                    "shot_seq": {"type": "integer", "description": "场景内镜头序号，从 1 开始"},
                    "seed": {"type": "integer"},
                    "workflow_id": {"type": "integer", "description": "强制用这份工作流（覆盖按人数自动选择）"},
                    "workflow_name": {"type": "string", "description": "工作流名，可部分匹配"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_character_image",
            "description": (
                "给某个角色出图（约 40-120 秒）。默认出三视图定稿稿；portrait=true 出单人正面像，"
                "这张是 IP-Adapter 锁脸用的参考图——要让角色跨镜头保持一致，必须有一张 portrait。"
                "已有参考图时，新出的 portrait 只是**候选**，不会自动替换；"
                "只有用户明确说「就用这张」时才传 adopt=true。"
                "可传 workflow_id/name 强制指定工作流。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "character_id": {"type": "integer"},
                    "name": {"type": "string", "description": "角色名，可部分匹配"},
                    "portrait": {
                        "type": "boolean",
                        "description": "true=单人正面参考图（IP-Adapter 用），false/省略=三视图定稿稿",
                    },
                    "adopt": {
                        "type": "boolean",
                        "description": (
                            "仅在用户明确同意替换现有参考图时传 true；"
                            "省略时：没有参考图会自动采用，已有参考图则只生成候选"
                        ),
                    },
                    "seed": {"type": "integer"},
                    "workflow_id": {"type": "integer"},
                    "workflow_name": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_install",
            "description": (
                "提出安装方案（不会真的安装）。缺节点包或辅助模型时用：先用 web_search 确认官方仓库/文件，"
                "再把方案交给用户确认。kind=node_pack 时 url 是 GitHub 仓库地址、name 是目录名；"
                "kind=model 时 url 是直链（HF/Civitai）、name 是模型名、folder 是目标子目录。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["node_pack", "model"]},
                    "name": {"type": "string", "description": "节点包目录名或模型名（字母数字 _ - .）"},
                    "url": {
                        "type": "string",
                        "description": "白名单来源：github.com / huggingface.co / hf-mirror.com / civitai.com",
                    },
                    "reason": {"type": "string", "description": "为什么这台机器需要它（给用户看的理由）"},
                    "folder": {"type": "string", "description": "仅 model：目标子目录，默认 ultralytics/bbox"},
                    "size_bytes": {"type": "integer", "description": "体积（可选，便于用户判断）"},
                },
                "required": ["kind", "name", "url", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "install_node_pack",
            "description": (
                "执行节点包安装。必须带用户确认后签发的 confirm_token（10 分钟一次性），"
                "没有 token 一律失败——不要试图自己编造。"
            ),
            "parameters": {
                "type": "object",
                "properties": {"confirm_token": {"type": "string"}},
                "required": ["confirm_token"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "download_model",
            "description": (
                "执行模型下载。必须带用户确认后签发的 confirm_token（10 分钟一次性），"
                "没有 token 一律失败。"
            ),
            "parameters": {
                "type": "object",
                "properties": {"confirm_token": {"type": "string"}},
                "required": ["confirm_token"],
                "additionalProperties": False,
            },
        },
    },
    # ---- P13：创作侧的手（此前 14 个动作工具全在 ComfyUI 侧，剧本一个都改不了） ----
    {
        "type": "function",
        "function": {
            "name": "revise_script",
            "description": (
                "在上一版剧本基础上按修改要求改出新版本（存为 v+1，旧版保留）。"
                "适合「第二场改成雨夜」「加一条男主被裁员」这类需要重写正文的改动。"
                "整篇重写较慢（2-4 分钟），一次只提一条要求；改完分镜会过期，需要重新 split。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "requirement": {
                        "type": "string",
                        "description": "修改要求，用用户原话或你整理后的明确指令（说清改哪一场、怎么改）",
                    }
                },
                "required": ["requirement"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_scene",
            "description": (
                "给项目追加/插入一场戏及其镜头（直接写库，不调模型，秒回）。"
                "适合「加一个房东上门催租的镜头」这类结构性增补；改已有场次的内容用 revise_script。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "场景标题"},
                    "summary": {"type": "string", "description": "场景梗概（这场发生了什么）"},
                    "visual_prompt": {
                        "type": "string",
                        "description": "环境/光线/色调/道具，英文 tag 优先（可直接出图）",
                    },
                    "position": {
                        "type": "integer",
                        "description": "插到第几场（1 起）。不传则追加到最后",
                    },
                    "shots": {
                        "type": "array",
                        "description": "这场包含的镜头，至少 1 个",
                        "items": {
                            "type": "object",
                            "properties": {
                                "image_desc": {"type": "string", "description": "画面描述（中文即可）"},
                                "dialogue": {"type": "string", "description": "台词或旁白"},
                                "emotion": {"type": "string", "description": "情绪基调"},
                                "shot_size": {"type": "string", "description": "景别：特写/近景/中景/全景"},
                                "camera_move": {"type": "string", "description": "运镜：固定/推/拉/摇/移"},
                                "duration_sec": {"type": "integer", "description": "时长秒数，默认 4"},
                                "transition": {"type": "string", "description": "转场"},
                                "sfx": {"type": "string", "description": "音效标记"},
                                "image_prompt_en": {
                                    "type": "string",
                                    "description": "英文出图 tag（可选，不传则出图前要补）",
                                },
                            },
                            "required": ["image_desc"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["title", "shots"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_character_bio",
            "description": (
                "改角色卡：小传 / 外貌锚点 / 外貌提示词 / 负面词（只传要改的字段）。"
                "外貌提示词要含英文 tag，否则出图时中文会被丢弃。"
                "改了 appearance_prompt 后，已出的角色图和镜头图不会自动变。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "角色名，可部分匹配"},
                    "bio": {"type": "string", "description": "人物小传"},
                    "anchor": {
                        "type": "string",
                        "description": "外貌锚点串（跨镜头逐字复用的那段描述）",
                    },
                    "appearance_prompt": {
                        "type": "string",
                        "description": "出图用外貌提示词（中文描述 + 英文 tag 混排）",
                    },
                    "negative_prompt": {"type": "string", "description": "出图负面词"},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_versions",
            "description": (
                "对比两版剧本的差异（不传版本号则比最近两版），返回长度、增删行数与差异片段。"
                "用户问「两版差在哪 / 哪版更好」时先调它，别凭记忆回答。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "旧版版本号，默认倒数第二版"},
                    "b": {"type": "integer", "description": "新版版本号，默认最新版"},
                },
                "additionalProperties": False,
            },
        },
    },
    # ---- P13.3 流程动作也是工具（C 方案）：只发起提案，用户确认后才执行 ----
    {
        "type": "function",
        "function": {
            "name": "expand_script",
            "description": (
                "发起「扩写/修订剧本」确认：系统弹确认卡，用户点「开始」才真正执行（约 3-4 分钟），"
                "完成后新剧本自动落库并出现在对话里。用户想产出剧本时用它，不要口头承诺。"
                "idea 传用户原话的灵感/修改要求（对话里刚说过的就原样传，系统会自动去重）；"
                "不传则用项目当前灵感。revise=true 为在上一版基础上修订（需要已有剧本）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "idea": {"type": "string", "description": "用户原话：新灵感或修改要求。缺省用项目当前灵感"},
                    "revise": {"type": "boolean", "description": "true=修订上一版（需已有剧本），缺省新扩写"},
                    "reason": {"type": "string", "description": "给用户看的一句话理由（确认卡上展示）"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_characters",
            "description": (
                "发起「提取角色」确认：从最新剧本提取角色卡，然后逐个向用户澄清。"
                "需要项目已有剧本（没有会失败）。调用后弹确认卡，用户点「开始」才执行（约 1-2 分钟）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "给用户看的一句话理由"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "split_storyboard",
            "description": (
                "发起「拆分镜」确认：把最新剧本拆成场景与镜头（覆盖式重建分镜表）。"
                "需要已有剧本。调用后弹确认卡，用户点「开始」才执行（约 2-3 分钟）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "给用户看的一句话理由"},
                },
                "additionalProperties": False,
            },
        },
    },
]

TOOL_DEFS = READ_TOOL_DEFS + ACTION_TOOL_DEFS

# 动作工具的中文进度文案（前端进度气泡显示）
TOOL_LABELS = {
    "list_workflows": "查看工作流",
    "build_workflow": "搭建工作流",
    "activate_workflow": "启用工作流",
    "update_workflow": "调参改工作流",
    "update_shot_prompt": "改镜头提示词",
    "update_character_prompt": "改角色提示词",
    "revise_script": "改写剧本（2-4 分钟）",
    "add_scene": "加一场戏",
    "update_character_bio": "改角色卡",
    "compare_versions": "对比剧本版本",
    "sample_workflow": "出样图（约 1 分钟）",
    "generate_shot_image": "生成镜头图（约 1 分钟）",
    "generate_character_image": "生成角色图（约 1 分钟）",
    "web_search": "联网检索",
    "read_url": "读网页",
    "propose_install": "整理安装方案",
    "install_node_pack": "安装节点包",
    "download_model": "下载模型",
    "expand_script": "发起扩写确认",
    "extract_characters": "发起角色提取",
    "split_storyboard": "发起拆分镜确认",
    "list_installs": "查询已装组件",
    "inspect_environment": "查看出图环境",
    "read_workflow": "读工作流结构",
    "list_nodes": "查可用节点",
    "submit_workflow": "跑自构工作流（约 2 分钟）",
}


def _list_installs() -> dict:
    """已装节点包/辅助模型 + 最近提案与任务（带日志尾巴）。

    安装态只存在后端内存，助手凭对话记忆判断「还在跑/已装好」会出错，必须现查。
    """
    from app.services import installs

    return installs.list_installed()


def _clip(text: str | None, limit: int = 600) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + "…"


async def _char_rows(db: AsyncSession, project: Project) -> list[Character]:
    return list(
        (
            await db.execute(
                select(Character).where(Character.project_id == project.id).order_by(Character.id)
            )
        ).scalars().all()
    )


async def _list_characters(db: AsyncSession, project: Project, args: dict) -> dict:
    rows = await _char_rows(db, project)
    return {
        "characters": [
            {
                "id": c.id,
                "name": c.name,
                "brief": _clip(c.bio or c.anchor, 80),
                "has_ref": bool(c.ref_asset_id),
            }
            for c in rows
        ]
    }


def _char_payload(c: Character) -> dict:
    return {
        "id": c.id,
        "name": c.name,
        "bio": c.bio,
        "anchor": c.anchor,
        "props": c.props or [],
        "appearance_prompt": _clip(c.appearance_prompt, 1200),
        "negative_prompt": c.negative_prompt,
        "ref_asset_id": c.ref_asset_id,
        "has_ref": bool(c.ref_asset_id),
    }


async def _get_character(db: AsyncSession, project: Project, args: dict) -> dict:
    char_id = args.get("id")
    if char_id is not None:
        c = await db.get(Character, int(char_id))
        if c is None or c.project_id != project.id:
            return {"error": f"角色 {char_id} 不存在"}
        return {"character": _char_payload(c)}

    name = str(args.get("name") or "").strip()
    if not name:
        return {"error": "需要提供角色名或 id"}
    rows = list(
        (
            await db.execute(
                select(Character)
                .where(Character.project_id == project.id, Character.name.contains(name))
                .limit(6)
            )
        ).scalars().all()
    )
    if not rows:
        return {"error": f"没有找到名字包含「{name}」的角色", "names": [c.name for c in await _char_rows(db, project)]}
    if len(rows) > 1:
        return {
            "candidates": [{"id": c.id, "name": c.name, "brief": _clip(c.bio or c.anchor, 60)} for c in rows]
        }
    return {"character": _char_payload(rows[0])}


async def _get_storyboard(db: AsyncSession, project: Project, args: dict) -> dict:
    scenes = list(
        (
            await db.execute(
                select(Scene)
                .where(Scene.project_id == project.id)
                .options(selectinload(Scene.shots))
                .order_by(Scene.seq)
            )
        ).scalars().all()
    )
    scene_seq = args.get("scene_seq")
    if scene_seq is None:
        return {
            "scene_count": len(scenes),
            "shot_count": sum(len(s.shots) for s in scenes),
            "scenes": [
                {"seq": s.seq, "title": s.title, "summary": _clip(s.summary, 200), "shots": len(s.shots)}
                for s in scenes
            ],
        }
    target = next((s for s in scenes if s.seq == int(scene_seq)), None)
    if target is None:
        return {"error": f"没有场景 S{scene_seq}"}
    return {
        "scene": {"seq": target.seq, "title": target.title, "summary": target.summary},
        "shots": [
            {
                "seq": sh.seq,
                "image_desc": sh.image_desc,
                "dialogue": sh.dialogue,
                "emotion": sh.emotion,
                "shot_size": sh.shot_size,
                "camera_move": sh.camera_move,
                "duration_sec": sh.duration_sec,
                "transition": sh.transition,
                "sfx": sh.sfx,
                "image_prompt_en": sh.image_prompt_en,
            }
            for sh in target.shots[:30]
        ],
    }


async def _list_assets(db: AsyncSession, project: Project, args: dict) -> dict:
    q = select(Asset).where(Asset.project_id == project.id)
    if args.get("kind"):
        q = q.where(Asset.kind == str(args["kind"]))
    if args.get("ref_id") is not None:
        q = q.where(Asset.ref_id == int(args["ref_id"]))
    rows = list(
        (await db.execute(q.order_by(Asset.id.desc()).limit(20))).scalars().all()
    )
    counts = dict(
        (
            await db.execute(
                select(Asset.kind, func.count()).where(Asset.project_id == project.id).group_by(Asset.kind)
            )
        ).all()
    )
    chars = {c.id: c.name for c in await _char_rows(db, project)}
    return {
        "counts": counts,
        "assets": [
            {
                "id": a.id,
                "kind": a.kind,
                "ref_id": a.ref_id,
                "ref_name": chars.get(a.ref_id) if a.kind == "character" else None,
                "seed": a.seed,
                "template": a.template_name,
                "created_at": a.created_at.isoformat(timespec="seconds") if a.created_at else None,
            }
            for a in rows
        ],
    }


async def _get_clarify_history(db: AsyncSession, project: Project, args: dict) -> dict:
    q = select(ClarifySession).where(ClarifySession.project_id == project.id)
    if args.get("topic"):
        q = q.where(ClarifySession.topic == str(args["topic"]))
    rows = list(
        (await db.execute(q.order_by(ClarifySession.id.desc()).limit(5))).scalars().all()
    )
    return {
        "sessions": [
            {"topic": s.topic, "status": s.status, "qa": s.qa or []}
            for s in rows
        ]
    }


# ---- P5.2 动作工具：工作流搭建/启用/样图 + 出图 ----

def _workflow_spec(kind: str, mode: str, args: dict) -> dict:
    """按模型架构补全一份结构级规格（复用决策层的默认值，避免模型手写参数）。"""
    from app.forge.catalog import find_entry
    from app.forge.decider import _finalize, build_context

    entry = find_entry(str(args.get("model_id") or "animagine-xl-4.0"))
    local = [{
        "id": entry["id"], "model_path": entry["model_path"], "loader": entry["loader"],
        "folder": entry["folder"], "style": entry.get("style", "anime"),
        "arch": entry.get("arch", "sd15"),
    }]
    ctx = build_context(
        tier="lite", vram_total=0, kind=kind, local_models=local,
        samplers=["dpmpp_2m"], schedulers=["karras"],
    )
    raw: dict = {
        "model": {"loader": entry["loader"], "model_path": entry["model_path"]},
        "positive_prefix": entry.get("positive_prefix", ""),
        "negative": entry.get("negative", ""),
    }
    for key in ("width", "height", "steps", "cfg", "upscale_by",
                "hires_steps", "hires_denoise", "region_strength", "freeu"):
        if args.get(key) is not None:
            raw[key] = args[key]
    spec = _finalize(raw, "llm", ctx)
    if args.get("face_detail"):
        spec["face_detail"] = True
        if args.get("face_denoise") is not None:
            spec["face_denoise"] = float(args["face_denoise"])
    if args.get("hand_detail"):
        spec["hand_detail"] = True
        if args.get("hand_denoise") is not None:
            spec["hand_denoise"] = float(args["hand_denoise"])
    # P10 dynamic_mask：每人一张参考图 + 人物检测框
    for key in ("char_refs", "detector", "detector_threshold", "detector_dilation",
                "detector_crop_factor", "lock_denoise", "lock_steps", "lock_cfg",
                "lock_image_weight", "lock_prompt_weight"):
        if args.get(key) is not None:
            spec[key] = args[key]
    return spec


async def _list_workflows(db: AsyncSession, project: Project, args: dict) -> dict:
    from app.services import workflow_assets as assets

    rows = await assets.list_workflows(db, project.id, args.get("kind"))
    return {"workflows": [assets.summarize(w) for w in rows]}


async def _build_workflow(db: AsyncSession, project: Project, args: dict) -> dict:
    from app.services import workflow_assets as assets

    kind = str(args.get("kind") or "shot")
    mode = str(args.get("mode") or "hires")
    spec = _workflow_spec(kind, mode, args)
    name = str(args.get("name") or f"{kind}-{mode}-{int(time.time())}")
    wf = await assets.create_workflow(
        db, project_id=project.id, name=name, kind=kind, spec=spec, mode=mode, source="llm"
    )
    active = bool(args.get("activate", True))
    if active:
        await assets.set_active(db, wf, True)
    await db.commit()
    return {
        "id": wf.id, "name": wf.name, "kind": kind, "mode": mode, "active": active,
        "model": spec.get("model"), "width": spec.get("width"), "height": spec.get("height"),
        "steps": spec.get("steps"), "cfg": spec.get("cfg"),
        "upscale_by": spec.get("upscale_by"), "region_strength": spec.get("region_strength"),
    }


async def _find_workflow(db: AsyncSession, project: Project, args: dict) -> Workflow | None:
    from app.services import workflow_assets as assets

    wid = args.get("id")
    if wid is not None:
        return await db.get(Workflow, int(wid))
    rows = await assets.list_workflows(db, project.id, args.get("kind"))
    name = str(args.get("name") or "").strip()
    if name:
        for w in rows:
            if w.name == name or name in w.name:
                return w
        return None
    return next((w for w in rows if w.status == "active"), None)


async def _activate_workflow(db: AsyncSession, project: Project, args: dict) -> dict:
    from app.services import workflow_assets as assets

    wf = await _find_workflow(db, project, args)
    if wf is None:
        return {"error": "没有找到匹配的工作流"}
    await assets.set_active(db, wf, bool(args.get("active", True)))
    await db.commit()
    note = ""
    if wf.kind == "shot" and wf.mode == "hires_regions":
        note = "本份只影响两人及以上镜头；单人镜头仍自动走 hires"
    elif wf.kind == "shot":
        note = "本份只影响单人镜头；两人及以上仍自动走 hires_regions，要强制这份请在 generate_shot_image 传 workflow_id"
    return {
        "id": wf.id, "name": wf.name, "kind": wf.kind, "mode": wf.mode,
        "status": wf.status, "note": note,
    }


async def _sample_workflow(db: AsyncSession, project: Project, args: dict, forge) -> dict:
    if forge is None:
        return {"error": "工坊不可用（ComfyUI 未初始化）"}
    wf = await _find_workflow(db, project, args)
    if wf is None:
        return {"error": "没有找到匹配的工作流"}
    seed = args.get("seed")
    out = await forge.run_spec(
        dict(wf.spec or {}), wf.kind, wf.mode, seed=int(seed) if seed is not None else None
    )
    wf.sample_file = out["sample_file"]
    await db.commit()
    return {
        "id": wf.id, "name": wf.name, "mode": wf.mode,
        "sample_url": out["sample_url"], "elapsed_sec": out["elapsed_sec"],
    }


async def _locate_shot(db: AsyncSession, project: Project, args: dict) -> Shot | None:
    """按 shot_id 或 场景/镜头序号 定位镜头（Shot 无 project_id，归属经 Scene 校验）。"""
    if args.get("shot_id") is not None:
        shot = await db.get(Shot, int(args["shot_id"]))
        if shot is None:
            return None
        scene_of = await db.get(Scene, shot.scene_id)
        return shot if scene_of is not None and scene_of.project_id == project.id else None
    if args.get("scene_seq") is not None and args.get("shot_seq") is not None:
        scene = await db.scalar(
            select(Scene).where(
                Scene.project_id == project.id, Scene.seq == int(args["scene_seq"])
            )
        )
        if scene is None:
            return None
        return await db.scalar(
            select(Shot).where(Shot.scene_id == scene.id, Shot.seq == int(args["shot_seq"]))
        )
    return None


async def _generate_shot_image(db: AsyncSession, project: Project, args: dict, comfy) -> dict:
    if comfy is None:
        return {"error": "ComfyUI 不可用"}
    from app.services import image_service

    shot = await _locate_shot(db, project, args)
    if shot is None:
        return {"error": "找不到该镜头（可先用 get_storyboard 查镜头序号）"}
    from app.services.prompt_factory import involved_characters

    chars = await _char_rows(db, project)
    chosen = involved_characters(shot, chars, None)  # 只带本镜出场的角色，别把全项目角色都塞进提示词
    wf_id = args.get("workflow_id")
    if wf_id is None and args.get("workflow_name"):
        wf = await _find_workflow(db, project, {"name": str(args["workflow_name"]), "kind": "shot"})
        wf_id = wf.id if wf is not None else None
    seed = args.get("seed")
    result = await image_service.generate_shot(
        db, comfy, shot, project, chosen,
        seed=int(seed) if seed is not None else None,
        workflow_id=int(wf_id) if wf_id is not None else None,
    )
    asset = result["asset"]
    return {
        "shot_id": shot.id, "asset_id": asset.id,
        "url": f"/api/assets/{asset.id}/file",
        "template": result["template"], "seed": result["seed"],
        "expected": {
            "characters": [c.name for c in chosen],
            "image_desc": _clip(shot.image_desc, 240),
            "image_prompt_en": shot.image_prompt_en,
        },
        "hint": "看图前先按 expected 核对：画面里该有哪几个人、做什么。人数或身份不对是条件/提示词的问题，"
        "别只凭画面猜「这镜本来就一个人」。",
    }


async def _generate_character_image(
    db: AsyncSession, project: Project, args: dict, comfy
) -> dict:
    if comfy is None:
        return {"error": "ComfyUI 不可用"}
    from app.services import image_service

    char = await _locate_character(db, project, args)
    if char is None:
        return {"error": "找不到该角色（可先 list_characters 查）"}
    wf_id = args.get("workflow_id")
    if wf_id is None and args.get("workflow_name"):
        wf = await _find_workflow(db, project, {"name": str(args["workflow_name"]), "kind": "character"})
        wf_id = wf.id if wf is not None else None
    seed = args.get("seed")
    portrait = bool(args.get("portrait"))
    result = await image_service.generate_character(
        db, comfy, char, project, seed=int(seed) if seed is not None else None,
        workflow_id=int(wf_id) if wf_id is not None else None, portrait=portrait,
        adopt=True if args.get("adopt") else None,
    )
    asset = result["asset"]
    payload = {
        "character_id": char.id, "asset_id": asset.id, "portrait": portrait,
        "url": f"/api/assets/{asset.id}/file",
        "template": result["template"], "seed": result["seed"],
    }
    if portrait:
        payload["adopted"] = result.get("portrait_adopted")
        payload["current_portrait_asset_id"] = result.get("portrait_asset_id")
        if result.get("candidate_portrait_asset_id"):
            payload["candidate_portrait_asset_id"] = result["candidate_portrait_asset_id"]
            payload["note"] = (
                f"这是候选参考图（asset {asset.id}），**没有替换**现有的 "
                f"portrait {result['portrait_asset_id']}。"
                "用户认可这张的话，带 adopt=true 重出一次或让他到角色卡里选这张。"
            )
        else:
            payload["note"] = "已存为角色参考图，之后出镜头图会自动用它锁脸"
    return payload


async def _locate_character(db: AsyncSession, project: Project, args: dict) -> Character | None:
    if args.get("character_id") is not None:
        char = await db.get(Character, int(args["character_id"]))
        return char if char is not None and char.project_id == project.id else None
    if args.get("name"):
        return await db.scalar(
            select(Character)
            .where(Character.project_id == project.id, Character.name.contains(str(args["name"])))
            .limit(1)
        )
    return None


# ---- P5.6 提示词也是资产：助手自己改 image_prompt_en / 角色形象词 ----

_NON_ASCII = re.compile(r"[^\x00-\x7f]")


def _non_ascii(text: str) -> str | None:
    """出图提示词只用 ASCII 英文 tag（中文段会被 english_tags 整段丢掉，等于白写）。"""
    hit = _NON_ASCII.search(text)
    return hit.group() if hit else None


async def _update_shot_prompt(db: AsyncSession, project: Project, args: dict) -> dict:
    shot = await _locate_shot(db, project, args)
    if shot is None:
        return {"error": "找不到该镜头（可先用 get_storyboard 查）"}
    text = str(args.get("image_prompt_en") or "").strip()
    if not text:
        return {"error": "需要 image_prompt_en（完整替换的新 tag）"}
    bad = _non_ascii(text)
    if bad:
        return {"error": f"只能用英文 tag：{bad!r} 不是 ASCII，中文描述进不了出图提示词"}
    if len(text) > 800:
        return {"error": "太长（≤800 字符）：只留关键 tag，删掉重复形容词"}
    old = shot.image_prompt_en or ""
    if old.strip() == text:
        return {"error": "新旧提示词一样，没有改动"}
    shot.image_prompt_en = text
    await db.commit()
    return {
        "shot_id": shot.id,
        "old": _clip(old, 400),
        "new": text,
        "note": "下一次出这个镜头才会用新 tag（已出的图不会变）",
    }


async def _update_character_prompt(
    db: AsyncSession, project: Project, args: dict, comfy=None
) -> dict:
    char = await _locate_character(db, project, args)
    if char is None:
        return {"error": "找不到该角色（可先 list_characters 查）"}
    changed: list[dict] = []
    for field in ("appearance_prompt", "negative_prompt", "anchor"):
        if args.get(field) is None:
            continue
        text = str(args[field]).strip()
        if not text:
            return {"error": f"{field} 不能为空（要删除就整段重写，不要传空串）"}
        if field != "anchor":
            bad = _non_ascii(text)
            if bad:
                return {"error": f"{field} 只能用英文 tag：{bad!r} 不是 ASCII"}
        old = getattr(char, field) or ""
        if old.strip() != text:
            setattr(char, field, text)
            changed.append({"field": field, "from": _clip(old, 300), "to": _clip(text, 300)})
    if not changed:
        return {"error": "没有可改的项：请给 appearance_prompt / negative_prompt / anchor"}
    await db.commit()

    payload = {
        "character_id": char.id,
        "name": char.name,
        "changed": changed,
        "regenerated": False,
        "note": "含该角色的镜头要重出才生效",
    }
    warning = _composition_warning(char.appearance_prompt)
    if warning:
        payload["warning"] = warning
    # 形象词变了而基准图不重出 → 角色卡还是旧脸，会让人以为没生效（P5.6 修复）
    if args.get("regenerate", True) and any(c["field"] == "appearance_prompt" for c in changed):
        from app.services import image_service

        if comfy is None:
            payload["note"] = "形象词已改；ComfyUI 不可用，基准图仍是旧的（稍后出角色图即可更新）"
            return payload
        try:
            result = await image_service.generate_character(db, comfy, char, project)
            char.ref_asset_id = result["asset"].id
            await db.commit()
            payload.update({
                "ref_asset_id": result["asset"].id,
                "url": f"/api/assets/{result['asset'].id}/file",
                "template": result["template"],
                "regenerated": True,
                "note": "已按新形象重出基准图；含该角色的镜头仍要单独重出",
            })
        except Exception as e:  # noqa: BLE001 - 出图失败不影响提示词已经生效
            payload["regen_error"] = str(e)
            payload["note"] = "形象词已改，但基准图重出失败（提示词已生效，可再调 generate_character_image）"
    return payload


# ---- P13 创作侧工具：改剧本 / 加场次 / 改角色卡 / 比版本 ----
# 在此之前 14 个动作工具全在 ComfyUI 侧，剧本正文一个都改不了（见 docs/11）。

# P13.2：角色卡是「长相与服装」，不是「这张图怎么拍」。助手实测会把
# "plain pure white background, head and shoulders portrait" 写进 appearance_prompt，
# 之后每一张有该角色的镜头图都会被要求纯白背景 + 头肩像。写的时候提醒，出图时也会剥掉。
_COMPOSE_WORDS = (
    "full body", "full length", "half body", "upper body", "character sheet",
    "multiple views", "headshot", "bust shot", "portrait", "white background",
    "plain background", "standing pose", "solo",
)


def _composition_warning(text: str | None) -> str | None:
    low = (text or "").lower()
    hits = [w for w in _COMPOSE_WORDS if w in low]
    if not hits:
        return None
    return (
        f"检测到构图词 {hits}：角色卡只写长相与服装，景别/背景/姿态留给分镜。"
        "出镜头图时这些词会被自动剥掉，但建议手动删掉，免得误导后面的修改。"
    )


async def _revise_script(db: AsyncSession, project: Project, args: dict, llm) -> dict:
    requirement = str(args.get("requirement") or "").strip()
    if not requirement:
        return {"error": "需要 requirement（改什么、改成什么样）"}
    if llm is None:
        return {"error": "对话模型不可用，无法改写剧本（去设置页配模型）"}
    from app.services.creative_engine import revise_script_once

    result = await revise_script_once(llm, db, project, requirement)
    result["note"] = (
        "新版本已存为 v{}（旧版保留，可 compare_versions 对比）；"
        "分镜仍基于旧版剧本，需要重新 split".format(result["version"])
    )
    return result


async def _add_scene(db: AsyncSession, project: Project, args: dict) -> dict:
    title = str(args.get("title") or "").strip()
    if not title:
        return {"error": "需要 title（场景标题）"}
    raw_shots = args.get("shots")
    if not isinstance(raw_shots, list) or not raw_shots:
        return {"error": "需要 shots（至少 1 个镜头；只加场景不加镜头，分镜表会缺一场）"}

    shots: list[Shot] = []
    for i, item in enumerate(raw_shots, start=1):
        if not isinstance(item, dict):
            return {"error": f"第 {i} 个镜头格式不对（应为对象）"}
        desc = str(item.get("image_desc") or "").strip()
        if not desc:
            return {"error": f"第 {i} 个镜头缺 image_desc（画面描述）"}
        en = str(item.get("image_prompt_en") or "").strip()
        if en:
            bad = _non_ascii(en)
            if bad:
                return {"error": f"第 {i} 个镜头的 image_prompt_en 只能是英文 tag：{bad!r}"}
        try:
            duration = int(item.get("duration_sec") or 4)
        except (TypeError, ValueError):
            duration = 4
        shots.append(
            Shot(
                seq=i,
                image_desc=desc,
                dialogue=str(item.get("dialogue") or "").strip(),
                emotion=str(item.get("emotion") or "").strip(),
                shot_size=str(item.get("shot_size") or "").strip(),
                camera_move=str(item.get("camera_move") or "").strip(),
                duration_sec=max(1, min(30, duration)),
                transition=str(item.get("transition") or "").strip(),
                sfx=str(item.get("sfx") or "").strip(),
                image_prompt_en=en,
                status="pending",
            )
        )

    existing = (
        await db.execute(
            select(Scene).where(Scene.project_id == project.id).order_by(Scene.seq)
        )
    ).scalars().all()
    position = args.get("position")
    if position is None:
        seq = (existing[-1].seq + 1) if existing else 1
    else:
        try:
            seq = max(1, min(len(existing) + 1, int(position)))
        except (TypeError, ValueError):
            return {"error": "position 要是整数（第几场，1 起）"}
        for scene in existing:
            if scene.seq >= seq:
                scene.seq += 1  # 后移腾位，seq 保持连续

    scene = Scene(
        project_id=project.id,
        seq=seq,
        title=title,
        summary=str(args.get("summary") or "").strip(),
        visual_prompt=str(args.get("visual_prompt") or "").strip(),
        shots=shots,
    )
    db.add(scene)
    # 分镜表变了，项目回到可编辑态（原本 generated 的旧镜头仍是已出图状态，不受影响）
    project.status = "draft"
    await db.commit()
    # 不 refresh：refresh(scene) 会连带把 shots 关系置为过期，异步上下文里再读就是 MissingGreenlet
    return {
        "scene_id": scene.id,
        "seq": scene.seq,
        "title": scene.title,
        "shots": [{"shot_id": s.id, "seq": s.seq, "image_desc": _clip(s.image_desc, 60)} for s in shots],
        "shot_count": len(shots),
        "total_scenes": len(existing) + 1,
        "note": "场景与镜头已入库；要出图先补 image_prompt_en（没有英文 tag 的镜头无法出图）",
    }


async def _update_character_bio(db: AsyncSession, project: Project, args: dict) -> dict:
    char = await _locate_character(db, project, args)
    if char is None:
        return {"error": "找不到该角色（可先 list_characters 查）"}
    changed: list[dict] = []
    for field in ("bio", "anchor", "appearance_prompt", "negative_prompt"):
        if args.get(field) is None:
            continue
        text = str(args[field]).strip()
        if not text:
            return {"error": f"{field} 不能为空（要清空就整段重写，不要传空串）"}
        if field in ("appearance_prompt", "negative_prompt"):
            # 允许中文说明，但必须留至少一条英文 tag：english_tags 会把纯中文整段丢掉
            from app.services.prompt_factory import english_tags

            if not english_tags(text):
                return {
                    "error": (
                        f"{field} 里至少要有一条英文 tag（如 'black hair, school uniform'）——"
                        "出图只认 ASCII 词条，纯中文等于没写"
                    )
                }
        old = getattr(char, field) or ""
        if old.strip() != text:
            setattr(char, field, text)
            changed.append({"field": field, "from": _clip(old, 200), "to": _clip(text, 200)})
    if not changed:
        return {"error": "没有可改的项：给 bio / anchor / appearance_prompt / negative_prompt 之一"}
    await db.commit()
    payload = {
        "character_id": char.id,
        "name": char.name,
        "changed": changed,
        "note": "角色卡已更新；已出的图和已拆的分镜不会自动变，要生效得重出/重新 split",
    }
    warning = _composition_warning(char.appearance_prompt)
    if warning:
        payload["warning"] = warning
    return payload


async def _compare_versions(db: AsyncSession, project: Project, args: dict) -> dict:
    import difflib

    rows = (
        await db.execute(
            select(ScriptVersion)
            .where(ScriptVersion.project_id == project.id)
            .order_by(ScriptVersion.version)
        )
    ).scalars().all()
    if len(rows) < 2:
        return {"error": f"只有 {len(rows)} 版剧本，没法对比（至少要有两版）"}
    by_version = {r.version: r for r in rows}

    def pick(key: str, default):
        raw = args.get(key)
        if raw is None:
            return default
        try:
            v = int(raw)
        except (TypeError, ValueError):
            return None
        return by_version.get(v)

    a = pick("a", rows[-2])
    b = pick("b", rows[-1])
    if a is None or b is None:
        return {"error": f"版本号不存在；现有版本：{[r.version for r in rows]}"}
    if a.version == b.version:
        return {"error": "两次给的是同一版"}

    old_lines = a.content.splitlines()
    new_lines = b.content.splitlines()
    diff = list(
        difflib.unified_diff(old_lines, new_lines, fromfile=f"v{a.version}", tofile=f"v{b.version}", n=1)
    )
    added = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
    text = "\n".join(diff)
    if len(text) > 2500:
        text = text[:2500] + "\n…（差异过长，只截前 2500 字）"
    return {
        "a": {"version": a.version, "chars": len(a.content), "lines": len(old_lines)},
        "b": {"version": b.version, "chars": len(b.content), "lines": len(new_lines)},
        "stats": {"added_lines": added, "removed_lines": removed},
        "diff": text,
        "note": "diff 只截前后 1 行上下文；要看全文用 get_storyboard 或直接读版本内容",
    }


# ---- P5.3 看图反馈循环：读成图真实参数 → 按反馈调参 → 重出对比 ----

_IMAGE_KEYS = (
    "width", "height", "steps", "cfg", "upscale_by", "hires_denoise", "region_strength",
    "freeu", "face_detail", "face_denoise", "hand_detail", "hand_denoise",
)
_MAX_FEEDBACK = 10


def _png_size(path) -> tuple[int | None, int | None]:
    """只读 PNG 头拿落盘真实像素（放大后的图与 spec 里的 width/height 不是一个数）。"""
    try:
        with path.open("rb") as f:
            head = f.read(33)
        if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
            return None, None
        return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
    except OSError:
        return None, None


async def _shot_label(db: AsyncSession, shot_id: int | None) -> str | None:
    if not shot_id:
        return None
    shot = await db.get(Shot, int(shot_id))
    if shot is None:
        return None
    scene = await db.get(Scene, shot.scene_id)
    return f"S{scene.seq:02d}-{shot.seq:02d}" if scene else f"镜头#{shot.id}"


async def _pick_asset(db: AsyncSession, project: Project, args: dict) -> Asset | None:
    """按 asset_id / 场景镜头序号 / 角色名 / kind+ref_id 定位一张图，缺省取最新一张。"""
    if args.get("asset_id") is not None:
        a = await db.get(Asset, int(args["asset_id"]))
        return a if a is not None and a.project_id == project.id else None

    kind = args.get("kind")
    ref_id = args.get("ref_id")
    if args.get("scene_seq") is not None and args.get("shot_seq") is not None:
        scene = await db.scalar(
            select(Scene).where(
                Scene.project_id == project.id, Scene.seq == int(args["scene_seq"])
            )
        )
        if scene is not None:
            shot = await db.scalar(
                select(Shot).where(
                    Shot.scene_id == scene.id, Shot.seq == int(args["shot_seq"])
                )
            )
            if shot is not None:
                kind, ref_id = "shot", shot.id
    if kind == "character" and ref_id is None and args.get("name"):
        char = await db.scalar(
            select(Character)
            .where(Character.project_id == project.id, Character.name.contains(str(args["name"])))
            .limit(1)
        )
        if char is not None:
            ref_id = char.id

    q = select(Asset).where(Asset.project_id == project.id)
    if kind:
        q = q.where(Asset.kind == str(kind))
    if ref_id is not None:
        q = q.where(Asset.ref_id == int(ref_id))
    return await db.scalar(q.order_by(Asset.id.desc()).limit(1))


async def _inspect_image(db: AsyncSession, project: Project, args: dict) -> dict:
    from app.services import workflow_assets as assets
    from app.services.image_service import assets_root

    asset = await _pick_asset(db, project, args)
    if asset is None:
        return {"error": "没有找到这张图（可先用 list_assets 查 id 或 kind）"}
    path = assets_root() / asset.file_path
    px_w, px_h = _png_size(path)
    meta = asset.meta or {}
    model = meta.get("model")
    active = [
        w for w in await assets.list_workflows(db, project.id, asset.kind) if w.status == "active"
    ]
    return {
        "asset": {
            "id": asset.id,
            "kind": asset.kind,
            "ref_id": asset.ref_id,
            "label": await _shot_label(db, asset.ref_id) if asset.kind == "shot" else None,
            "url": f"/api/assets/{asset.id}/file",
            "created_at": asset.created_at.isoformat(timespec="seconds") if asset.created_at else None,
        },
        "actual_pixels": {
            "width": px_w,
            "height": px_h,
            "kb": round(path.stat().st_size / 1024) if path.exists() else None,
        },
        "generation": {
            "workflow": asset.template_name,
            "seed": asset.seed,
            "model": model.get("model_path") if isinstance(model, dict) else model,
            "size": f"{meta.get('width')}x{meta.get('height')}" if meta.get("width") else None,
            "steps": meta.get("steps"),
            "cfg": meta.get("cfg"),
            "sampler": meta.get("sampler"),
            "scheduler": meta.get("scheduler"),
            "prompt": _clip(asset.prompt, 900),
            "negative": _clip(asset.negative_prompt, 300),
        },
        "active_workflows": [
            {
                "id": w.id, "name": w.name, "mode": w.mode, "version": w.version,
                **{k: (w.spec or {}).get(k) for k in _IMAGE_KEYS},
            }
            for w in active
        ],
        "note": "actual_pixels 是落盘真实尺寸（高清放大后），generation.size 是首段生成尺寸；"
        "要改的是 active_workflows 里当前启用的那份。",
    }


def _spec_with_overrides(old: dict, args: dict, kind: str) -> dict:
    """在既有 spec 上覆盖参数，再走 _finalize 重算（模型/采样器仍受实机清单约束）。"""
    from app.forge.catalog import MODEL_CATALOG, find_entry
    from app.forge.decider import _finalize, build_context

    base = json.loads(json.dumps(old or {}))
    old_arch = str(base.get("arch") or "")
    if args.get("model_id"):
        entry = find_entry(str(args["model_id"]))
        base["model"] = {"loader": entry["loader"], "model_path": entry["model_path"]}
        if entry.get("positive_prefix"):
            base["positive_prefix"] = entry["positive_prefix"]
        if entry.get("negative"):
            base["negative"] = entry["negative"]
    entry = next(
        (e for e in MODEL_CATALOG if e["model_path"] == (base.get("model") or {}).get("model_path")),
        None,
    )
    if entry is None:
        raise ValueError("这份工作流的模型不在清单里，无法按架构重算参数")
    # 换架构时丢掉旧架构的分辨率/步数，交给 _finalize 按新架构取默认值
    if old_arch and str(entry.get("arch") or "") != old_arch:
        for key in ("width", "height", "steps", "cfg", "upscale_by", "hires_steps", "hires_denoise"):
            base.pop(key, None)
    for key in ("width", "height", "steps"):
        if args.get(key) is not None:
            base[key] = int(args[key])
    for key in ("cfg", "upscale_by", "hires_denoise", "region_strength"):
        if args.get(key) is not None:
            base[key] = float(args[key])
    if args.get("freeu") is not None:
        base["freeu"] = bool(args["freeu"])
    if args.get("face_detail") is not None:
        base["face_detail"] = bool(args["face_detail"])
    if args.get("face_denoise") is not None:
        base["face_denoise"] = float(args["face_denoise"])
    if args.get("hand_detail") is not None:
        base["hand_detail"] = bool(args["hand_detail"])
    if args.get("hand_denoise") is not None:
        base["hand_denoise"] = float(args["hand_denoise"])
    for key in ("positive_prefix", "negative"):
        if args.get(key) is not None:
            base[key] = str(args[key])
    if args.get("feedback"):
        base["rationale"] = f"按反馈调整：{args['feedback']}"

    local = [{
        "id": entry["id"], "model_path": entry["model_path"], "loader": entry["loader"],
        "folder": entry["folder"], "style": entry.get("style", "anime"),
        "arch": entry.get("arch", "sd15"),
    }]
    ctx = build_context(
        tier=str(base.get("tier") or "lite"), vram_total=0, kind=kind, local_models=local,
        samplers=sorted({str(base.get("sampler") or "dpmpp_2m"), "dpmpp_2m"}),
        schedulers=sorted({str(base.get("scheduler") or "karras"), "karras"}),
    )
    out = _finalize(base, str(base.get("source") or "llm"), ctx)
    for key in ("tier", "feedback", "face_detail", "face_denoise", "hand_detail", "hand_denoise"):
        if key in base:
            out[key] = base[key]
    return out


async def _update_workflow(db: AsyncSession, project: Project, args: dict) -> dict:
    from app.services import workflow_assets as assets

    wf = await _find_workflow(db, project, args)
    if wf is None:
        return {"error": "没有找到匹配的工作流（可先 list_workflows）"}
    old = dict(wf.spec or {})
    new = _spec_with_overrides(old, args, wf.kind)
    mode = str(args.get("mode") or wf.mode)
    changed = [
        {"key": k, "from": old.get(k), "to": new.get(k)}
        for k in (*_IMAGE_KEYS, "positive_prefix", "negative")
        if old.get(k) != new.get(k)
    ]
    old_model = (old.get("model") or {}).get("model_path")
    new_model = (new.get("model") or {}).get("model_path")
    if old_model != new_model:
        changed.append({"key": "model", "from": old_model, "to": new_model})
    if args.get("feedback"):
        fb = list(new.get("feedback") or [])
        fb.append({
            "version": int(wf.version or 1) + 1,
            "note": str(args["feedback"]),
            "at": datetime.now().isoformat(timespec="seconds"),
        })
        new["feedback"] = fb[-_MAX_FEEDBACK:]
    if not changed and not args.get("feedback") and mode == wf.mode:
        return {"error": "没有可改的项：请给出具体参数（steps / upscale_by / cfg / region_strength 等）"}

    wf = await assets.update_workflow(db, wf, spec=new, mode=mode)
    if args.get("activate", True):
        await assets.set_active(db, wf, True)
    await db.commit()
    return {
        "id": wf.id, "name": wf.name, "kind": wf.kind, "mode": wf.mode,
        "version": wf.version, "status": wf.status,
        "changed": changed,
        "params": {k: new.get(k) for k in _IMAGE_KEYS},
        "feedback": (new.get("feedback") or [])[-3:],
        "next": "用 sample_workflow 重出样图，和上一版对比实际像素与观感",
    }


async def _web_search(db: AsyncSession, project: Project, args: dict) -> dict:
    from app.services import web_search

    return await web_search.search(
        db,
        str(args.get("query") or ""),
        int(args.get("count") or 5),
        bool(args.get("need_content")),
    )


async def _read_url(db: AsyncSession, project: Project, args: dict) -> dict:
    from app.services import web_search

    return await web_search.fetch(db, str(args.get("url") or ""))


async def _propose_install(db: AsyncSession, project: Project, args: dict) -> dict:
    """只登记提案 + 让前端弹确认卡；真正执行要等用户签发 token。"""
    from app.services import installs

    proposal = installs.create_proposal(
        str(args.get("kind") or ""),
        str(args.get("name") or ""),
        str(args.get("url") or ""),
        str(args.get("reason") or ""),
        folder=str(args.get("folder") or ""),
        size_bytes=int(args.get("size_bytes") or 0),
    )
    return {
        "confirm": {
            "proposal_id": proposal["id"],
            "kind": proposal["kind"],
            "name": proposal["name"],
            "url": proposal["url"],
            "folder": proposal["folder"],
            "size_bytes": proposal["size_bytes"],
            "reason": proposal["reason"],
        },
        "status": "pending_user_approval",
        "next": "等用户点「同意」；确认后系统会给你 confirm_token，再调用安装工具",
    }


async def _execute_install(db: AsyncSession, project: Project, args: dict, kind: str) -> dict:
    from app.services import installs

    proposal = installs.consume_token(str(args.get("confirm_token") or ""), kind)
    job = installs.start_execution(proposal)
    return {
        "job_id": job["id"],
        "status": "running",
        "kind": kind,
        "name": proposal["name"],
        "note": "后台执行中；查 GET /api/installs/jobs/{job_id} 看进度。节点包装完需重启 ComfyUI",
    }


# ---- P13.3 流程动作提案：只登记，用户确认后才执行 ----

_FLOW_LABELS = {"expand": "扩写/修订剧本", "extract": "提取角色", "split": "拆分镜"}


async def _propose_flow(db: AsyncSession, project: Project, args: dict, kind: str) -> dict:
    from app.services import flow_actions

    params: dict = {}
    if kind == "expand":
        idea = str(args.get("idea") or "").strip()
        if idea:
            params["idea"] = idea[:20000]
        if args.get("revise"):
            params["revise"] = True
    has_script = await db.scalar(
        select(ScriptVersion.id).where(ScriptVersion.project_id == project.id).limit(1)
    ) is not None
    if kind == "expand" and params.get("revise") and not has_script:
        return {"error": "项目还没有剧本版本，不能修订：先扩写一版（expand_script 不带 revise）"}
    if kind in ("extract", "split") and not has_script:
        return {"error": f"项目还没有剧本版本：先发起扩写（expand_script）才能{_FLOW_LABELS[kind]}"}

    proposal = flow_actions.propose(kind, project.id, params=params, reason=str(args.get("reason") or ""))
    return {
        "confirm": {
            "proposal_id": proposal["id"],
            "kind": kind,
            "revise": bool(params.get("revise")),
            "idea": params.get("idea") or "",
            "reason": proposal["reason"],
        },
        "status": "pending_user_confirmation",
        "next": "等用户点「开始」；系统会直接执行，完成后结果自动进对话和项目，不需要你再调任何工具",
    }


# ---- P9 助手自主决策层：环境探查 / 读工作流 / 查节点 / 提交自构图 ----


async def _inspect_environment(db: AsyncSession, project: Project, args: dict, comfy) -> dict:
    """B1：实机环境 + 项目现状（只读）。"""
    from app.comfy.client import ComfyOffline
    from app.services import environment_service

    if comfy is None:
        return {"error": "ComfyUI 客户端没接上，查不了实机环境"}
    try:
        return await environment_service.inspect_environment(db, project, comfy)
    except ComfyOffline as exc:
        return {"error": f"ComfyUI 离线：{exc}（ComfyUI 没起来或地址不对）"}


async def _read_workflow(db: AsyncSession, project: Project, args: dict) -> dict:
    """B3：工作流结构摘要（只读）。"""
    from app.services import environment_service

    return await environment_service.read_workflow(db, project, args)


async def _list_nodes(comfy, args: dict) -> dict:
    """B4：实机节点目录（只读）。"""
    from app.comfy.client import ComfyOffline
    from app.services import environment_service

    if comfy is None:
        return {"error": "ComfyUI 客户端没接上，查不了节点目录"}
    try:
        return await environment_service.list_nodes(comfy, args)
    except ComfyOffline as exc:
        return {"error": f"ComfyUI 离线：{exc}"}


async def _submit_workflow(db: AsyncSession, project: Project, args: dict, comfy) -> dict:
    """B5：提交自构图跑一次（护栏在 environment_service 里）。"""
    from app.services import environment_service

    if comfy is None:
        return {"error": "ComfyUI 客户端没接上，提交不了工作流"}
    return await environment_service.submit_workflow(db, project, args, comfy)


async def execute_tool(
    db: AsyncSession, project: Project, name: str, arguments: str | dict,
    *, comfy=None, forge=None, llm=None,
) -> str:
    """执行工具并返回 JSON 字符串（工具消息内容）。异常也转成可读文本，让模型继续回答。"""
    try:
        args = arguments if isinstance(arguments, dict) else json.loads(arguments or "{}")
        if not isinstance(args, dict):
            args = {}
    except Exception:
        args = {}
    try:
        if name == "list_characters":
            result = await _list_characters(db, project, args)
        elif name == "get_character":
            result = await _get_character(db, project, args)
        elif name == "get_storyboard":
            result = await _get_storyboard(db, project, args)
        elif name == "list_assets":
            result = await _list_assets(db, project, args)
        elif name == "get_clarify_history":
            result = await _get_clarify_history(db, project, args)
        elif name == "inspect_image":
            result = await _inspect_image(db, project, args)
        elif name == "list_workflows":
            result = await _list_workflows(db, project, args)
        elif name == "build_workflow":
            result = await _build_workflow(db, project, args)
        elif name == "activate_workflow":
            result = await _activate_workflow(db, project, args)
        elif name == "update_workflow":
            result = await _update_workflow(db, project, args)
        elif name == "update_shot_prompt":
            result = await _update_shot_prompt(db, project, args)
        elif name == "update_character_prompt":
            result = await _update_character_prompt(db, project, args, comfy=comfy)
        elif name == "sample_workflow":
            result = await _sample_workflow(db, project, args, forge)
        elif name == "generate_shot_image":
            result = await _generate_shot_image(db, project, args, comfy)
        elif name == "generate_character_image":
            result = await _generate_character_image(db, project, args, comfy)
        elif name == "web_search":
            result = await _web_search(db, project, args)
        elif name == "read_url":
            result = await _read_url(db, project, args)
        elif name == "list_installs":
            result = _list_installs()
        elif name == "propose_install":
            result = await _propose_install(db, project, args)
        elif name == "expand_script":
            result = await _propose_flow(db, project, args, "expand")
        elif name == "extract_characters":
            result = await _propose_flow(db, project, args, "extract")
        elif name == "split_storyboard":
            result = await _propose_flow(db, project, args, "split")
        elif name == "install_node_pack":
            result = await _execute_install(db, project, args, "node_pack")
        elif name == "download_model":
            result = await _execute_install(db, project, args, "model")
        elif name == "inspect_environment":
            result = await _inspect_environment(db, project, args, comfy)
        elif name == "read_workflow":
            result = await _read_workflow(db, project, args)
        elif name == "list_nodes":
            result = await _list_nodes(comfy, args)
        elif name == "submit_workflow":
            result = await _submit_workflow(db, project, args, comfy)
        elif name == "revise_script":
            result = await _revise_script(db, project, args, llm)
        elif name == "add_scene":
            result = await _add_scene(db, project, args)
        elif name == "update_character_bio":
            result = await _update_character_bio(db, project, args)
        elif name == "compare_versions":
            result = await _compare_versions(db, project, args)
        else:
            result = {"error": f"未知工具：{name}"}
    except Exception as e:  # noqa: BLE001 - 工具失败不能让对话断掉
        result = {"error": str(e)}
    return json.dumps(result, ensure_ascii=False)


# ---- 规则兜底：模型不支持 tools 时，按问题关键词只取相关块 ----
_CHAR_WORDS = ("角色", "人物", "外貌", "形象", "人设", "长相", "服装", "道具", "设定")
_STORY_WORDS = ("分镜", "镜头", "画面", "场景", "台词", "运镜")
_ASSET_WORDS = ("图", "资产", "出图", "基准图", "立绘")
_CLARIFY_WORDS = ("澄清", "确认过", "之前说", "问答")


async def fallback_context(db: AsyncSession, project: Project, text: str) -> str:
    """关键词检索：只拼与当前问题相关的角色/分镜/资产/澄清块。"""
    blocks: list[str] = []
    chars = await _char_rows(db, project)
    mentioned = [c for c in chars if c.name and c.name in text]
    wants_char = any(w in text for w in _CHAR_WORDS)
    wants_asset = any(w in text for w in _ASSET_WORDS)
    wants_story = any(w in text for w in _STORY_WORDS)
    wants_clarify = any(w in text for w in _CLARIFY_WORDS)

    if mentioned:
        lines = ["【项目角色卡（按需检索）】"]
        for c in mentioned[:6]:
            lines.append(
                f"- {c.name}｜小传：{_clip(c.bio, 500)}｜外貌锚点：{_clip(c.anchor, 500)}"
                f"｜道具：{'、'.join(c.props or []) or '无'}｜基准图：{'已有' if c.ref_asset_id else '暂无'}"
            )
        blocks.append("\n".join(lines))
    elif wants_char and chars:
        lines = ["【项目角色（按需检索，完整资料可按名字再查）】"]
        for c in chars[:20]:
            lines.append(
                f"- {c.name}：{_clip(c.anchor or c.bio, 120)}"
                f"（基准图：{'已有' if c.ref_asset_id else '暂无'}）"
            )
        blocks.append("\n".join(lines))

    if wants_story:
        scenes = list(
            (
                await db.execute(
                    select(Scene)
                    .where(Scene.project_id == project.id)
                    .options(selectinload(Scene.shots))
                    .order_by(Scene.seq)
                )
            ).scalars().all()
        )
        if scenes:
            lines = [f"【分镜摘要】{len(scenes)} 场景 / {sum(len(s.shots) for s in scenes)} 镜"]
            for s in scenes[:20]:
                lines.append(f"- S{s.seq:02d} {s.title}：{_clip(s.summary, 80)}（{len(s.shots)} 镜）")
            blocks.append("\n".join(lines))

    if wants_asset:
        counts = dict(
            (
                await db.execute(
                    select(Asset.kind, func.count()).where(Asset.project_id == project.id).group_by(Asset.kind)
                )
            ).all()
        )
        refs = [c.name for c in chars if c.ref_asset_id]
        blocks.append(
            "【资产状态】"
            + "、".join(f"{k} {v} 张" for k, v in counts.items())
            + (f"；已有基准图：{'、'.join(refs)}" if refs else "")
        )

    if wants_clarify:
        sessions = list(
            (
                await db.execute(
                    select(ClarifySession)
                    .where(ClarifySession.project_id == project.id)
                    .order_by(ClarifySession.id.desc())
                    .limit(3)
                )
            ).scalars().all()
        )
        if sessions:
            lines = ["【已确认的澄清问答】"]
            for s in sessions:
                for item in (s.qa or [])[-4:]:
                    if item.get("a"):
                        lines.append(f"- {item.get('q', '')} → {item['a']}")
            blocks.append("\n".join(lines))

    return "\n\n".join(blocks)
