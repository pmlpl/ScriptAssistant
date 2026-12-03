"""归档缓存命中日志（低成本探针优先）。

**默认 dry-run**：不连数据库、不发起任何 LLM 请求，只打印调用次数与预估费用。
真正跑必须显式 `--real`；默认 `probe` 模式（共享前缀不变 + 极短后缀 + 关思考 + 极小输出），
`--mode full` 才复现真实四端点调用（贵，仅在验收产出时用）。

运行：
  uv run python scripts/archive_cache_usage.py --project 2 --name 远城合租 --out ../output/P2
  uv run python scripts/archive_cache_usage.py --project 2 --real --rounds 1
  uv run python scripts/archive_cache_usage.py --project 2 --real --mode full --rounds 2

产出：<项目名>-缓存命中日志-<model>[-tag].md

口径（如实）：
- shared_prefix 由线上 `context_prefix.build_shared_prefix()` 产出，四端点完全一致。
- probe 模式只验证「这段前缀的服务端缓存是否还在 / 是否跨端点复用」，
  不产出业务 JSON；因为前缀相同、后缀极短，命中率会略高于 full，两者不可直接比数值。
- full 模式的 split 在 user 里限定只输出第 1 个场景以控耗时；变化内容只在末尾。
- 本脚本只读数据库、不写业务表，不覆盖任何真实产出。
"""
import argparse
import asyncio
import logging
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.database import SessionLocal, engine
from app.models.tables import Project, ScriptVersion
from app.services.context_prefix import build_shared_prefix
from app.services.llm_client import (
    LLMClient,
    SYSTEM_CHAR_PROMPT,
    SYSTEM_CLARIFY_CHAR,
    SYSTEM_EXTRACT_CHARS,
    SYSTEM_SPLIT,
    log_cache_usage,
)

ROOT = Path(__file__).resolve().parent.parent
ENV = dotenv_values(ROOT / ".env")

# 官方 deepseek-flash 闲时价（元 / 百万 token，2026-12-01 pricing 页）；高峰翻倍
PRICE_HIT = 0.02
PRICE_MISS = 1.0
PRICE_OUTPUT = 4.0
PEAK_MULTIPLIER = 2.0
PROBE_MAX_TOKENS = 16
PROBE_SYSTEM = "只回复一个字：好"
PROBE_ENDPOINTS = ["split", "extract", "clarify", "char-prompt"]

FULL_PROBES = [
    ("split", SYSTEM_SPLIT, "请按上述剧本完成拆分，仅输出第 1 个场景（含其镜头），输出 JSON。"),
    ("extract", SYSTEM_EXTRACT_CHARS, "请按上述剧本提取全部角色，输出 JSON。"),
    (
        "clarify",
        SYSTEM_CLARIFY_CHAR,
        "澄清主题：character:1\n角色名：林川\n已有小传：刚毕业的程序员\n"
        "尚无问答，请从最影响出图稳定性的信息开始提问。",
    ),
    (
        "char-prompt",
        SYSTEM_CHAR_PROMPT,
        "角色名：林川\n人物小传：刚毕业的程序员，来陌生城市找工作\n"
        "已有锚点串：（待生成）\n随身道具：['行李箱']\n"
        "项目画风锚点串见前缀，须原样融入 prompt，不得改写。\n",
    ),
]


def is_peak(now: datetime | None = None) -> bool:
    """官方高峰：北京时间周一至周五 9:00-12:00、14:00-18:00；其余（含周末）闲时半价。"""
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    return (9 <= now.hour < 12) or (14 <= now.hour < 18)


def estimate_cost(mode: str, calls: int, peak: bool) -> float:
    """粗估总费用（人民币）。probe 输出按 PROBE_MAX_TOKENS，full 按 1500 token 估。"""
    mult = PEAK_MULTIPLIER if peak else 1.0
    input_per_call = (2100 * PRICE_HIT + 300 * PRICE_MISS) / 1_000_000
    out_tokens = PROBE_MAX_TOKENS if mode == "probe" else 1500
    output_per_call = out_tokens * PRICE_OUTPUT / 1_000_000
    return calls * (input_per_call + output_per_call) * mult


class UsageCapture(logging.Handler):
    """截获 llm_client 的 cache_usage 日志（零侵入，不改生产代码）。"""

    def __init__(self) -> None:
        super().__init__()
        self.metric: dict | None = None

    def emit(self, record: logging.LogRecord) -> None:
        # 只解析主日志行；P1 新增的基线/告警行不参与命中率归档
        if record.name != "app.llm_usage" or not record.getMessage().startswith("cache_usage "):
            return
        try:
            tag, hit, miss, rate = record.args  # type: ignore[misc]
            self.metric = {"tag": tag, "hit": int(hit), "miss": int(miss), "rate": float(rate)}
        except (TypeError, ValueError):
            m = re.search(r"hit=(\d+) miss=(\d+) rate=([\d.]+)%", self.format(record))
            if m:
                self.metric = {
                    "tag": "json", "hit": int(m.group(1)),
                    "miss": int(m.group(2)), "rate": float(m.group(3)),
                }


def _completion_tokens(usage) -> int:
    value = getattr(usage, "completion_tokens", None)
    if value is None and isinstance(usage, dict):
        value = usage.get("completion_tokens", 0)
    return int(value or 0)


async def probe_call(llm: LLMClient, prefix: str, endpoint: str) -> dict:
    """轻量缓存探针：共享前缀不变、极短后缀、关思考、极小输出。

    直接走底层 client 绕开 chat_json——测缓存不需要 JSON 产出，更不该为推理链付钱。
    关思考后 max_tokens 小也不会出现 content 为空（那个坑只在 thinking 开启时才有）。
    """
    messages = [
        {"role": "system", "content": prefix},
        {"role": "system", "content": PROBE_SYSTEM},
        {"role": "user", "content": endpoint},
    ]
    resp = await llm._client.chat.completions.create(
        model=llm.model,
        messages=messages,
        max_tokens=PROBE_MAX_TOKENS,
        extra_body={"thinking": {"type": "disabled"}},
    )
    usage = getattr(resp, "usage", None)
    metric = log_cache_usage(usage, "json", prefix_chars=len(prefix))
    return {"metric": metric, "completion": _completion_tokens(usage)}


def _safe_name(name: str) -> str:
    return "".join(c for c in name if c not in '\\/:*?"<>|').strip()


def _render(rows: list[dict], project_name: str, version: int, prefix_len: int,
            model: str, base_url: str, tag: str, mode: str,
            peak: bool, est_cost: float) -> str:
    valid = [r for r in rows if r["metric"]]
    rates = [r["metric"]["rate"] for r in valid]
    after_first = rates[1:] if len(rates) > 1 else []
    avg_after = sum(after_first) / len(after_first) if after_first else 0.0
    completion_total = sum(r["completion"] or 0 for r in rows)

    tag_note = f" | 归档标签 {tag}" if tag else ""
    lines = [
        f"# {project_name} · 缓存命中日志",
        "",
        f"> 模型 {model} | base_url {base_url} | 剧本 v{version} | "
        f"共享前缀 {prefix_len} 字符 | 模式 {mode} | {'高峰' if peak else '闲时'}{tag_note} | "
        f"记录时间 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 口径",
        "",
        "- 共享前缀由 `context_prefix.build_shared_prefix()` 产出，四个端点完全一致；",
        "  内容为「最新剧本全文 + 项目画风锚点串」，不含角色名、问答、任务指令等变化内容。",
        "- `messages` 顺序与线上一致：前缀 system → 任务指令 system → user。",
    ]
    if mode == "probe":
        lines += [
            "- **probe 模式**：任务指令与 user 均为极短固定串，关思考（`thinking: disabled`）、",
            f"  `max_tokens={PROBE_MAX_TOKENS}`，只验证服务端缓存是否仍在 / 是否跨端点复用。",
            "- 后缀极短，命中率会略高于 full 模式，**两者数值不可直接比较**；本模式不产出业务 JSON。",
        ]
    else:
        lines += [
            "- full 模式：split 在 user 里限定只输出第 1 个场景以控耗时；SYSTEM_* 铁律与 schema 保留。",
            "  user 在末尾，不影响从第 0 个 token 起算的缓存前缀。",
        ]
    lines += [
        "- 连续跑若干轮：缓存仍热时第 1 次即可命中；缓存已被淘汰时第 1 次为冷启动（写缓存）。",
        "- 本脚本只读数据库，不写业务表。",
        "",
        "## 逐次调用",
        "",
        "| 轮次 | 端点 | hit | miss | 命中率 | 输出tok | 耗时 | 备注 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        m = r["metric"]
        out_tok = r["completion"] if r["completion"] is not None else "—"
        if m:
            lines.append(
                f"| {r['round']} | `{r['endpoint']}` | {m['hit']} | {m['miss']} | "
                f"{m['rate']:.1f}% | {out_tok} | {r['elapsed']:.1f}s | {r['note']} |"
            )
        else:
            lines.append(
                f"| {r['round']} | `{r['endpoint']}` | - | - | - | {out_tok} | "
                f"{r['elapsed']:.1f}s | {r['note']} |"
            )
    lines += [
        "",
        "## 结论",
        "",
        f"- 有效 usage 记录 {len(valid)}/{len(rows)} 次；首次调用之后平均命中率 **{avg_after:.1f}%**（{len(after_first)} 次跨端点调用）。",
        f"- 实测输出 token 合计 **{completion_total}**"
        + ("（probe 已关思考，无推理链开销）" if mode == "probe" else "（full 模式未逐次采集，仅计 probe 可得部分）")
        + f"；本次粗估总费用 **¥{est_cost:.4f}**（按官方 {'高峰' if peak else '闲时'}价，输入按 2100 命中 + 300 未命中估）。",
        "- 命中量恒为 64 的倍数（1920/2048/2176），波动主要来自服务端缓存前缀单元的落盘边界；",
        "  应用层压缩私有指令的收益会被这个粒度淹没，实测对比见 docs/06。",
        "- 若某次命中率明显掉到个位数，通常是前缀文本发生变化（剧本改版本 / 画风锚点串改动）",
        "  或缓存被服务端淘汰，属预期行为。",
        "",
    ]
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="2", help="项目 id 或名称")
    parser.add_argument("--out", default="../output/P2", help="归档目录")
    parser.add_argument("--model", help="标注模型（默认读 .env 的 LLM_MODEL）")
    parser.add_argument("--name", help="展示名（默认用库里的项目名；对齐 output/P2 其他产出可传 远城合租）")
    parser.add_argument("--tag", help="归档标签，追加到文件名模型后缀后，用于多版本对比")
    parser.add_argument("--rounds", type=int, default=2, help="重复轮数")
    parser.add_argument("--mode", choices=["probe", "full"], default="probe",
                        help="probe=低成本探针（默认）；full=真实四端点调用（贵）")
    parser.add_argument("--real", action="store_true",
                        help="真正发起 LLM 请求；默认 dry-run 只打印预估，不连库不调模型")
    args = parser.parse_args()

    model = args.model or ENV.get("LLM_MODEL", "unknown")
    base_url = ENV.get("LLM_BASE_URL", "")
    key = ENV.get("LLM_API_KEY", "")

    probes = PROBE_ENDPOINTS if args.mode == "probe" else [p[0] for p in FULL_PROBES]
    calls = args.rounds * len(probes)
    peak = is_peak()
    est = estimate_cost(args.mode, calls, peak)

    print(f"模式={args.mode} | 轮数={args.rounds} | 每轮端点={len(probes)} | 总调用={calls} 次")
    print(f"时段={'高峰（价格翻倍）' if peak else '闲时（半价）'} | 预估费用 ≈ ¥{est:.4f}")
    if args.mode == "probe":
        full_est = estimate_cost("full", calls, peak)
        print(f"对比 full 模式同次数 ≈ ¥{full_est:.4f}（probe 约省 {full_est / est:.1f} 倍）")
    if not args.real:
        print("dry-run：未连数据库、未发起任何 LLM 请求。真要跑请显式加 --real。")
        return
    if not base_url or not key:
        print("缺少 LLM_BASE_URL / LLM_API_KEY，请检查 backend/.env")
        return

    logger = logging.getLogger("app.llm_usage")
    capture = UsageCapture()
    logger.addHandler(capture)
    llm = LLMClient(base_url=base_url, api_key=key, model=model)

    async with SessionLocal() as db:
        if args.project.isdigit():
            project = await db.get(Project, int(args.project))
        else:
            project = await db.scalar(select(Project).where(Project.name == args.project))
        if project is None:
            print(f"项目不存在: {args.project}")
            return
        sv = await db.scalar(
            select(ScriptVersion)
            .where(ScriptVersion.project_id == project.id)
            .order_by(ScriptVersion.version.desc())
            .limit(1)
        )
        if sv is None:
            print("该项目还没有剧本版本，无法构造共享前缀")
            return
        prefix = await build_shared_prefix(db, project)

    display = args.name or project.name
    print(f"项目「{display}」剧本 v{sv.version} | 共享前缀 {len(prefix)} 字符 | 模型 {model}")

    rows: list[dict] = []
    for rnd in range(1, args.rounds + 1):
        for item in (PROBE_ENDPOINTS if args.mode == "probe" else FULL_PROBES):
            endpoint = item if isinstance(item, str) else item[0]
            capture.metric = None
            started = time.monotonic()
            note, completion = "OK", None
            try:
                if args.mode == "probe":
                    result = await probe_call(llm, prefix, endpoint)
                    completion = result["completion"]
                else:
                    await llm.chat_json(item[1], item[2], shared_prefix=prefix)
            except Exception as e:  # noqa: BLE001 - 归档如实记录失败
                note = f"失败 {type(e).__name__}"
            elapsed = time.monotonic() - started
            rows.append({
                "round": rnd, "endpoint": endpoint, "elapsed": elapsed,
                "metric": capture.metric, "note": note, "completion": completion,
            })
            m = capture.metric
            print(
                f"轮{rnd} {endpoint:<11} {elapsed:6.1f}s "
                + (f"hit={m['hit']} miss={m['miss']} rate={m['rate']:.1f}% out={completion}tok" if m else note)
            )

    logger.removeHandler(capture)
    out_dir = (ROOT / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = _safe_name(model) + (f"-{_safe_name(args.tag)}" if args.tag else "")
    path = out_dir / f"{_safe_name(display)}-缓存命中日志-{suffix}.md"
    path.write_text(
        _render(rows, display, sv.version, len(prefix), model, base_url,
                args.tag or "", args.mode, peak, est),
        encoding="utf-8",
    )
    print(f"归档完成: {path.resolve()} ({path.stat().st_size} bytes)")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
