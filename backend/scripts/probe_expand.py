"""复现 expand 的 LLM 调用段（不含 DB），异常原样打印。"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.services.llm_client import LLMClient, SYSTEM_EXPAND

IDEA = "本科毕业男生去离家很远的城市工作，找房时被一个年轻女房东注意到，她默默把租房信息贴上告示墙。男生拍照对比后发现她的房子温馨整洁房租低，缺点是合租。签合同后才发现房东是女生，她说急着用钱。朝夕相处两人越走越近，一次喝酒合照发朋友圈被家人发现，最后在一起。"


async def main():
    out = Path(__file__).parent / "expand_probe.tmp.out"
    lines = []
    llm = LLMClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    try:
        n = 0
        parts = []
        async for token in llm.chat_stream(SYSTEM_EXPAND, IDEA):
            n += 1
            parts.append(token)
            if n <= 3:
                lines.append(f"token[{n}]={token!r}")
        script = "".join(parts)
        lines.append(f"tokens={n}, 总长={len(script)}")
        lines.append(f"开头: {script[:120]!r}")
        lines.append(f"结尾: {script[-120:]!r}")
    except Exception as e:
        import traceback

        lines.append("异常: " + traceback.format_exc())
    out.write_text("\n".join(lines), encoding="utf-8")


asyncio.run(main())
print("done")
