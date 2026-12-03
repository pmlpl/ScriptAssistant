"""P7：联网检索 + 安装提案/确认 token/执行 的零成本测试（不真连外网、不真装东西）。"""
import time

import httpx
import pytest

from app.services import installs, web_search
from app.services.chat_tools import execute_tool


@pytest.fixture(autouse=True)
def _clean():
    installs.PROPOSALS.clear()
    installs.JOBS.clear()
    yield
    installs.PROPOSALS.clear()
    installs.JOBS.clear()


# ---- 提案 / token 硬闸 ----
def test_proposal_rejects_non_whitelisted_source():
    with pytest.raises(ValueError, match="白名单"):
        installs.create_proposal("node_pack", "evil", "https://evil.example.com/x.git", "x")
    with pytest.raises(ValueError, match="名字不合法"):
        installs.create_proposal("node_pack", "../hack", "https://github.com/a/b.git", "x")


def test_token_is_one_time_and_kind_bound():
    p = installs.create_proposal(
        "node_pack", "ComfyUI-Foo", "https://github.com/a/ComfyUI-Foo.git", "缺节点"
    )
    assert p["status"] == "pending"
    with pytest.raises(ValueError, match="缺少 confirm_token"):
        installs.consume_token("", "node_pack")
    with pytest.raises(ValueError, match="无效"):
        installs.consume_token("self-made-token", "node_pack")  # 模型自己编的 token 不认

    approved = installs.approve(p["id"])
    token = approved["confirm_token"]
    consumed = installs.consume_token(token, "node_pack")
    assert consumed["id"] == p["id"]
    with pytest.raises(ValueError, match="已使用|已失效"):
        installs.consume_token(token, "node_pack")

    p2 = installs.create_proposal("model", "foo.pt", "https://huggingface.co/a/b/resolve/main/foo.pt", "x")
    token2 = installs.approve(p2["id"])["confirm_token"]
    with pytest.raises(ValueError, match="类型不匹配"):
        installs.consume_token(token2, "node_pack")


def test_expired_token_rejected():
    p = installs.create_proposal("model", "a.pt", "https://hf-mirror.com/a/b/resolve/main/a.pt", "x")
    token = installs.approve(p["id"])["confirm_token"]
    installs.PROPOSALS[p["id"]]["token_expires"] = time.time() - 1
    with pytest.raises(ValueError, match="过期"):
        installs.consume_token(token, "model")


def test_reject_blocks_later_approval():
    p = installs.create_proposal("model", "a.pt", "https://hf-mirror.com/a/b/resolve/main/a.pt", "x")
    installs.reject(p["id"])
    with pytest.raises(ValueError, match="不能重复确认|rejected"):
        installs.approve(p["id"])


def test_approve_and_start_runs_job(monkeypatch):
    """用户点同意就直接执行：参数都在提案里，不该依赖模型再转述一次（实测会漏执行）。"""
    p = installs.create_proposal("model", "a.pt", "https://hf-mirror.com/a/b/a.pt", "x")
    seen: dict[str, str] = {}

    def fake_start(proposal):
        seen["id"] = proposal["id"]
        return {"id": "job-x", "status": "running"}

    monkeypatch.setattr(installs, "start_execution", fake_start)
    result = installs.approve_and_start(p["id"])
    assert result["confirm_token"]
    assert result["job"]["id"] == "job-x"
    assert seen["id"] == p["id"]
    assert installs.get_proposal(p["id"])["status"] == "executing"


# ---- 执行器（不跑真实命令） ----
async def test_node_pack_install_runs_clone_and_pip(tmp_path, monkeypatch):
    monkeypatch.setattr(installs.settings, "comfyui_dir", str(tmp_path))
    (tmp_path / ".venv" / "Scripts").mkdir(parents=True)
    (tmp_path / ".venv" / "Scripts" / "python.exe").write_text("", encoding="utf-8")
    calls: list[list[str]] = []

    async def fake_cmd(job, args):
        calls.append(args)
        if args[0] == "git" and "clone" in args:
            dest = tmp_path / "custom_nodes" / "ComfyUI-Foo"
            dest.mkdir(parents=True)
            (dest / "requirements.txt").write_text("x", encoding="utf-8")

    monkeypatch.setattr(installs, "_cmd", fake_cmd)
    proposal = installs.create_proposal(
        "node_pack", "ComfyUI-Foo", "https://github.com/a/ComfyUI-Foo.git", "x"
    )
    job = {"id": "j1", "status": "running", "phase": "", "message": "", "log": []}
    await installs._install_node_pack(job, proposal)
    assert calls[0][0] == "git" and "clone" in calls[0]
    assert "pip" in calls[1] and "requirements.txt" in " ".join(calls[1])
    assert "重启 ComfyUI" in job["message"]


def test_huggingface_url_falls_back_to_mirror(monkeypatch):
    monkeypatch.setattr(installs.settings, "hf_endpoint", "https://hf-mirror.com")
    assert (
        installs._resolve_download_url(
            "https://huggingface.co/Bingsu/adetailer/resolve/main/hand_yolov8n.pt"
        )
        == "https://hf-mirror.com/Bingsu/adetailer/resolve/main/hand_yolov8n.pt"
    )
    assert (
        installs._resolve_download_url("https://example.com/a.pt")
        == "https://example.com/a.pt"
    )


def test_git_url_falls_back_to_mirror(monkeypatch):
    """GitHub 直连不通时加镜像前缀；未配置镜像则原样克隆。"""
    monkeypatch.setattr(installs.settings, "github_mirror", "https://gh-proxy.com/")
    assert (
        installs._resolve_git_url("https://github.com/a/b")
        == "https://gh-proxy.com/https://github.com/a/b"
    )
    monkeypatch.setattr(installs.settings, "github_mirror", "")
    assert installs._resolve_git_url("https://github.com/a/b") == "https://github.com/a/b"


def test_error_brief_extracts_node_errors():
    """ComfyUI 的 400 带 node_errors：助手要能读到「哪个节点、什么原因」，而不是一坨 JSON。"""
    import httpx

    from app.comfy.client import _error_brief

    resp = httpx.Response(
        400,
        json={
            "error": {
                "type": "prompt_outputs_failed_validation",
                "message": "Prompt outputs failed validation",
            },
            "node_errors": {
                "12": {
                    "class_type": "IPAdapterUnifiedLoader",
                    "errors": [
                        {"message": "Cannot execute because node IPAdapterUnifiedLoader does not exist."}
                    ],
                }
            },
        },
    )
    brief = _error_brief(resp)
    assert "IPAdapterUnifiedLoader" in brief
    assert "does not exist" in brief


def test_list_installs_reports_recent_job(monkeypatch):
    """list_installs 必须带出任务状态与日志尾巴，否则助手只能凭对话记忆瞎猜。"""
    from app.services import installs

    job = {
        "id": "j-test-1",
        "kind": "node_pack",
        "name": "ComfyUI-Bar",
        "status": "error",
        "phase": "失败",
        "message": "命令失败（exit 128）",
        "log": ["$ git clone x", "fatal: unable to access"],
        "started_at": "2026-12-03T10:00:00",
    }
    monkeypatch.setitem(installs.JOBS, job["id"], job)
    data = installs.list_installed()
    hit = [j for j in data["jobs"] if j["id"] == job["id"]]
    assert hit and hit[0]["status"] == "error"
    assert any("fatal" in line for line in hit[0]["log_tail"])


def test_list_installs_tool_exposed():
    from app.services.chat_tools import TOOL_DEFS

    assert "list_installs" in [t["function"]["name"] for t in TOOL_DEFS]


async def test_cmd_works_without_subprocess_support():
    """uvicorn 在 Windows 用 SelectorEventLoop，create_subprocess_exec 会抛无消息的
    NotImplementedError（任务只剩「失败」）；_cmd 必须走线程 + 同步 subprocess。"""
    import sys

    from app.services import installs

    job: dict = {"log": []}
    await installs._cmd(job, [sys.executable, "-c", "print('ok')"])
    assert any("ok" in line for line in job["log"])


async def test_cmd_failure_keeps_reason():
    import sys

    from app.services import installs

    job: dict = {"log": []}
    with pytest.raises(ValueError, match="命令失败"):
        await installs._cmd(
            job, [sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"]
        )
    assert any("boom" in line for line in job["log"])


def test_list_installed_reads_dirs(tmp_path, monkeypatch):
    models = tmp_path / "models" / "ultralytics" / "bbox"
    models.mkdir(parents=True)
    (models / "face_yolov8m.pt").write_bytes(b"0" * 2048)
    nodes = tmp_path / "custom_nodes"
    (nodes / "ComfyUI-Impact-Pack").mkdir(parents=True)
    monkeypatch.setattr(installs.settings, "comfyui_dir", str(tmp_path))
    monkeypatch.setattr(installs.settings, "comfyui_models_dir", str(tmp_path / "models"))
    out = installs.list_installed()
    assert [p["name"] for p in out["node_packs"]] == ["ComfyUI-Impact-Pack"]
    assert out["models"][0]["name"] == "face_yolov8m.pt"


# ---- 工具层 ----
async def test_propose_install_tool_returns_confirm_and_install_needs_token():
    class _P:
        id = 1

    class _Db:
        async def commit(self):
            pass

    raw = await execute_tool(
        _Db(), _P(), "propose_install",
        {"kind": "model", "name": "face_yolov8m.pt",
         "url": "https://hf-mirror.com/a/b/resolve/main/face_yolov8m.pt", "reason": "缺检测模型"},
    )
    import json as _json

    data = _json.loads(raw)
    assert data["confirm"]["name"] == "face_yolov8m.pt"
    assert data["status"] == "pending_user_approval"

    blocked = _json.loads(
        await execute_tool(_Db(), _P(), "download_model", {"confirm_token": "fake"})
    )
    assert "confirm_token" in blocked["error"]


# ---- 联网检索（MockTransport） ----
async def test_search_maps_results_and_caps_count(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/tools/search")
        payload = request.read().decode()
        assert "custom node" in payload
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "A", "url": "https://github.com/a/b", "summary": "s" * 2000,
                     "site_name": "GitHub", "date": "2026-01-01", "authority": 3}
                ]
            },
        )

    async def cfg(_db):
        return {"base_url": "https://api.deepseek.com/v1", "api_key": "k"}

    monkeypatch.setattr(web_search, "_cfg", cfg)
    monkeypatch.setattr(
        web_search, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    out = await web_search.search(None, "custom node", count=99)
    assert out["count"] == 1
    assert out["results"][0]["url"] == "https://github.com/a/b"
    assert len(out["results"][0]["summary"]) <= 1200


async def test_search_reports_unsupported_endpoint(monkeypatch):
    async def cfg(_db):
        return {"base_url": "https://api.deepseek.com/v1", "api_key": "k"}

    monkeypatch.setattr(web_search, "_cfg", cfg)
    monkeypatch.setattr(
        web_search, "_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404))),
    )
    with pytest.raises(ValueError, match="404"):
        await web_search.search(None, "x")


async def test_search_base_without_v1_is_normalized(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.deepseek.com/v1/tools/search"
        return httpx.Response(200, json={"results": []})

    async def cfg(_db):
        return {"base_url": "https://api.deepseek.com", "api_key": "k"}

    monkeypatch.setattr(web_search, "_cfg", cfg)
    monkeypatch.setattr(
        web_search, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await web_search.search(None, "x")


async def test_search_disabled_for_non_deepseek_provider(monkeypatch):
    """换 GLM 等供应商时 auto 不会乱调 /tools/search，而是明确报未配置。"""

    async def cfg(_db):
        return {"base_url": "https://open.bigmodel.cn/api/paas/v4", "api_key": "k"}

    monkeypatch.setattr(web_search, "_cfg", cfg)
    with pytest.raises(ValueError, match="没有配置联网检索"):
        await web_search.search(None, "x")


async def test_search_base_url_can_override_provider(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith("https://api.deepseek.com/v1/tools/search")
        assert request.headers["authorization"] == "Bearer search-key"
        return httpx.Response(200, json={"results": []})

    async def cfg(_db):
        return {
            "base_url": "https://open.bigmodel.cn/api/paas/v4",
            "api_key": "llm-key",
            "search_kind": "deepseek_tools",
            "search_base_url": "https://api.deepseek.com/v1",
            "search_api_key": "search-key",
        }

    monkeypatch.setattr(web_search, "_cfg", cfg)
    monkeypatch.setattr(
        web_search, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    out = await web_search.search(None, "x")
    assert out["provider"] == "deepseek_tools"


async def test_fetch_returns_content(monkeypatch):
    async def cfg(_db):
        return {"base_url": "https://api.deepseek.com/v1", "api_key": "k"}

    monkeypatch.setattr(web_search, "_cfg", cfg)
    monkeypatch.setattr(
        web_search, "_client",
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"url": "https://github.com/a/b", "content": "README"})
            )
        ),
    )
    out = await web_search.fetch(None, "https://github.com/a/b")
    assert out["content"] == "README"


async def test_chat_emits_confirm_event_for_install_proposal(client, make_project):
    from tests.test_expand_sse import _parse_sse

    p = await make_project()
    r = await client.post(
        f"/api/projects/{p['id']}/chat", json={"text": "渲染的时候缺节点，帮我装个插件"}
    )
    events = _parse_sse(r.text)
    confirms = [d for e, d in events if e == "confirm"]
    assert confirms, f"没有 confirm 事件：{[e for e, _ in events]}"
    assert confirms[0]["kind"] == "node_pack"
    assert confirms[0]["proposal_id"]
    assert events[-1][0] == "done"
