"""dispatch_snapshot.py — 从本地触发 GitHub Actions 里的每日快照。

用途有两个，都在配「外部定时器」前后用得上：

  1. **配之前先验证令牌**。cron-job.org 那边配错了只会静默 401，很难查。
     这里 `--check` 用同一套请求头打一次 GET，能立刻分清是令牌没权限、
     仓库名写错，还是工作流不在默认分支上。
  2. **平时当手动补抓**。比打开浏览器点 Run workflow 快，而且能 `--wait` 等结果。

令牌从哪来（按优先级）
----------------------
  --token github_pat_xxx
  环境变量 GH_TOKEN / GH_PAT
  项目根目录的 .gh_token 文件（已 gitignore，内容就是令牌一行）

令牌权限（fine-grained PAT）：Repository access 只选这一个仓库，
Permissions → **Actions: Read and write**，其余全 None。不需要 Contents 写权限。

跑：
  python tools/dispatch_snapshot.py --check
  python tools/dispatch_snapshot.py --mode auto
  python tools/dispatch_snapshot.py --mode full --wait
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = "NikkiL-debug/cn-macro-monitor"
WORKFLOW = "daily_snapshot.yml"
BRANCH = "main"
ROOT = Path(__file__).resolve().parent.parent

API = "https://api.github.com"
# 本机 HTTP_PROXY 常常没在监听，走代理会直接 10061。GitHub API 能直连，就别绕。
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _token(argv: list[str]) -> str:
    if "--token" in argv:
        i = argv.index("--token")
        if i + 1 < len(argv):
            return argv[i + 1].strip()
    for k in ("GH_TOKEN", "GH_PAT", "GITHUB_TOKEN"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    f = ROOT / ".gh_token"
    if f.exists():
        return f.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    return ""


def _call(path: str, token: str, method: str = "GET", body: dict | None = None):
    """返回 (status, 解析后的 body 或原始文本)。4xx 不抛异常，交给调用方判。"""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with _OPENER.open(req, timeout=30) as r:
            raw = r.read().decode("utf-8", "replace")
            try:
                return r.status, json.loads(raw) if raw.strip() else {}
            except Exception:
                return r.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw) if raw.strip() else {}
        except Exception:
            return e.code, raw
    except Exception as e:                     # 连不上 / 超时 / DNS
        return 0, str(e)


def _explain(status: int, body) -> str:
    msg = body.get("message") if isinstance(body, dict) else str(body)[:200]
    if status in (401,):
        return "令牌无效或已过期（401）。重新生成一个 PAT 再试。"
    if status == 403:
        return f"令牌权限不够（403：{msg}）。fine-grained 需要 Actions: Read and write。"
    if status == 404:
        return ("找不到仓库或工作流（404）。三种常见原因：① 仓库名拼错；"
                "② 令牌没勾这个仓库；③ 工作流文件不在 main 上。")
    if status == 422:
        return f"请求体不合法（422：{msg}）。mode 只能是 auto / full / ensure-last。"
    return f"HTTP {status}：{msg}"


def check(token: str) -> int:
    print(f"仓库 {REPO}  工作流 {WORKFLOW}  分支 {BRANCH}")
    status, body = _call(f"/repos/{REPO}", token)
    if status != 200:
        print("✗ 读仓库失败：" + _explain(status, body))
        return 1
    print(f"✓ 能读到仓库（private={body.get('private')}，默认分支 {body.get('default_branch')}）")

    status, body = _call(f"/repos/{REPO}/actions/workflows/{WORKFLOW}", token)
    if status != 200:
        print("✗ 读工作流失败：" + _explain(status, body))
        return 1
    print(f"✓ 能读到工作流：{body.get('name')}（state={body.get('state')}）")
    if body.get("state") != "active":
        print("  ⚠ 工作流不是 active，触发会被忽略。")
    print("\n令牌可用。cron-job.org 里填的就是下面这套请求：")
    print(f"  POST {API}/repos/{REPO}/actions/workflows/{WORKFLOW}/dispatches")
    print('  {"ref":"main","inputs":{"mode":"auto"}}')
    return 0


def dispatch(token: str, mode: str, wait: bool) -> int:
    t0 = datetime.now(timezone.utc)
    status, body = _call(
        f"/repos/{REPO}/actions/workflows/{WORKFLOW}/dispatches",
        token, "POST", {"ref": BRANCH, "inputs": {"mode": mode}},
    )
    if status != 204:
        print("✗ 触发失败：" + _explain(status, body))
        return 1
    print(f"✓ 已触发（mode={mode}），GitHub 返回 204。")
    print(f"  https://github.com/{REPO}/actions/workflows/{WORKFLOW}")

    if not wait:
        print("  加 --wait 可以在这里等它跑完。")
        return 0

    # 等"这次"的运行出现：按创建时间倒序取第一条，且创建时间不早于触发时刻。
    run = None
    for _ in range(30):
        time.sleep(6)
        status, body = _call(f"/repos/{REPO}/actions/runs?per_page=5", token)
        if status != 200:
            continue
        for r in body.get("workflow_runs") or []:
            created = datetime.fromisoformat(r["created_at"].replace("Z", "+00:00"))
            if created >= t0.replace(microsecond=0):
                run = r
                break
        if run:
            break
    if not run:
        print("⚠ 3 分钟内没看到新的运行记录（GitHub 偶尔延迟登记）。去 Actions 页面看一眼。")
        return 0

    print(f"  运行 #{run['run_number']}：{run['html_url']}")
    for _ in range(90):                       # 最多约 15 分钟
        if run.get("status") == "completed":
            break
        time.sleep(10)
        status, body = _call(f"/repos/{REPO}/actions/runs/{run['id']}", token)
        if status == 200:
            run = body
            print(f"    {run['status']} …")
    print(f"  结论：{run.get('conclusion')}")
    return 0 if run.get("conclusion") == "success" else 1


def main(argv: list[str]) -> int:
    token = _token(argv)
    if not token:
        print("没找到令牌。用 --token、环境变量 GH_TOKEN，或在项目根放一个 .gh_token 文件。")
        return 2
    if "--check" in argv:
        return check(token)
    mode = "auto"
    if "--mode" in argv:
        i = argv.index("--mode")
        if i + 1 < len(argv):
            mode = argv[i + 1].strip()
    if mode not in ("auto", "full", "ensure-last"):
        print("mode 只能是 auto / full / ensure-last")
        return 2
    return dispatch(token, mode, "--wait" in argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
