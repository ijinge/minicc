"""工具定义与执行辅助逻辑。

可以把这个文件看成 agent 的能力白名单：模型能申请哪些动作、这些动作
如何做参数校验，以及最终如何执行，都是在这里定义的。

支持三种类型的工具：
1. 内置工具（BASE_TOOL_SPECS）- 文件操作、shell 执行等
2. MCP 工具 - 通过 MCP 服务器提供的外部工具
3. Skill 工具 - 通过 Skill 系统提供的能力
"""

import shutil
import subprocess
import textwrap
from functools import partial

from .workspace import IGNORED_PATH_NAMES, clip


def _build_mcp_tools(agent):
    try:
        from .mcp_tools import build_mcp_tool_registry

        return build_mcp_tool_registry(agent)
    except ImportError:
        return {}


def _build_skill_tools(agent):
    try:
        from .skill_tools import build_skill_tool_registry

        return build_skill_tool_registry(agent)
    except ImportError:
        return {}

BASE_TOOL_SPECS = {
    "list_files": {
        "schema": {"path": "str='.'"},
        "risky": False,
        "description": "List files in the workspace.",
    },
    "read_file": {
        "schema": {"path": "str", "start": "int=1", "end": "int=200"},
        "risky": False,
        "description": "Read a UTF-8 file by line range.",
    },
    "search": {
        "schema": {"pattern": "str", "path": "str='.'"},
        "risky": False,
        "description": "Search the workspace with rg or a simple fallback.",
    },
    "run_shell": {
        "schema": {"command": "str", "timeout": "int=20"},
        "risky": True,
        "description": "Run a shell command in the repo root.",
    },
    "write_file": {
        "schema": {"path": "str", "content": "str"},
        "risky": True,
        "description": "Write a text file.",
    },
    "patch_file": {
        "schema": {"path": "str", "old_text": "str", "new_text": "str"},
        "risky": True,
        "description": "Replace one exact text block in a file.",
    },
    "write_plan": {
        "schema": {"steps": "list[dict]"},
        "risky": False,
        "description": "Create or update the task plan. Each step: {id, title, description, depends_on: []}.",
    },
    "plan_status": {
        "schema": {},
        "risky": False,
        "description": "Get the current plan status, progress, and metrics.",
    },
    "load_skill": {
        "schema": {"name": "str"},
        "risky": False,
        "description": "Load a skill's full content into the current session. The skill content will be injected into the prompt for subsequent LLM calls. Available skills: skill_*.",
    },
    "unload_skill": {
        "schema": {"name": "str"},
        "risky": False,
        "description": "Unload a previously loaded skill from the current session.",
    },
    "list_skills": {
        "schema": {},
        "risky": False,
        "description": "List all available skills and their descriptions.",
    },
}

DELEGATE_TOOL_SPEC = {
    "schema": {"task": "str", "max_steps": "int=3"},
    "risky": False,
    "description": "Ask a bounded read-only child agent to investigate.",
}

TOOL_EXAMPLES = {
    "list_files": '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
    "read_file": '<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>',
    "search": '<tool>{"name":"search","args":{"pattern":"binary_search","path":"."}}</tool>',
    "run_shell": '<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>',
    "write_file": '<tool name="write_file" path="binary_search.py"><content>def binary_search(nums, target):\n    return -1\n</content></tool>',
    "patch_file": '<tool name="patch_file" path="binary_search.py"><old_text>return -1</old_text><new_text>return mid</new_text></tool>',
    "delegate": '<tool>{"name":"delegate","args":{"task":"inspect README.md","max_steps":3}}</tool>',
    "write_plan": '<tool>{"name":"write_plan","args":{"steps":[{"id":"1","title":"Read auth.py","description":"Understand current auth implementation"},{"id":"2","title":"Add OAuth","description":"Implement GitHub OAuth login","depends_on":["1"]}]}}</tool>',
    "plan_status": '<tool>{"name":"plan_status","args":{}}</tool>',
}


def build_tool_registry(agent):
    # 工具不是动态发现的，而是显式注册的。
    # 这样模型看到的是一个有边界、可审计的动作集合。
    tools = {
        name: {**spec, "run": partial(_TOOL_RUNNERS[name], agent)}
        for name, spec in BASE_TOOL_SPECS.items()
    }
    # 子 agent 是刻意做成受限能力的：一旦深度耗尽，
    # 就连 delegate 这个工具都不再暴露给模型。
    if agent.depth < agent.max_depth:
        tools["delegate"] = {**DELEGATE_TOOL_SPEC, "run": partial(tool_delegate, agent)}

    # 集成 MCP 工具
    mcp_tools = _build_mcp_tools(agent)
    tools.update(mcp_tools)

    # 集成 Skill 工具
    skill_tools = _build_skill_tools(agent)
    tools.update(skill_tools)

    return tools


def tool_example(name):
    return TOOL_EXAMPLES.get(name, "")


def validate_tool(agent, name, args):
    args = args or {}

    if name == "list_files":
        path = agent.path(args.get("path", "."))
        if not path.is_dir():
            raise ValueError("path is not a directory")
        return

    if name == "read_file":
        path = agent.path(args["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        start = int(args.get("start", 1))
        end = int(args.get("end", 200))
        if start < 1 or end < start:
            raise ValueError("invalid line range")
        return

    if name == "search":
        pattern = str(args.get("pattern", "")).strip()
        if not pattern:
            raise ValueError("pattern must not be empty")
        agent.path(args.get("path", "."))
        return

    if name == "run_shell":
        command = str(args.get("command", "")).strip()
        if not command:
            raise ValueError("command must not be empty")
        timeout = int(args.get("timeout", 20))
        if timeout < 1 or timeout > 120:
            raise ValueError("timeout must be in [1, 120]")
        return

    if name == "write_file":
        path = agent.path(args["path"])
        if path.exists() and path.is_dir():
            raise ValueError("path is a directory")
        if "content" not in args:
            raise ValueError("missing content")
        return

    if name == "patch_file":
        # patch_file 故意做得很严格：old_text 必须精确命中且只能出现一次，
        # 这样修改行为才是确定的，失败原因也更容易解释。
        path = agent.path(args["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        old_text = str(args.get("old_text", ""))
        if not old_text:
            raise ValueError("old_text must not be empty")
        if "new_text" not in args:
            raise ValueError("missing new_text")
        text = path.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count != 1:
            raise ValueError(f"old_text must occur exactly once, found {count}")
        return

    if name == "delegate":
        task = str(args.get("task", "")).strip()
        if not task:
            raise ValueError("task must not be empty")
        return

    if name == "write_plan":
        steps = args.get("steps")
        if not steps or not isinstance(steps, list):
            raise ValueError("steps must be a non-empty list")
        for i, step in enumerate(steps):
            if not isinstance(step, dict):
                raise ValueError(f"step {i} must be a dict")
            if "title" not in step:
                raise ValueError(f"step {i} must have a 'title'")
            if "id" not in step:
                raise ValueError(f"step {i} must have an 'id'")
        return

    if name == "plan_status":
        return  # No args needed

    if name == "load_skill":
        skill_name = str(args.get("name", "")).strip()
        if not skill_name:
            raise ValueError("skill name must not be empty")
        return

    if name == "unload_skill":
        skill_name = str(args.get("name", "")).strip()
        if not skill_name:
            raise ValueError("skill name must not be empty")
        return

    if name == "list_skills":
        return  # No args needed

    if name.startswith("mcp_"):
        return

    if name.startswith("skill_"):
        task = str(args.get("task", "")).strip()
        if not task:
            raise ValueError("task must not be empty")
        return


def tool_list_files(agent, args):
    path = agent.path(args.get("path", "."))
    if not path.is_dir():
        raise ValueError("path is not a directory")
    entries = [
        item for item in sorted(path.iterdir(), key=lambda item: (item.is_file(), item.name.lower()))
        if item.name not in IGNORED_PATH_NAMES
    ]
    lines = []
    for entry in entries[:200]:
        kind = "[D]" if entry.is_dir() else "[F]"
        lines.append(f"{kind} {entry.relative_to(agent.root)}")
    return "\n".join(lines) or "(empty)"


def tool_read_file(agent, args):
    path = agent.path(args["path"])
    if not path.is_file():
        raise ValueError("path is not a file")
    start = int(args.get("start", 1))
    end = int(args.get("end", 200))
    if start < 1 or end < start:
        raise ValueError("invalid line range")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    body = "\n".join(f"{number:>4}: {line}" for number, line in enumerate(lines[start - 1:end], start=start))
    return f"# {path.relative_to(agent.root)}\n{body}"


def tool_search(agent, args):
    pattern = str(args.get("pattern", "")).strip()
    if not pattern:
        raise ValueError("pattern must not be empty")
    path = agent.path(args.get("path", "."))

    if shutil.which("rg"):
        # 优先用 rg，因为搜索会非常频繁，搜索延迟会直接影响 agent 控制循环。
        result = subprocess.run(
            ["rg", "-n", "--smart-case", "--max-count", "200", pattern, str(path)],
            cwd=agent.root,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() or result.stderr.strip() or "(no matches)"

    matches = []
    files = [path] if path.is_file() else [
        item for item in path.rglob("*")
        if item.is_file() and not any(part in IGNORED_PATH_NAMES for part in item.relative_to(agent.root).parts)
    ]
    for file_path in files:
        for number, line in enumerate(file_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if pattern.lower() in line.lower():
                matches.append(f"{file_path.relative_to(agent.root)}:{number}:{line}")
                if len(matches) >= 200:
                    return "\n".join(matches)
    return "\n".join(matches) or "(no matches)"


def tool_run_shell(agent, args):
    command = str(args.get("command", "")).strip()
    if not command:
        raise ValueError("command must not be empty")
    timeout = int(args.get("timeout", 20))
    if timeout < 1 or timeout > 120:
        raise ValueError("timeout must be in [1, 120]")
    result = subprocess.run(
        command,
        cwd=agent.root,
        shell=True,
        capture_output=True,
        text=True,
        timeout=timeout,
        # 这里传入的是过滤后的环境变量，而不是直接继承整个父 shell 环境，
        # 目的是减少敏感信息被意外带进命令执行环境的风险。
        env=agent.shell_env(),
    )
    return textwrap.dedent(
        f"""\
        exit_code: {result.returncode}
        stdout:
        {result.stdout.strip() or "(empty)"}
        stderr:
        {result.stderr.strip() or "(empty)"}
        """
    ).strip()


def tool_write_file(agent, args):
    path = agent.path(args["path"])
    content = str(args["content"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"wrote {path.relative_to(agent.root)} ({len(content)} chars)"


def tool_patch_file(agent, args):
    path = agent.path(args["path"])
    if not path.is_file():
        raise ValueError("path is not a file")
    old_text = str(args.get("old_text", ""))
    if not old_text:
        raise ValueError("old_text must not be empty")
    if "new_text" not in args:
        raise ValueError("missing new_text")
    text = path.read_text(encoding="utf-8")
    count = text.count(old_text)
    if count != 1:
        raise ValueError(f"old_text must occur exactly once, found {count}")
    path.write_text(text.replace(old_text, str(args["new_text"]), 1), encoding="utf-8")
    return f"patched {path.relative_to(agent.root)}"


def tool_delegate(agent, args):
    if agent.depth >= agent.max_depth:
        raise ValueError("delegate depth exceeded")
    task = str(args.get("task", "")).strip()
    if not task:
        raise ValueError("task must not be empty")

    from .runtime import Pico

    child = Pico(
        model_client=agent.model_client,
        workspace=agent.workspace,
        session_store=agent.session_store,
        run_store=agent.run_store,
        approval_policy="never",
        max_steps=int(args.get("max_steps", 3)),
        max_new_tokens=agent.max_new_tokens,
        depth=agent.depth + 1,
        max_depth=agent.max_depth,
        read_only=True,
        secret_env_names=agent.secret_env_names,
        shell_env_allowlist=agent.shell_env_allowlist,
    )
    # 委派的目标是“调查”，不是“放权执行”。
    # 子 agent 以只读方式运行、步数更少，最后只把结论文本返回给父 agent。
    child.session["memory"]["task"] = task
    child.session["memory"]["notes"] = [clip(agent.history_text(), 300)]
    return "delegate_result:\n" + child.ask(task)


def tool_write_plan(agent, args):
    """创建或更新任务计划"""
    steps = args.get("steps", [])
    if not hasattr(agent, "plan_manager") or not agent.plan_manager:
        return "error: plan mode not enabled"

    current = agent.plan_manager._current_plan
    if current:
        replan_req = agent.plan_manager.should_replan()
        if replan_req:
            new_plan = agent.plan_manager.execute_replanning(replan_req, steps)
            return (
                f"Plan updated (v{new_plan.version}, supersedes v{new_plan.supersedes}).\n"
                f"Reason: {new_plan.reason}\n"
                f"Steps: {len(new_plan.steps)}\n"
                f"Retained artifacts: {', '.join(new_plan.retained_artifacts) or 'none'}"
            )
        else:
            new_plan = agent.plan_manager.create_plan(
                steps,
                reason="user_update",
                supersedes=current.version,
            )
            return f"Plan updated (v{new_plan.version}). Steps: {len(new_plan.steps)}"
    else:
        new_plan = agent.plan_manager.create_plan(steps, reason="initial")
        return f"Plan created (v{new_plan.version}). Steps: {len(new_plan.steps)}"


def tool_plan_status(agent, args):
    """获取当前计划状态和指标"""
    if not hasattr(agent, "plan_manager") or not agent.plan_manager:
        return "error: plan mode not enabled"

    pm = agent.plan_manager
    stats = pm.get_stats()
    metrics = pm.metrics.snapshot()

    lines = ["=== Plan Status ==="]
    if not stats.get("plan_active"):
        return "No active plan."

    lines.append(f"Version: {stats['plan_version']}")
    lines.append(f"Progress: {stats['completed_steps']}/{stats['total_steps']} ({stats['progress_pct']}%)")
    lines.append(f"Completed: {stats['completed_steps']}, Failed: {stats['failed_steps']}, Pending: {stats['pending_steps']}")
    lines.append(f"Drift signals: {stats['drift_signals_count']}, Replans: {stats['replanning_count']}")
    lines.append("")
    lines.append("=== Metrics ===")
    lines.append(f"Step success rate: {metrics['step_success_rate']}%")
    lines.append(f"Drift (hard/medium/soft): {metrics['drift_hard_count']}/{metrics['drift_medium_count']}/{metrics['drift_soft_count']}")
    lines.append(f"Replan rate: {metrics['replan_rate']}%")
    lines.append(f"Total execution time: {metrics['total_execution_time_ms']:.0f}ms")
    if metrics.get("step_times"):
        lines.append("Step durations:")
        for sid, dur in metrics["step_times"].items():
            lines.append(f"  {sid}: {dur:.0f}ms")

    return "\n".join(lines)


def tool_load_skill(agent, args):
    skill_name = str(args.get("name", "")).strip()
    if not hasattr(agent, "_skill_registry") or not agent._skill_registry:
        return "error: skill registry not initialized"

    content = agent._skill_registry.get_skill_content(skill_name)
    if content is None:
        available = list(agent._skill_registry.skills.keys())
        return f"error: skill '{skill_name}' not found. Available skills: {', '.join(available) or 'none'}"

    if not hasattr(agent, "_loaded_skills"):
        agent._loaded_skills = {}
    agent._loaded_skills[skill_name] = content
    agent._refresh_prefix()
    return f"Skill '{skill_name}' loaded successfully. Its content is now injected into the prompt."


def tool_unload_skill(agent, args):
    skill_name = str(args.get("name", "")).strip()
    if not hasattr(agent, "_loaded_skills"):
        return "error: no skills loaded"

    if skill_name not in agent._loaded_skills:
        loaded = list(agent._loaded_skills.keys())
        return f"error: skill '{skill_name}' not loaded. Loaded skills: {', '.join(loaded) or 'none'}"

    del agent._loaded_skills[skill_name]
    agent._refresh_prefix()
    return f"Skill '{skill_name}' unloaded successfully."


def tool_list_skills(agent, args):
    if not hasattr(agent, "_skill_registry") or not agent._skill_registry:
        return "error: skill registry not initialized"

    lines = ["=== Available Skills ==="]
    for skill_name, skill_info in agent._skill_registry.skills.items():
        loaded = " [loaded]" if hasattr(agent, "_loaded_skills") and skill_name in agent._loaded_skills else ""
        lines.append(f"- {skill_name}{loaded}: {skill_info['description']}")

    if len(lines) == 1:
        return "No skills available."

    return "\n".join(lines)


_TOOL_RUNNERS = {
    "list_files": tool_list_files,
    "read_file": tool_read_file,
    "search": tool_search,
    "run_shell": tool_run_shell,
    "write_file": tool_write_file,
    "patch_file": tool_patch_file,
    "write_plan": tool_write_plan,
    "plan_status": tool_plan_status,
    "load_skill": tool_load_skill,
    "unload_skill": tool_unload_skill,
    "list_skills": tool_list_skills,
}
