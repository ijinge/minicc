"""Skill 工具适配层。

扫描系统中已注册的 Skill，将 Skill 转换为 pico 工具格式，
并提供统一的调用入口。
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Any

SKILL_BASE_DIR = Path(".trae") / "skills"


class SkillRegistry:
    def __init__(self, workspace_root: Optional[Path] = None):
        self.skills: Dict[str, Dict[str, Any]] = {}
        self.workspace_root = workspace_root or Path(".")
        self._scan_skills()

    def _scan_skills(self):
        skills_dir = self.workspace_root / SKILL_BASE_DIR
        if not skills_dir.exists():
            skills_dir = Path.home() / ".trae-cn" / "skills"
            if not skills_dir.exists():
                return

        for skill_dir in skills_dir.iterdir():
            if not skill_dir.is_dir():
                continue

            skill_name = skill_dir.name
            skill_file = skill_dir / "SKILL.md"

            if not skill_file.exists():
                continue

            try:
                content = skill_file.read_text(encoding="utf-8")
            except OSError:
                continue

            metadata = self._parse_skill_metadata(content)
            self.skills[skill_name] = {
                "name": skill_name,
                "description": metadata.get("description", ""),
                "metadata": metadata,
                "content": content,
                "path": str(skill_file),
            }

    def _parse_skill_metadata(self, content: str) -> Dict[str, Any]:
        metadata = {}
        in_frontmatter = False
        frontmatter_lines = []

        for line in content.splitlines():
            if line.startswith("---"):
                if in_frontmatter:
                    break
                in_frontmatter = True
                continue
            if in_frontmatter:
                if ":" in line:
                    key, value = line.split(":", 1)
                    metadata[key.strip()] = value.strip().strip('"').strip("'")
                continue

        return metadata

    def get_tool_specs(self) -> Dict[str, Dict[str, Any]]:
        specs = {}
        for skill_name, skill_info in self.skills.items():
            tool_key = f"skill_{skill_name}"
            specs[tool_key] = {
                "schema": {"task": "str"},
                "risky": False,
                "description": f"Skill '{skill_name}': {skill_info['description']}",
            }
        return specs

    def get_skill_info(self, skill_name: str) -> Optional[Dict[str, Any]]:
        return self.skills.get(skill_name)

    def get_skill_content(self, skill_name: str) -> Optional[str]:
        skill_info = self.get_skill_info(skill_name)
        if skill_info and "content" in skill_info:
            content = skill_info["content"]
            return self._strip_frontmatter(content)
        return None

    def get_skill_full_text(self, skill_name: str) -> Optional[str]:
        skill_info = self.get_skill_info(skill_name)
        if skill_info and "content" in skill_info:
            return skill_info["content"]
        return None

    def _strip_frontmatter(self, content: str) -> str:
        lines = content.splitlines()
        if len(lines) >= 2 and lines[0].startswith("---"):
            end_idx = -1
            for i in range(1, len(lines)):
                if lines[i].startswith("---"):
                    end_idx = i
                    break
            if end_idx >= 0:
                return "\n".join(lines[end_idx + 1:]).strip()
        return content.strip()


def create_skill_tool_runner(agent):
    def run_skill_tool(args):
        skill_name = args.get("_skill_name")
        if not skill_name:
            return "error: missing _skill_name in Skill tool args"

        task = args.get("task", "")
        tool_key = f"skill_{skill_name}"

        try:
            skill_module = __import__(
                f".trae.skills.{skill_name}",
                fromlist=[""],
                level=0,
            )

            if hasattr(skill_module, "run"):
                result = skill_module.run(task=task, agent=agent)
                return str(result)
            else:
                return f"error: Skill '{skill_name}' does not have a 'run' function"

        except ImportError:
            try:
                from pico import Skill as invoke_skill

                result = invoke_skill(name=skill_name)
                return f"Skill '{skill_name}' invoked: {result}"
            except Exception as exc:
                return f"error: Skill invocation failed: {exc}"
        except Exception as exc:
            return f"error: Skill execution failed: {exc}"

    return run_skill_tool


def build_skill_tool_registry(agent):
    registry = SkillRegistry(workspace_root=agent.root)
    agent._skill_registry = registry
    specs = registry.get_tool_specs()

    tools = {}
    runner = create_skill_tool_runner(agent)

    for tool_key, spec in specs.items():
        skill_name = tool_key.replace("skill_", "")
        tools[tool_key] = {
            **spec,
            "run": lambda args, s=skill_name: runner({**args, "_skill_name": s}),
        }

    return tools


_skill_registry_instance = None


def get_skill_registry(workspace_root: Optional[Path] = None) -> SkillRegistry:
    global _skill_registry_instance
    if _skill_registry_instance is None:
        _skill_registry_instance = SkillRegistry(workspace_root=workspace_root)
    return _skill_registry_instance