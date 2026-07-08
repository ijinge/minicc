"""MCP 工具适配层。

扫描系统中已注册的 MCP 服务器，将 MCP 工具描述转换为 pico 工具格式，
并提供统一的调用入口。
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any

MCP_BASE_DIR = Path.home() / ".trae-cn" / "mcps"


class MCPToolRegistry:
    def __init__(self):
        self.servers: Dict[str, Dict[str, Any]] = {}
        self.tools: Dict[str, Dict[str, Any]] = {}
        self._scan_servers()

    def _scan_servers(self):
        if not MCP_BASE_DIR.exists():
            return

        for server_dir in MCP_BASE_DIR.iterdir():
            if not server_dir.is_dir():
                continue

            for agent_dir in server_dir.iterdir():
                if not agent_dir.is_dir():
                    continue

                server_name = agent_dir.name
                metadata_path = agent_dir / "SERVER_METADATA.json"
                tools_dir = agent_dir / "tools"

                if not metadata_path.exists():
                    continue

                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    continue

                self.servers[server_name] = {
                    "name": server_name,
                    "metadata": metadata,
                    "tools": [],
                }

                if tools_dir.exists():
                    for tool_file in tools_dir.glob("*.json"):
                        try:
                            tool_desc = json.loads(tool_file.read_text(encoding="utf-8"))
                        except (json.JSONDecodeError, OSError):
                            continue

                        tool_name = tool_desc.get("name")
                        if not tool_name:
                            continue

                        tool_key = f"mcp_{server_name}_{tool_name}"
                        self.tools[tool_key] = {
                            "server_name": server_name,
                            "tool_name": tool_name,
                            "description": tool_desc.get("description", ""),
                            "arguments": tool_desc.get("arguments", {}),
                        }
                        self.servers[server_name]["tools"].append(tool_name)

    def get_tool_specs(self) -> Dict[str, Dict[str, Any]]:
        specs = {}
        for tool_key, tool_info in self.tools.items():
            schema = self._build_schema(tool_info["arguments"])
            specs[tool_key] = {
                "schema": schema,
                "risky": False,
                "description": f"MCP {tool_info['server_name']}.{tool_info['tool_name']}: {tool_info['description']}",
            }
        return specs

    def _build_schema(self, arguments: Dict[str, Any]) -> Dict[str, str]:
        schema = {}
        props = arguments.get("properties", {})
        required = arguments.get("required", [])

        for prop_name, prop_info in props.items():
            prop_type = prop_info.get("type", "str")
            is_required = prop_name in required

            type_map = {
                "string": "str",
                "number": "float",
                "integer": "int",
                "boolean": "bool",
                "array": "list",
                "object": "dict",
            }

            py_type = type_map.get(prop_type, "str")

            if is_required:
                schema[prop_name] = py_type
            else:
                schema[prop_name] = f"{py_type}=''"

        return schema

    def get_tool_info(self, tool_key: str) -> Optional[Dict[str, Any]]:
        return self.tools.get(tool_key)


def create_mcp_tool_runner(agent):
    def run_mcp_tool(args):
        tool_key = args.get("_tool_key")
        if not tool_key:
            return "error: missing _tool_key in MCP tool args"

        registry = getattr(agent, "_mcp_registry", None)
        if not registry:
            return "error: MCP registry not initialized"

        tool_info = registry.get_tool_info(tool_key)
        if not tool_info:
            return f"error: MCP tool '{tool_key}' not found"

        server_name = tool_info["server_name"]
        tool_name = tool_info["tool_name"]

        actual_args = {k: v for k, v in args.items() if k != "_tool_key"}

        try:
            from pico import run_mcp as call_mcp

            result = call_mcp(server_name=server_name, tool_name=tool_name, args=actual_args)
            return str(result)
        except Exception as exc:
            return f"error: MCP tool call failed: {exc}"

    return run_mcp_tool


def build_mcp_tool_registry(agent):
    registry = MCPToolRegistry()
    agent._mcp_registry = registry
    specs = registry.get_tool_specs()

    tools = {}
    runner = create_mcp_tool_runner(agent)

    for tool_key, spec in specs.items():
        tools[tool_key] = {
            **spec,
            "run": lambda args, k=tool_key: runner({**args, "_tool_key": k}),
        }

    return tools


_mcp_registry_instance = None


def get_mcp_registry() -> MCPToolRegistry:
    global _mcp_registry_instance
    if _mcp_registry_instance is None:
        _mcp_registry_instance = MCPToolRegistry()
    return _mcp_registry_instance