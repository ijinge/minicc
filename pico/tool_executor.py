"""
ToolExecutorPool - 并发工具执行器，支持 DAG 依赖分析和拓扑排序

功能：
1. 自动分析工具间依赖关系（通过参数引用 $1, $2 等）
2. DAG 拓扑排序决定执行顺序
3. 无依赖工具并发执行，有依赖工具按序执行
4. 多级并发控制（全局 + 层级）
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class ToolStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class DependencyType(Enum):
    """依赖类型"""
    NONE = "none"           # 无依赖，可并发
    RESULT_REF = "result"   # 依赖其他工具的结果引用（如 $1.output）
    SIDE_EFFECT = "side"    # 隐式依赖（如写文件后需要读取）


@dataclass
class ToolCall:
    """工具调用请求"""
    call_id: str                          # 唯一标识，如 "1", "2"
    tool_name: str                        # 工具名称
    arguments: dict[str, Any]             # 工具参数
    dependencies: list[str] = field(default_factory=list)  # 依赖的 call_id 列表
    dependency_type: DependencyType = DependencyType.NONE


@dataclass
class ToolResult:
    """工具执行结果"""
    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    output: Any = None
    error: str | None = None
    status: ToolStatus = ToolStatus.PENDING
    duration_ms: float = 0.0
    started_at: float | None = None
    completed_at: float | None = None


@dataclass
class ToolMetadata:
    """工具元数据（用于注册）"""
    name: str
    description: str = ""
    parameters: dict = field(default_factory=dict)
    explicit_dependencies: list[str] = field(default_factory=list)  # 显式声明的依赖（工具名列表）
    readonly: bool = False


class ToolExecutorPool:
    """
    并发工具执行器池

    使用方式：
    1. 注册工具：pool.register("read_file", read_file_func)
    2. 执行调用：results = pool.execute([ToolCall(...), ToolCall(...)])
    """

    def __init__(
        self,
        max_workers: int = 8,
        max_concurrent_per_level: int = 4,
        enable_parallel: bool = True,
    ):
        self.max_workers = max_workers
        self.max_concurrent_per_level = max_concurrent_per_level
        self.enable_parallel = enable_parallel

        # 工具注册表
        self._tools: dict[str, Callable] = {}
        self._tool_metadata: dict[str, ToolMetadata] = {}

        # 执行状态
        self._results: dict[str, ToolResult] = {}
        self._execution_graph: dict[str, list[str]] = defaultdict(list)
        self._in_degree: dict[str, int] = defaultdict(int)

    def register(
        self,
        name: str,
        func: Callable,
        metadata: ToolMetadata | None = None,
        readonly: bool = False,
    ) -> None:
        """注册一个工具"""
        self._tools[name] = func
        if metadata:
            self._tool_metadata[name] = metadata
        elif readonly:
            self._tool_metadata[name] = ToolMetadata(name=name, readonly=readonly)

    def register_all(self, tools: dict[str, Callable]) -> None:
        """批量注册工具"""
        for name, func in tools.items():
            self.register(name, func)

    def analyze_dependencies(self, tool_calls: list[ToolCall]) -> list[ToolCall]:
        """
        分析工具调用之间的依赖关系

        依赖推断规则：
        1. 参数中包含 $N.output 引用 → 依赖第 N 个工具的结果
        2. 参数中包含 $N 引用 → 依赖第 N 个工具（隐式）
        3. 显式依赖声明 → 使用 tool_metadata.explicit_dependencies
        4. 写操作工具（patch_file, write_file）→ 依赖读操作（read_file）之后
        """
        # 解析参数中的引用
        ref_pattern = re.compile(r"\$(\d+)(?:\.(\w+))?")  # $1, $1.output, $2.error

        for i, call in enumerate(tool_calls):
            call.dependencies = []
            call.dependency_type = DependencyType.NONE

            # 1. 解析参数引用
            for arg_value in self._flatten_dict(call.arguments).values():
                if not isinstance(arg_value, str):
                    continue
                for match in ref_pattern.finditer(str(arg_value)):
                    ref_idx = int(match.group(1))
                    ref_attr = match.group(2)  # 如 "output", "error"

                    if 0 < ref_idx <= len(tool_calls):
                        ref_call_id = tool_calls[ref_idx - 1].call_id
                        if ref_call_id != call.call_id and ref_call_id not in call.dependencies:
                            call.dependencies.append(ref_call_id)
                            if ref_attr == "output":
                                call.dependency_type = DependencyType.RESULT_REF

            # 2. 显式依赖声明
            if call.tool_name in self._tool_metadata:
                meta = self._tool_metadata[call.tool_name]
                for dep_tool in meta.explicit_dependencies:
                    for j, other in enumerate(tool_calls):
                        if other.tool_name == dep_tool and other.call_id != call.call_id:
                            if other.call_id not in call.dependencies:
                                call.dependencies.append(other.call_id)

            # 3. 隐式依赖规则（写操作后不能并发读同一文件）
            write_tools = {"patch_file", "write_file", "create_file", "delete_file", "run_shell"}
            read_tools = {"read_file", "list_files", "search", "grep"}

            if call.tool_name in write_tools:
                for j, other in enumerate(tool_calls):
                    if j < i and other.tool_name in read_tools | write_tools:
                        # 检查是否操作同一文件
                        if self._same_resource(call, other):
                            if other.call_id not in call.dependencies:
                                call.dependencies.append(other.call_id)
                                call.dependency_type = DependencyType.SIDE_EFFECT

        return tool_calls

    def _flatten_dict(self, d: dict, parent_key: str = "", sep: str = ".") -> dict:
        """扁平化字典，用于递归查找"""
        items: list[tuple[str, Any]] = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

    def _same_resource(self, call1: ToolCall, call2: ToolCall) -> bool:
        """检查两个工具调用是否操作同一资源"""
        # 基于 path 参数判断
        path1 = call1.arguments.get("path", "")
        path2 = call2.arguments.get("path", "")
        if path1 and path2:
            return self._normalize_path(path1) == self._normalize_path(path2)
        return False

    def _normalize_path(self, path: str) -> str:
        """标准化路径"""
        return path.strip().replace("\\", "/").rstrip("/")

    def topological_sort(self, tool_calls: list[ToolCall]) -> list[list[ToolCall]]:
        """
        使用 Kahn 算法进行拓扑排序，返回分层的执行计划

        返回：
            list[list[ToolCall]] - 每一层是可以并发执行的工具列表
        """
        # 构建依赖图
        self._execution_graph.clear()
        self._in_degree.clear()

        call_map = {call.call_id: call for call in tool_calls}

        for call in tool_calls:
            self._execution_graph[call.call_id] = list(call.dependencies)
            self._in_degree[call.call_id] = len(call.dependencies)

        # Kahn 算法
        levels: list[list[ToolCall]] = []
        remaining = set(call_map.keys())

        while remaining:
            # 找出所有入度为 0 的节点（无依赖）
            ready = {
                cid for cid in remaining
                if self._in_degree[cid] == 0
            }

            if not ready:
                # 环形依赖，回退到串行执行
                remaining_sorted = sorted(remaining, key=lambda x: int(x))
                levels.append([call_map[cid] for cid in remaining_sorted])
                break

            # 这一层的节点可以并发执行
            levels.append([call_map[cid] for cid in sorted(ready, key=lambda x: int(x))])

            # 移除这些节点，更新依赖它们的节点的入度
            for cid in ready:
                remaining.remove(cid)
                for other_cid in self._execution_graph:
                    if cid in self._execution_graph[other_cid]:
                        self._in_degree[other_cid] -= 1

        return levels

    def execute(self, tool_calls: list[ToolCall]) -> list[ToolResult]:
        """
        执行工具调用列表

        策略：
        1. 分析依赖关系
        2. 拓扑排序得到分层执行计划
        3. 每层内并发执行（如果启用）
        """
        if not tool_calls:
            return []

        # 初始化结果
        self._results.clear()
        for call in tool_calls:
            self._results[call.call_id] = ToolResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                arguments=call.arguments,
                status=ToolStatus.PENDING,
            )

        # 分析依赖
        tool_calls = self.analyze_dependencies(tool_calls)

        # 拓扑排序
        levels = self.topological_sort(tool_calls)

        if not self.enable_parallel:
            # 串行执行
            levels = [sum(levels, [])]

        # 执行每一层
        for level in levels:
            self._execute_level(level)

        # 按原始顺序返回结果
        return [self._results[call.call_id] for call in tool_calls]

    def _execute_level(self, level: list[ToolCall]) -> None:
        """执行一层的工具（可并发）"""
        if len(level) == 1:
            # 单个工具，直接执行
            self._execute_single(level[0])
        else:
            # 多个工具，尝试并发
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(len(level), self.max_concurrent_per_level)
            ) as executor:
                futures = {
                    executor.submit(self._execute_single, call): call
                    for call in level
                }

                # 等待所有完成
                for future in concurrent.futures.as_completed(futures):
                    pass  # 结果已通过 _execute_single 写入 self._results

    def _execute_single(self, call: ToolCall) -> ToolResult:
        """执行单个工具"""
        result = self._results[call.call_id]

        # 检查依赖是否都已完成
        for dep_id in call.dependencies:
            dep_result = self._results.get(dep_id)
            if dep_result and dep_result.status != ToolStatus.COMPLETED:
                if dep_result.status == ToolStatus.FAILED:
                    result.status = ToolStatus.SKIPPED
                    result.error = f"Dependency {dep_id} failed: {dep_result.error}"
                return result

        # 解析参数中的引用
        resolved_args = self._resolve_arguments(call.arguments, call.dependencies)

        # 执行
        result.status = ToolStatus.RUNNING
        result.started_at = time.perf_counter()

        try:
            func = self._tools.get(call.tool_name)
            if not func:
                raise ValueError(f"Tool '{call.tool_name}' not registered")

            result.output = func(**resolved_args)
            result.status = ToolStatus.COMPLETED

        except Exception as e:
            result.status = ToolStatus.FAILED
            result.error = f"{type(e).__name__}: {str(e)}"

        result.completed_at = time.perf_counter()
        result.duration_ms = (result.completed_at - result.started_at) * 1000

        return result

    def _resolve_arguments(self, args: dict, dependencies: list[str]) -> dict:
        """
        解析参数中的引用，将 $1.output 替换为实际值
        """
        import copy

        resolved = copy.deepcopy(args)

        # 获取依赖结果
        dep_results = {dep_id: self._results.get(dep_id) for dep_id in dependencies}

        def resolve_value(value: Any) -> Any:
            if not isinstance(value, str):
                return value

            # 匹配 $N 或 $N.attr
            pattern = r"\$(\d+)(?:\.(\w+))?"
            matches = list(re.finditer(pattern, value))

            if not matches:
                return value

            # 如果整个值就是一个引用，直接返回引用的值
            if len(matches) == 1 and matches[0].group(0) == value:
                m = matches[0]
                dep_idx = int(m.group(1)) - 1  # 转换为 0-based

                if 0 <= dep_idx < len(dependencies):
                    dep_id = dependencies[dep_idx]
                    dep_result = dep_results.get(dep_id)
                    if dep_result and dep_result.output is not None:
                        attr = m.group(2)
                        if attr:
                            # 获取属性的值
                            obj = dep_result.output
                            for a in attr.split("."):
                                if isinstance(obj, dict):
                                    obj = obj.get(a)
                                elif hasattr(obj, a):
                                    obj = getattr(obj, a)
                                else:
                                    return value
                            return obj
                        return dep_result.output
            else:
                # 部分引用，替换后返回
                result = value
                for m in reversed(matches):
                    dep_idx = int(m.group(1)) - 1
                    attr = m.group(2)
                    replacement = f"${m.group(1)}"  # 默认保留原样

                    if 0 <= dep_idx < len(dependencies):
                        dep_result = dep_results.get(dependencies[dep_idx])
                        if dep_result:
                            if attr:
                                obj = dep_result.output
                                for a in attr.split("."):
                                    if isinstance(obj, dict):
                                        obj = obj.get(a)
                                    elif hasattr(obj, a):
                                        obj = getattr(obj, a)
                                    else:
                                        break
                                replacement = str(obj) if obj is not None else ""
                            else:
                                replacement = str(dep_result.output or "")

                    result = result[:m.start()] + replacement + result[m.end():]

                return result

            return value

        # 递归解析所有参数
        def resolve_recursive(obj: Any) -> Any:
            if isinstance(obj, dict):
                return {k: resolve_recursive(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [resolve_recursive(item) for item in obj]
            else:
                return resolve_value(obj)

        return resolve_recursive(resolved)

    def get_execution_stats(self) -> dict[str, Any]:
        """获取执行统计信息"""
        total = len(self._results)
        completed = sum(1 for r in self._results.values() if r.status == ToolStatus.COMPLETED)
        failed = sum(1 for r in self._results.values() if r.status == ToolStatus.FAILED)
        skipped = sum(1 for r in self._results.values() if r.status == ToolStatus.SKIPPED)

        durations = [r.duration_ms for r in self._results.values() if r.duration_ms > 0]
        total_time = sum(durations)

        return {
            "total": total,
            "completed": completed,
            "failed": failed,
            "skipped": skipped,
            "total_duration_ms": total_time,
            "avg_duration_ms": total_time / len(durations) if durations else 0,
            "max_duration_ms": max(durations) if durations else 0,
        }


class AsyncToolExecutorPool(ToolExecutorPool):
    """
    异步版本的工具执行器池
    """

    def __init__(self, max_concurrent: int = 8, **kwargs):
        super().__init__(max_workers=max_concurrent, **kwargs)
        self._semaphore: asyncio.Semaphore | None = None

    async def execute_async(self, tool_calls: list[ToolCall]) -> list[ToolResult]:
        """异步执行工具调用"""
        if not tool_calls:
            return []

        # 初始化结果
        self._results.clear()
        for call in tool_calls:
            self._results[call.call_id] = ToolResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                arguments=call.arguments,
                status=ToolStatus.PENDING,
            )

        # 分析依赖
        tool_calls = self.analyze_dependencies(tool_calls)

        # 拓扑排序
        levels = self.topological_sort(tool_calls)

        if not self.enable_parallel:
            levels = [sum(levels, [])]

        # 信号量控制并发
        self._semaphore = asyncio.Semaphore(self.max_concurrent_per_level)

        # 执行每一层
        for level in levels:
            if len(level) == 1:
                await self._execute_single_async(level[0])
            else:
                await asyncio.gather(*[self._execute_single_async(call) for call in level])

        return [self._results[call.call_id] for call in tool_calls]

    async def _execute_single_async(self, call: ToolCall) -> ToolResult:
        """异步执行单个工具"""
        async with self._semaphore:  # type: ignore
            result = self._results[call.call_id]

            # 检查依赖
            for dep_id in call.dependencies:
                dep_result = self._results.get(dep_id)
                if dep_result and dep_result.status != ToolStatus.COMPLETED:
                    if dep_result.status == ToolStatus.FAILED:
                        result.status = ToolStatus.SKIPPED
                        result.error = f"Dependency {dep_id} failed"
                    return result

            resolved_args = self._resolve_arguments(call.arguments, call.dependencies)

            result.status = ToolStatus.RUNNING
            result.started_at = time.perf_counter()

            try:
                func = self._tools.get(call.tool_name)
                if not func:
                    raise ValueError(f"Tool '{call.tool_name}' not registered")

                # 检查是否为异步函数
                if asyncio.iscoroutinefunction(func):
                    result.output = await func(**resolved_args)
                else:
                    # 在线程池中运行同步函数
                    loop = asyncio.get_event_loop()
                    result.output = await loop.run_in_executor(
                        None, lambda: func(**resolved_args)
                    )

                result.status = ToolStatus.COMPLETED

            except Exception as e:
                result.status = ToolStatus.FAILED
                result.error = f"{type(e).__name__}: {str(e)}"

            result.completed_at = time.perf_counter()
            result.duration_ms = (result.completed_at - result.started_at) * 1000

            return result


# ============ 使用示例 ============

if __name__ == "__main__":
    # 示例：模拟工具执行

    def mock_read_file(path: str, **kwargs) -> dict:
        """模拟读取文件"""
        print(f"[READ] {path}")
        time.sleep(0.5)
        return {"content": f"Content of {path}", "lines": 100}

    def mock_search(pattern: str, path: str = ".", **kwargs) -> dict:
        """模拟搜索"""
        print(f"[SEARCH] pattern={pattern}, path={path}")
        time.sleep(0.3)
        return {"matches": [f"file{i}.py" for i in range(3)]}

    def mock_patch_file(path: str, old_text: str, new_text: str, **kwargs) -> dict:
        """模拟修改文件"""
        print(f"[PATCH] {path}: {old_text} -> {new_text}")
        time.sleep(0.4)
        return {"success": True, "diff": f"@@ -1 +1 @@\n-{old_text}\n+{new_text}"}

    # 创建执行器
    pool = ToolExecutorPool(max_workers=4, enable_parallel=True)

    # 注册工具
    pool.register("read_file", mock_read_file)
    pool.register("search", mock_search)
    pool.register("patch_file", mock_patch_file)

    # 构造工具调用
    tool_calls = [
        ToolCall(call_id="1", tool_name="search", arguments={"pattern": "class.*Model", "path": "."}),
        ToolCall(call_id="2", tool_name="read_file", arguments={"path": "$1.matches[0]"}),  # 依赖 search 结果
        ToolCall(call_id="3", tool_name="read_file", arguments={"path": "$1.matches[1]"}),  # 依赖 search 结果，可并发
        ToolCall(call_id="4", tool_name="patch_file", arguments={"path": "$2.content", "old_text": "foo", "new_text": "bar"}),  # 依赖 read_file
    ]

    # 执行
    print("=" * 50)
    print("执行计划（自动分析依赖）:")
    print("=" * 50)

    # 先分析依赖
    pool.analyze_dependencies(tool_calls)
    levels = pool.topological_sort(tool_calls)

    for i, level in enumerate(levels):
        parallel = "并行" if len(level) > 1 else "串行"
        print(f"\n层级 {i + 1} ({parallel}):")
        for call in level:
            deps = f" [依赖: {', '.join(call.dependencies)}]" if call.dependencies else ""
            print(f"  - {call.call_id}. {call.tool_name}{deps}")

    print("\n" + "=" * 50)
    print("执行结果:")
    print("=" * 50)

    results = pool.execute(tool_calls)

    for r in results:
        status_icon = "✓" if r.status == ToolStatus.COMPLETED else "✗" if r.status == ToolStatus.FAILED else "○"
        print(f"\n{status_icon} [{r.call_id}] {r.tool_name}")
        print(f"   状态: {r.status.value}")
        print(f"   耗时: {r.duration_ms:.2f}ms")
        if r.output:
            print(f"   输出: {str(r.output)[:100]}...")
        if r.error:
            print(f"   错误: {r.error}")

    print("\n" + "=" * 50)
    print("统计信息:")
    print("=" * 50)
    stats = pool.get_execution_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")
