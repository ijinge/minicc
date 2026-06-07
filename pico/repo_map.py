"""RepoMap: 基于代码引用图的工作区摘要生成器。

设计参考 Aider 的 RepoMap：
- 基于 tree-sitter 解析文件 AST（fallback 到文本分析）
- 构建文件间引用有向图并使用 PageRank 计算文件重要性
- 多级缓存（内存 + 磁盘）和增量更新机制
- 为 Code Agent 提供高价值的工作区摘要上下文
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple

from . import ast_parser

# 支持的代码文件扩展名
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".java", ".kt", ".scala",
    ".go", ".rs", ".cpp", ".c", ".h", ".hpp", ".cc",
    ".rb", ".php", ".swift", ".m", ".mm",
}

# 忽略的路径
IGNORED_PATHS = {
    ".git", ".pico", "__pycache__", ".pytest_cache",
    ".ruff_cache", ".venv", "venv", "node_modules",
    ".idea", ".vscode", "dist", "build", "target",
    ".egg-info", ".tox", ".mypy_cache",
}

# 从代码中提取引用的正则模式（tree-sitter 不可用时 fallback）
IMPORT_PATTERNS = {
    ".py": [
        r"^\s*import\s+([\w.]+)",
        r"^\s*from\s+([\w.]+)\s+import",
    ],
    ".js": [
        r"^\s*import\s+.*?\s+from\s+['\"]([^'\"]+)['\"]",
        r"^\s*const\s+.*?\s*=\s*require\(['\"]([^'\"]+)['\"]\)",
        r"^\s*import\s+['\"]([^'\"]+)['\"]",
    ],
    ".ts": [
        r"^\s*import\s+.*?\s+from\s+['\"]([^'\"]+)['\"]",
        r"^\s*import\s+['\"]([^'\"]+)['\"]",
    ],
    ".jsx": [
        r"^\s*import\s+.*?\s+from\s+['\"]([^'\"]+)['\"]",
        r"^\s*const\s+.*?\s*=\s*require\(['\"]([^'\"]+)['\"]\)",
    ],
    ".tsx": [
        r"^\s*import\s+.*?\s+from\s+['\"]([^'\"]+)['\"]",
    ],
    ".go": [
        r'^\s*import\s+["`]([^"`]+)["`]',
    ],
    ".java": [
        r"^\s*import\s+([\w.]+);",
    ],
    ".kt": [
        r"^\s*import\s+([\w.]+)",
    ],
    ".rs": [
        r"^\s*use\s+([\w:]+)",
        r"^\s*extern\s+crate\s+(\w+)",
    ],
    ".rb": [
        r"^\s*require\s+['\"]([^'\"]+)['\"]",
        r"^\s*require_relative\s+['\"]([^'\"]+)['\"]",
    ],
}

# 从代码中提取定义的正则模式（tree-sitter 不可用时 fallback）
DEFINITION_PATTERNS = {
    ".py": [
        r"^\s*(?:async\s+)?def\s+(\w+)",
        r"^\s*class\s+(\w+)",
    ],
    ".js": [
        r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)",
        r"^\s*(?:export\s+)?class\s+(\w+)",
        r"^\s*const\s+(\w+)\s*=",
        r"^\s*(\w+)\.prototype\.",
    ],
    ".ts": [
        r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)",
        r"^\s*(?:export\s+)?class\s+(\w+)",
        r"^\s*(?:export\s+)?interface\s+(\w+)",
        r"^\s*(?:export\s+)?type\s+(\w+)",
        r"^\s*(?:export\s+)?const\s+(\w+)\s*=",
    ],
    ".java": [
        r"^\s*(?:public\s+|private\s+|protected\s+)?(?:static\s+)?(?:final\s+)?(?:class|interface|enum)\s+(\w+)",
        r"^\s*(?:public\s+|private\s+|protected\s+)?(?:static\s+)?(?:final\s+)?[\w<>\[\]]+\s+(\w+)\s*\(",
    ],
    ".go": [
        r"^\s*func\s+(?:\([^)]+\)\s+)?(\w+)",
        r"^\s*type\s+(\w+)\s+(?:struct|interface)",
    ],
    ".rs": [
        r"^\s*(?:pub\s+)?fn\s+(\w+)",
        r"^\s*(?:pub\s+)?struct\s+(\w+)",
        r"^\s*(?:pub\s+)?trait\s+(\w+)",
        r"^\s*(?:pub\s+)?enum\s+(\w+)",
    ],
}


@dataclass
class FileNode:
    """代码文件节点。"""
    path: str  # 相对路径
    abs_path: str
    mtime: float
    size: int
    imports: List[str] = field(default_factory=list)
    definitions: List[str] = field(default_factory=list)
    references: List[str] = field(default_factory=list)  # 被哪些文件引用


@dataclass
class RepoMapState:
    """RepoMap 的完整状态，可序列化到磁盘。"""
    version: str = "2.0"
    workspace_root: str = ""
    file_nodes: Dict[str, dict] = field(default_factory=dict)
    graph_edges: List[Tuple[str, str]] = field(default_factory=list)
    pagerank_scores: Dict[str, float] = field(default_factory=dict)
    file_fingerprints: Dict[str, str] = field(default_factory=dict)
    built_at: float = field(default_factory=time.time)

    def to_dict(self):
        return {
            "version": self.version,
            "workspace_root": self.workspace_root,
            "file_nodes": self.file_nodes,
            "graph_edges": self.graph_edges,
            "pagerank_scores": self.pagerank_scores,
            "file_fingerprints": self.file_fingerprints,
            "built_at": self.built_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RepoMapState":
        return cls(
            version=data.get("version", "2.0"),
            workspace_root=data.get("workspace_root", ""),
            file_nodes=data.get("file_nodes", {}),
            graph_edges=[tuple(e) for e in data.get("graph_edges", [])],
            pagerank_scores=data.get("pagerank_scores", {}),
            file_fingerprints=data.get("file_fingerprints", {}),
            built_at=data.get("built_at", 0),
        )


class RepoMap:
    """仓库代码地图：分析代码结构，生成高价值工作区摘要。

    核心流程：
    1. 扫描工作区中的代码文件
    2. 使用 tree-sitter AST 提取每个文件的 import/definition/call
    3. 构建文件间引用有向图
    4. 使用 PageRank 计算文件重要性
    5. 生成按重要性排序的摘要文本

    缓存策略：
    - L1: 内存缓存（RepoMap 实例内）
    - L2: 磁盘缓存（.pico/repo_map_cache.json）
    - 增量更新：只重新分析修改过的文件
    """

    CACHE_VERSION = "2.0"
    PAGERANK_DAMPING = 0.85
    PAGERANK_ITERATIONS = 20
    PAGERANK_CONVERGENCE = 1e-6

    def __init__(self, workspace_root: str | Path, max_summary_files: int = 30):
        self.workspace_root = Path(workspace_root).resolve()
        self.max_summary_files = max_summary_files
        self._cache_path = self.workspace_root / ".pico" / "repo_map_cache.json"
        self._state: RepoMapState | None = None
        self._file_nodes: Dict[str, FileNode] = {}
        self._use_ast = ast_parser.is_available()

    def _file_fingerprint(self, path: Path) -> str:
        """计算文件指纹，用于增量更新判断。"""
        stat = path.stat()
        content = path.read_bytes()
        return hashlib.sha256(f"{stat.st_mtime}:{stat.st_size}:{content}".encode()).hexdigest()

    def _is_code_file(self, path: Path) -> bool:
        """判断是否为支持的代码文件。"""
        if path.suffix.lower() not in CODE_EXTENSIONS:
            return False
        for part in path.parts:
            if part in IGNORED_PATHS:
                return False
        return True

    def _collect_code_files(self) -> List[Path]:
        """收集工作区中所有代码文件。"""
        files = []
        for root, dirs, filenames in os.walk(self.workspace_root):
            dirs[:] = [d for d in dirs if d not in IGNORED_PATHS]
            for filename in filenames:
                path = Path(root) / filename
                if self._is_code_file(path):
                    files.append(path)
        return files

    def _extract_imports_fallback(self, content: str, ext: str) -> List[str]:
        """正则 fallback：从代码内容中提取 import 引用。"""
        patterns = IMPORT_PATTERNS.get(ext, [])
        imports = set()
        for pattern in patterns:
            for match in re.finditer(pattern, content, re.MULTILINE):
                imp = match.group(1).strip()
                if imp:
                    imports.add(imp)
        return sorted(imports)

    def _extract_definitions_fallback(self, content: str, ext: str) -> List[str]:
        """正则 fallback：从代码内容中提取 top-level 定义。"""
        patterns = DEFINITION_PATTERNS.get(ext, [])
        defs = set()
        for pattern in patterns:
            for match in re.finditer(pattern, content, re.MULTILINE):
                d = match.group(1).strip()
                if d:
                    defs.add(d)
        return sorted(defs)

    def _extract_with_ast(self, path: Path) -> Tuple[List[str], List[str]]:
        """使用 tree-sitter AST 提取 import 和 definition。

        Returns:
            (imports, definitions)
        """
        summary = ast_parser.parse_file(path)
        if summary is None:
            return [], []

        imports = []
        for sym in summary.imports:
            if sym.source:
                imports.append(sym.source)
            else:
                imports.append(sym.name)

        definitions = [sym.name for sym in summary.definitions]
        return imports, definitions

    def _extract_file_info(self, path: Path) -> Tuple[List[str], List[str]]:
        """提取文件信息，优先使用 AST，fallback 到正则。"""
        ext = path.suffix.lower()

        if self._use_ast and ext in ast_parser.supported_extensions():
            imports, definitions = self._extract_with_ast(path)
            if imports or definitions:
                return imports, definitions

        # Fallback 到正则
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
            imports = self._extract_imports_fallback(content, ext)
            definitions = self._extract_definitions_fallback(content, ext)
            return imports, definitions
        except Exception:
            return [], []

    def _resolve_import_to_file(self, imp: str, source_file: Path, all_files: Dict[str, Path]) -> str | None:
        """将 import 路径解析为工作区内的文件路径。"""
        # 相对路径导入
        if imp.startswith("./") or imp.startswith("../"):
            resolved = (source_file.parent / imp).resolve()
            for ext in CODE_EXTENSIONS:
                if resolved.suffix == ext:
                    candidate = resolved
                else:
                    candidate = resolved.with_suffix(ext)
                rel = str(candidate.relative_to(self.workspace_root)).replace("\\", "/")
                if rel in all_files:
                    return rel
            for ext in CODE_EXTENSIONS:
                candidate = resolved / f"index{ext}"
                rel = str(candidate.relative_to(self.workspace_root)).replace("\\", "/")
                if rel in all_files:
                    return rel
            return None

        # Python 风格
        if source_file.suffix == ".py":
            parts = imp.split(".")
            for i in range(len(parts), 0, -1):
                candidate_path = "/".join(parts[:i])
                for ext in (".py", ".pyi"):
                    rel = candidate_path + ext
                    if rel in all_files:
                        return rel
                rel = candidate_path + "/__init__.py"
                if rel in all_files:
                    return rel
            return None

        # Java 风格
        if source_file.suffix in (".java", ".kt"):
            parts = imp.split(".")
            candidate_path = "/".join(parts) + source_file.suffix
            if candidate_path in all_files:
                return candidate_path
            return None

        # Go 风格
        if source_file.suffix == ".go":
            parts = imp.split("/")
            pkg_name = parts[-1] if parts else imp
            for rel, path in all_files.items():
                if path.suffix == ".go" and path.parent.name == pkg_name:
                    return rel
            return None

        # 简单名称匹配 fallback
        imp_name = imp.split("/")[-1].split(".")[0]
        for rel, path in all_files.items():
            if path.stem == imp_name:
                return rel
        return None

    def _build_file_nodes(self, files: List[Path]) -> Dict[str, FileNode]:
        """为每个代码文件构建节点信息。"""
        all_files = {str(f.relative_to(self.workspace_root)).replace("\\", "/"): f for f in files}
        nodes = {}

        for rel_path, path in all_files.items():
            try:
                imports, definitions = self._extract_file_info(path)
                node = FileNode(
                    path=rel_path,
                    abs_path=str(path),
                    mtime=path.stat().st_mtime,
                    size=path.stat().st_size,
                    imports=imports,
                    definitions=definitions,
                )
                nodes[rel_path] = node
            except Exception:
                continue

        # 第二遍：解析引用关系
        for rel_path, node in nodes.items():
            source_file = all_files[rel_path]
            for imp in node.imports:
                target = self._resolve_import_to_file(imp, source_file, all_files)
                if target and target in nodes:
                    node.references.append(target)

        return nodes

    def _build_graph(self, nodes: Dict[str, FileNode]) -> Dict[str, List[str]]:
        """构建文件引用有向图：source -> [targets]。"""
        graph = {rel: [] for rel in nodes}
        for rel_path, node in nodes.items():
            for ref in node.references:
                if ref in graph:
                    graph[rel_path].append(ref)
        return graph

    def _pagerank(self, graph: Dict[str, List[str]]) -> Dict[str, float]:
        """计算 PageRank 分数。

        将文件引用图视为有向图：
        - 如果文件 A import/引用了文件 B，则存在边 A -> B
        - 被越多重要文件引用的文件，排名越高
        """
        nodes = list(graph.keys())
        if not nodes:
            return {}

        n = len(nodes)
        scores = {node: 1.0 / n for node in nodes}
        damping = self.PAGERANK_DAMPING

        in_edges = {node: [] for node in nodes}
        out_degree = {node: 0 for node in nodes}
        for src, targets in graph.items():
            out_degree[src] = len(targets)
            for tgt in targets:
                if tgt in in_edges:
                    in_edges[tgt].append(src)

        for _ in range(self.PAGERANK_ITERATIONS):
            new_scores = {}
            for node in nodes:
                rank = (1 - damping) / n
                for src in in_edges[node]:
                    if out_degree[src] > 0:
                        rank += damping * scores[src] / out_degree[src]
                new_scores[node] = rank

            diff = sum(abs(new_scores[node] - scores[node]) for node in nodes)
            scores = new_scores
            if diff < self.PAGERANK_CONVERGENCE:
                break

        max_score = max(scores.values()) if scores else 1.0
        if max_score > 0:
            scores = {k: v / max_score for k, v in scores.items()}

        return scores

    def _load_cache(self) -> RepoMapState | None:
        """从磁盘加载缓存。"""
        if not self._cache_path.exists():
            return None
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            state = RepoMapState.from_dict(data)
            if state.version != self.CACHE_VERSION:
                return None
            if state.workspace_root != str(self.workspace_root):
                return None
            return state
        except Exception:
            return None

    def _save_cache(self, state: RepoMapState):
        """保存缓存到磁盘。"""
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")

    def build(self, force_full: bool = False) -> RepoMapState:
        """构建或增量更新 RepoMap。

        Args:
            force_full: 是否强制全量重建

        Returns:
            最新的 RepoMapState
        """
        cached_state = None if force_full else self._load_cache()
        files = self._collect_code_files()
        current_files = {str(f.relative_to(self.workspace_root)).replace("\\", "/"): f for f in files}

        if cached_state is None:
            nodes = self._build_file_nodes(files)
            graph = self._build_graph(nodes)
            scores = self._pagerank(graph)

            state = RepoMapState(
                workspace_root=str(self.workspace_root),
                file_nodes={rel: {
                    "path": n.path,
                    "mtime": n.mtime,
                    "size": n.size,
                    "imports": n.imports,
                    "definitions": n.definitions,
                    "references": n.references,
                } for rel, n in nodes.items()},
                graph_edges=[(src, tgt) for src, tgts in graph.items() for tgt in tgts],
                pagerank_scores=scores,
                file_fingerprints={rel: self._file_fingerprint(path) for rel, path in current_files.items()},
                built_at=time.time(),
            )
            self._state = state
            self._save_cache(state)
            return state

        cached_nodes = cached_state.file_nodes
        cached_fingerprints = cached_state.file_fingerprints

        new_nodes = dict(cached_nodes)
        new_fingerprints = dict(cached_fingerprints)
        changed = False

        for rel_path, path in current_files.items():
            fp = self._file_fingerprint(path)
            if cached_fingerprints.get(rel_path) != fp:
                imports, definitions = self._extract_file_info(path)
                new_nodes[rel_path] = {
                    "path": rel_path,
                    "mtime": path.stat().st_mtime,
                    "size": path.stat().st_size,
                    "imports": imports,
                    "definitions": definitions,
                    "references": [],
                }
                new_fingerprints[rel_path] = fp
                changed = True

        for rel_path in list(new_nodes.keys()):
            if rel_path not in current_files:
                del new_nodes[rel_path]
                del new_fingerprints[rel_path]
                changed = True

        all_files = current_files
        for rel_path, node_data in new_nodes.items():
            source_file = all_files.get(rel_path)
            if source_file is None:
                continue
            refs = []
            for imp in node_data.get("imports", []):
                target = self._resolve_import_to_file(imp, source_file, all_files)
                if target and target in new_nodes:
                    refs.append(target)
            node_data["references"] = refs

        graph = {rel: node.get("references", []) for rel, node in new_nodes.items()}
        scores = self._pagerank(graph)

        state = RepoMapState(
            workspace_root=str(self.workspace_root),
            file_nodes=new_nodes,
            graph_edges=[(src, tgt) for src, tgts in graph.items() for tgt in tgts],
            pagerank_scores=scores,
            file_fingerprints=new_fingerprints,
            built_at=time.time(),
        )
        self._state = state
        self._save_cache(state)
        return state

    def render_summary(self, max_files: int | None = None, max_defs_per_file: int = 8) -> str:
        """生成 RepoMap 摘要文本。

        按 PageRank 分数排序，优先展示重要文件及其定义。

        Args:
            max_files: 最多展示的文件数，默认使用初始化时的设置
            max_defs_per_file: 每个文件最多展示的定义数

        Returns:
            格式化的摘要文本
        """
        if self._state is None:
            self.build()

        max_files = max_files or self.max_summary_files
        scores = self._state.pagerank_scores
        nodes = self._state.file_nodes

        if not scores:
            return "RepoMap: (no code files found)"

        sorted_files = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        lines = ["RepoMap (key files by importance):"]
        shown = 0
        for rel_path, score in sorted_files:
            if shown >= max_files:
                break
            node = nodes.get(rel_path)
            if not node:
                continue

            defs = node.get("definitions", [])[:max_defs_per_file]
            def_str = ", ".join(defs) if defs else "(no top-level definitions)"
            ref_count = len(node.get("references", []))
            ref_by_count = sum(
                1 for n in nodes.values() if rel_path in n.get("references", [])
            )

            lines.append(f"  {rel_path} (score: {score:.3f}, refs: {ref_count}, cited_by: {ref_by_count})")
            lines.append(f"    defs: {def_str}")
            shown += 1

        lines.append(f"  ({shown}/{len(sorted_files)} files shown)")
        return "\n".join(lines)

    def get_important_files(self, limit: int = 10) -> List[str]:
        """获取最重要的文件路径列表。"""
        if self._state is None:
            self.build()
        scores = self._state.pagerank_scores
        sorted_files = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [rel for rel, _ in sorted_files[:limit]]

    def invalidate_cache(self):
        """使缓存失效，下次 build 将全量重建。"""
        self._state = None
        self._file_nodes = {}
        if self._cache_path.exists():
            self._cache_path.unlink()

    def fingerprint(self) -> str:
        """返回当前 RepoMap 状态的指纹。"""
        if self._state is None:
            self.build()
        return hashlib.sha256(
            json.dumps(self._state.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()
