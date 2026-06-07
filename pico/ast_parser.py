"""tree-sitter AST 解析器封装。

为 RepoMap 提供基于 tree-sitter 的代码结构分析能力：
- 提取 import / require / use 等模块引用
- 提取函数、类、接口等 top-level 定义
- 提取函数/方法调用关系（用于更精确的引用图）

支持语言：Python, JavaScript, TypeScript, Java, Go, Rust
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from tree_sitter import Language, Parser, Tree
except ImportError:
    Language = None
    Parser = None
    Tree = None

# 语言到 tree-sitter 语言模块的映射
_LANGUAGE_MODULES = {
    ".py": "tree_sitter_python",
    ".js": "tree_sitter_javascript",
    ".jsx": "tree_sitter_javascript",
    ".ts": "tree_sitter_typescript",
    ".tsx": "tree_sitter_typescript",
    ".java": "tree_sitter_java",
    ".go": "tree_sitter_go",
    ".rs": "tree_sitter_rust",
}

# 缓存已加载的 Language 对象
_language_cache: Dict[str, Language] = {}


def _load_language(ext: str) -> Optional[Language]:
    """按需加载 tree-sitter 语言对象。"""
    if ext not in _LANGUAGE_MODULES:
        return None
    if ext in _language_cache:
        return _language_cache[ext]

    module_name = _LANGUAGE_MODULES[ext]
    try:
        module = __import__(module_name)
        language = Language(module.language())
        _language_cache[ext] = language
        return language
    except Exception:
        return None


def _get_parser(ext: str) -> Optional[Parser]:
    """获取对应语言的 Parser。"""
    language = _load_language(ext)
    if language is None:
        return None
    return Parser(language)


@dataclass
class Symbol:
    """代码符号（定义或引用）。"""
    name: str
    kind: str  # function, class, interface, import, call, etc.
    line: int
    column: int
    # 对于 import，记录来源模块名
    source: str = ""


@dataclass
class ASTSummary:
    """单个文件的 AST 分析摘要。"""
    imports: List[Symbol] = field(default_factory=list)
    definitions: List[Symbol] = field(default_factory=list)
    calls: List[Symbol] = field(default_factory=list)


def _node_text(source: bytes, node) -> str:
    """获取节点对应的源代码文本。"""
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _node_start(node) -> Tuple[int, int]:
    """获取节点的起始行列号（1-based line, 0-based column）。"""
    return node.start_point[0] + 1, node.start_point[1]


class PythonASTExtractor:
    """Python AST 提取器。"""

    @staticmethod
    def extract(source: bytes, tree: Tree) -> ASTSummary:
        summary = ASTSummary()
        root = tree.root_node

        def walk(node):
            if node.type == "import_statement":
                # import foo, foo.bar
                for child in node.children:
                    if child.type == "dotted_name":
                        name = _node_text(source, child)
                        summary.imports.append(Symbol(name, "import", *_node_start(child), source=name))
                    elif child.type == "aliased_import":
                        for sub in child.children:
                            if sub.type == "dotted_name":
                                name = _node_text(source, sub)
                                summary.imports.append(Symbol(name, "import", *_node_start(sub), source=name))

            elif node.type == "import_from_statement":
                # from foo import bar
                module_name = ""
                for child in node.children:
                    if child.type == "dotted_name" and not module_name:
                        module_name = _node_text(source, child)
                    elif child.type == "relative_import":
                        module_name = _node_text(source, child)
                if module_name:
                    summary.imports.append(Symbol(module_name, "import_from", *_node_start(node), source=module_name))

            elif node.type == "function_definition":
                name_node = next((c for c in node.children if c.type == "identifier"), None)
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "function", *_node_start(name_node)))

            elif node.type == "class_definition":
                name_node = next((c for c in node.children if c.type == "identifier"), None)
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "class", *_node_start(name_node)))

            elif node.type == "call":
                func_node = node.child_by_field_name("function")
                if func_node:
                    name = _node_text(source, func_node)
                    summary.calls.append(Symbol(name, "call", *_node_start(func_node)))

            for child in node.children:
                walk(child)

        walk(root)
        return summary


class JavaScriptASTExtractor:
    """JavaScript / JSX AST 提取器。"""

    @staticmethod
    def extract(source: bytes, tree: Tree) -> ASTSummary:
        summary = ASTSummary()
        root = tree.root_node

        def walk(node):
            if node.type == "import_statement":
                source_node = node.child_by_field_name("source")
                if source_node:
                    src = _node_text(source, source_node).strip("'\"")
                    summary.imports.append(Symbol(src, "import", *_node_start(source_node), source=src))

            elif node.type == "import_require_clause":
                source_node = node.child_by_field_name("source")
                if source_node:
                    src = _node_text(source, source_node).strip("'\"")
                    summary.imports.append(Symbol(src, "require", *_node_start(source_node), source=src))

            elif node.type == "function_declaration":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "function", *_node_start(name_node)))

            elif node.type == "class_declaration":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "class", *_node_start(name_node)))

            elif node.type == "variable_declarator":
                name_node = node.child_by_field_name("name")
                value_node = node.child_by_field_name("value")
                if name_node and value_node and value_node.type in ("arrow_function", "function"):
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "function", *_node_start(name_node)))

            elif node.type == "call_expression":
                func_node = node.child_by_field_name("function")
                if func_node:
                    name = _node_text(source, func_node)
                    summary.calls.append(Symbol(name, "call", *_node_start(func_node)))

            for child in node.children:
                walk(child)

        walk(root)
        return summary


class TypeScriptASTExtractor:
    """TypeScript / TSX AST 提取器（复用 JS 逻辑并扩展 TS 特有节点）。"""

    @staticmethod
    def extract(source: bytes, tree: Tree) -> ASTSummary:
        summary = JavaScriptASTExtractor.extract(source, tree)
        root = tree.root_node

        def walk(node):
            if node.type == "interface_declaration":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "interface", *_node_start(name_node)))

            elif node.type == "type_alias_declaration":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "type", *_node_start(name_node)))

            elif node.type == "enum_declaration":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "enum", *_node_start(name_node)))

            for child in node.children:
                walk(child)

        walk(root)
        return summary


class JavaASTExtractor:
    """Java AST 提取器。"""

    @staticmethod
    def extract(source: bytes, tree: Tree) -> ASTSummary:
        summary = ASTSummary()
        root = tree.root_node

        def walk(node):
            if node.type == "import_declaration":
                for child in node.children:
                    if child.type == "scoped_identifier" or child.type == "identifier":
                        name = _node_text(source, child)
                        summary.imports.append(Symbol(name, "import", *_node_start(child), source=name))

            elif node.type == "class_declaration":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "class", *_node_start(name_node)))

            elif node.type == "interface_declaration":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "interface", *_node_start(name_node)))

            elif node.type == "method_declaration":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "method", *_node_start(name_node)))

            elif node.type == "method_invocation":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.calls.append(Symbol(name, "call", *_node_start(name_node)))

            for child in node.children:
                walk(child)

        walk(root)
        return summary


class GoASTExtractor:
    """Go AST 提取器。"""

    @staticmethod
    def extract(source: bytes, tree: Tree) -> ASTSummary:
        summary = ASTSummary()
        root = tree.root_node

        def walk(node):
            if node.type == "import_spec":
                path_node = node.child_by_field_name("path")
                if path_node:
                    src = _node_text(source, path_node).strip('"`')
                    summary.imports.append(Symbol(src, "import", *_node_start(path_node), source=src))

            elif node.type == "function_declaration":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "function", *_node_start(name_node)))

            elif node.type == "method_declaration":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "method", *_node_start(name_node)))

            elif node.type == "type_declaration":
                for spec in node.children:
                    if spec.type == "type_spec":
                        name_node = spec.child_by_field_name("name")
                        if name_node:
                            name = _node_text(source, name_node)
                            summary.definitions.append(Symbol(name, "type", *_node_start(name_node)))

            elif node.type == "call_expression":
                func_node = node.child_by_field_name("function")
                if func_node:
                    name = _node_text(source, func_node)
                    summary.calls.append(Symbol(name, "call", *_node_start(func_node)))

            for child in node.children:
                walk(child)

        walk(root)
        return summary


class RustASTExtractor:
    """Rust AST 提取器。"""

    @staticmethod
    def extract(source: bytes, tree: Tree) -> ASTSummary:
        summary = ASTSummary()
        root = tree.root_node

        def walk(node):
            if node.type == "use_declaration":
                for child in node.children:
                    if child.type == "scoped_use_list" or child.type == "identifier" or child.type == "scoped_identifier":
                        name = _node_text(source, child)
                        summary.imports.append(Symbol(name, "use", *_node_start(child), source=name))

            elif node.type == "function_item":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "function", *_node_start(name_node)))

            elif node.type == "struct_item":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "struct", *_node_start(name_node)))

            elif node.type == "trait_item":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "trait", *_node_start(name_node)))

            elif node.type == "enum_item":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = _node_text(source, name_node)
                    summary.definitions.append(Symbol(name, "enum", *_node_start(name_node)))

            elif node.type == "impl_item":
                for child in node.children:
                    if child.type == "declaration_list":
                        for decl in child.children:
                            if decl.type == "function_item":
                                name_node = decl.child_by_field_name("name")
                                if name_node:
                                    name = _node_text(source, name_node)
                                    summary.definitions.append(Symbol(name, "method", *_node_start(name_node)))

            elif node.type == "call_expression":
                func_node = node.child_by_field_name("function")
                if func_node:
                    name = _node_text(source, func_node)
                    summary.calls.append(Symbol(name, "call", *_node_start(func_node)))

            for child in node.children:
                walk(child)

        walk(root)
        return summary


# 扩展名到提取器的映射
_EXTRACTORS = {
    ".py": PythonASTExtractor,
    ".js": JavaScriptASTExtractor,
    ".jsx": JavaScriptASTExtractor,
    ".ts": TypeScriptASTExtractor,
    ".tsx": TypeScriptASTExtractor,
    ".java": JavaASTExtractor,
    ".go": GoASTExtractor,
    ".rs": RustASTExtractor,
}


def parse_file(path: str | Path) -> Optional[ASTSummary]:
    """解析单个代码文件，返回 AST 摘要。

    Args:
        path: 文件路径

    Returns:
        ASTSummary 或 None（如果文件不支持或解析失败）
    """
    path = Path(path)
    ext = path.suffix.lower()

    parser = _get_parser(ext)
    if parser is None:
        return None

    try:
        source = path.read_bytes()
        tree = parser.parse(source)
    except Exception:
        return None

    extractor_class = _EXTRACTORS.get(ext)
    if extractor_class is None:
        return None

    try:
        return extractor_class.extract(source, tree)
    except Exception:
        return None


def is_available() -> bool:
    """检查 tree-sitter 是否可用。"""
    return Language is not None and Parser is not None


def supported_extensions() -> List[str]:
    """返回支持解析的文件扩展名列表。"""
    return list(_EXTRACTORS.keys())
