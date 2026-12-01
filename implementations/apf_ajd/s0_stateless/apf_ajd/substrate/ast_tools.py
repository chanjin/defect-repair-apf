"""Deterministic Python source inspection tools.

The symbol extraction and compact-skeleton use cases are informed by
Agentless (OpenAutoCoder, MIT License); this module is a clean implementation
with the standard library and explicit result types.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class Symbol:
    """A class/function definition identified by its qualified name and span."""

    name: str
    kind: str
    qualified_name: str
    start_line: int
    end_line: int
    signature: str


@dataclass(frozen=True)
class ParseResult:
    """AST extraction result; syntax errors are reported as data."""

    symbols: tuple[Symbol, ...]
    imports: tuple[str, ...]
    calls: tuple[str, ...]
    syntax_error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "symbols": [asdict(item) for item in self.symbols],
            "imports": list(self.imports),
            "calls": list(self.calls),
            "syntax_error": self.syntax_error,
        }


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Return a stable, source-like function signature without its body."""
    args = node.args
    parts: list[str] = []
    positional = list(args.posonlyargs) + list(args.args)
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    posonly_count = len(args.posonlyargs)

    for index, (arg, default) in enumerate(zip(positional, defaults)):
        rendered = arg.arg
        if arg.annotation is not None:
            rendered += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            rendered += f" = {ast.unparse(default)}"
        parts.append(rendered)
        if posonly_count and index + 1 == posonly_count:
            parts.append("/")

    if args.vararg:
        rendered = "*" + args.vararg.arg
        if args.vararg.annotation is not None:
            rendered += f": {ast.unparse(args.vararg.annotation)}"
        parts.append(rendered)
    elif args.kwonlyargs:
        parts.append("*")

    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        rendered = arg.arg
        if arg.annotation is not None:
            rendered += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            rendered += f" = {ast.unparse(default)}"
        parts.append(rendered)

    if args.kwarg:
        rendered = "**" + args.kwarg.arg
        if args.kwarg.annotation is not None:
            rendered += f": {ast.unparse(args.kwarg.annotation)}"
        parts.append(rendered)

    result = f"({', '.join(parts)})"
    if node.returns is not None:
        result += f" -> {ast.unparse(node.returns)}"
    return result


class _DefinitionVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.symbols: list[Symbol] = []
        self.imports: list[str] = []
        self.calls: list[str] = []
        self._scope: list[str] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qualified = ".".join([*self._scope, node.name])
        self.symbols.append(
            Symbol(node.name, "class", qualified, node.lineno, node.end_lineno or node.lineno, "")
        )
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, "function")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node, "async_function")

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, kind: str) -> None:
        qualified = ".".join([*self._scope, node.name])
        self.symbols.append(
            Symbol(
                node.name,
                kind,
                qualified,
                node.lineno,
                node.end_lineno or node.lineno,
                _signature(node),
            )
        )
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    def visit_Import(self, node: ast.Import) -> None:
        self.imports.extend(alias.name for alias in node.names)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = "." * node.level + (node.module or "")
        self.imports.append(module)

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node.func)
        if name:
            self.calls.append(name)
        self.generic_visit(node)


def _call_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def parse_python_source(source: str) -> ParseResult:
    """Extract definitions, imports and syntactic call names from Python text."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return ParseResult((), (), (), f"{exc.msg} (line {exc.lineno}, column {exc.offset})")

    visitor = _DefinitionVisitor()
    visitor.visit(tree)
    return ParseResult(
        symbols=tuple(visitor.symbols),
        imports=tuple(dict.fromkeys(visitor.imports)),
        calls=tuple(dict.fromkeys(visitor.calls)),
    )


def create_skeleton(source: str, *, keep_module_assignments: bool = True) -> str:
    """Keep imports, definitions and optionally module assignments; elide bodies.

    The output is context for model reasoning, not executable source. Parse
    failures return the original text so information is never silently lost.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source

    lines = source.splitlines()
    keep_lines: set[int] = set()
    body_ranges: list[tuple[int, int]] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            keep_lines.add(node.lineno)
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        keep_lines.add(child.lineno)
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            body_ranges.append((child.lineno + 1, child.end_lineno or child.lineno))
            else:
                body_ranges.append((node.lineno + 1, node.end_lineno or node.lineno))
        elif isinstance(node, (ast.Import, ast.ImportFrom)) or keep_module_assignments:
            keep_lines.add(node.lineno)
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Import, ast.ImportFrom)):
                for line_no in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    keep_lines.add(line_no)

    removed = {
        line_no
        for start, end in body_ranges
        for line_no in range(start, end + 1)
        if line_no not in keep_lines
    }
    output: list[str] = []
    in_elision = False
    for line_no, line in enumerate(lines, start=1):
        if line_no in removed:
            if not in_elision:
                output.append("    ...")
                in_elision = True
            continue
        output.append(line)
        in_elision = False
    return "\n".join(output) + ("\n" if source.endswith("\n") else "")
