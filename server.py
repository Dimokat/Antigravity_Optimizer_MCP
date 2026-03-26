import sys
import os
import logging
import ast
import asyncio
import re
import difflib
import subprocess

# --- 1. THE PROTOCOL SHIELD ---
# Redirect stdout to stderr immediately. This prevents library banners
# and progress bars from corrupting the JSON-RPC pipe the IDE uses.
_original_stdout = sys.stdout
sys.stdout = sys.stderr

# Disable library noise and progress bars
os.environ["FASTMCP_LOG_LEVEL"] = "ERROR"
os.environ["TQDM_DISABLE"] = "1"
os.environ["FAST_PROGRESS"] = "0"

# Silence noisy network and embedding loggers
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("fastembed").setLevel(logging.WARNING)

from fastmcp import FastMCP
from qdrant_client import QdrantClient

# Initialize FastMCP Server
mcp = FastMCP("Antigravity-Optimizer")

# --- 2. LOCAL RAG COMPONENTS & LAZY LOADING ---
_embed_model = None
_index_lock = asyncio.Lock()
_q_clients = {}


def _get_project_root(path: str) -> str:
    """Finds the nearest .git directory to determine the project root."""
    path = os.path.abspath(path)
    current = path
    while current != os.path.dirname(current):
        if os.path.isdir(os.path.join(current, ".git")):
            return current
        current = os.path.dirname(current)
    return path


def _get_git_info(project_root: str) -> dict:
    """Extracts git branch, commit hash, and date."""

    def run_git(args):
        try:
            res = subprocess.run(
                ["git"] + args,
                cwd=project_root,
                capture_output=True,
                text=True,
                check=True,
            )
            return res.stdout.strip()
        except Exception:
            return ""

    branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    commit = run_git(["rev-parse", "HEAD"])
    date = run_git(["log", "-1", "--format=%cd", "--date=short"])

    return {
        "branch": branch if branch else "unknown_branch",
        "commit": commit if commit else "unknown_commit",
        "date": date if date else "unknown_date",
    }


def _get_collection_name(git_info: dict) -> str:
    """Creates a valid Qdrant collection name based on git info."""
    branch = re.sub(r"[^a-zA-Z0-9]", "_", git_info["branch"])
    date = git_info["date"].replace("-", "_")
    commit = git_info["commit"][:7] if git_info["commit"] != "unknown_commit" else "idx"
    return f"{branch}_{date}_{commit}"


def _get_qdrant_client(project_root: str) -> QdrantClient:
    """Resolves the DB location dynamically per project."""
    global _q_clients
    if project_root in _q_clients:
        return _q_clients[project_root]

    base_name = os.path.basename(project_root) or "Project"
    parent_dir = os.path.dirname(project_root)

    qdrant_path = os.path.join(parent_dir, f"{base_name}_Optimizer_MCP_data", "Indexes")

    os.makedirs(qdrant_path, exist_ok=True)
    client = QdrantClient(path=qdrant_path)
    _q_clients[project_root] = client
    return client


def get_model():
    """
    Lazy-loads the heavy 100MB+ embedding model only when a RAG tool is called.
    This prevents the IDE from timing out during the initial handshake.

    Collection creation is intentionally left to q_client.add() — it uses
    fastembed internally and auto-creates the collection with the correct
    named-vector schema (fast-bge-small-en). Manual creation with a plain
    size/distance config would conflict with that named schema.
    """
    global _embed_model
    if _embed_model is None:
        from fastembed import TextEmbedding

        _embed_model = TextEmbedding()
    return _embed_model


def prune_context(text: str, max_chars: int = 5000) -> str:
    """
    Keeps tool output within the LLM's context window limits.
    For long content, preserves both the head and tail since both
    are typically more useful than the middle (e.g., for log files).
    """
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return (
        f"{text[:half]}"
        f"\n\n[... {len(text) - max_chars} characters omitted ...]\n\n"
        f"{text[-half:]}"
    )


# --- File type detection ---
PYTHON_EXTS = (".py",)
TS_JS_EXTS = (".ts", ".tsx", ".js", ".jsx")
ALL_CODE_EXTS = PYTHON_EXTS + TS_JS_EXTS
INDEXABLE_EXTS = (
    ".md",
    ".txt",
    ".py",
    ".json",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".css",
    ".html",
)
SKIP_DIRS = {
    ".venv",
    ".git",
    "__pycache__",
    "node_modules",
    "dist",
    ".next",
    ".nuxt",
    "build",
}
MAX_FILE_CHARS = 100_000


def _extract_ts_js_functions(content: str) -> list[str]:
    """Extract function/method names from TypeScript/JavaScript code using regex."""
    patterns = [
        r"(?:export\s+)?(?:async\s+)?function\s+(\w+)",
        r"(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\(",
        r"(?:public|private|protected)?\s*(?:async\s+)?(\w+)\s*\([^)]*\)\s*[:{]",
    ]
    names = []
    for pat in patterns:
        names.extend(re.findall(pat, content))
    seen = set()
    return [n for n in names if n not in seen and not seen.add(n)]


def _check_ts_js_style(content: str) -> list[str]:
    """Analyze TypeScript/JavaScript code for agentic style issues."""
    issues = []
    func_pattern = re.compile(
        r"(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\(([^)]*)\)", re.MULTILINE
    )
    arrow_pattern = re.compile(
        r"(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\(([^)]*)\)",
        re.MULTILINE,
    )

    all_funcs = list(func_pattern.finditer(content)) + list(
        arrow_pattern.finditer(content)
    )

    for match in all_funcs:
        name = match.group(1)
        params = match.group(2).strip()

        if params:
            for param in params.split(","):
                param = param.strip()
                if param and ":" not in param:
                    issues.append(
                        f"⚠️ '{name}' has untyped parameter '{param.split('=')[0].strip()}'. Add TypeScript types for better agent compatibility."
                    )
                    break

        func_start = match.start()
        preceding = content[max(0, func_start - 300) : func_start]
        if "/**" not in preceding and "//" not in preceding.splitlines()[-1:]:
            issues.append(
                f"❌ '{name}' has no JSDoc or comment describing its purpose."
            )

    return issues


def _delete_existing_doc(q_client: QdrantClient, collection_name: str, file_path: str):
    """Remove any previously indexed vectors for a given file path to avoid duplicates."""
    try:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        q_client.delete(
            collection_name=collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="path", match=MatchValue(value=file_path))]
            ),
        )
    except Exception:
        pass


# --- 3. THE COMPLETE TOOLSET ---


@mcp.tool()
async def document_and_index_code(file_path: str, documentation_summary: str):
    """
    Extracts functions and structure from a code file and indexes it into the
    local RAG knowledge base. Call this after writing a new module or feature
    so the agent can find and reuse it later. Re-indexing the same file safely
    replaces the old entry.

    Args:
        file_path: Absolute or relative path to the .py / .ts / .js / .tsx / .jsx file.
        documentation_summary: A plain-English description of what this file does.
    """
    if not os.path.exists(file_path):
        return f"Error: {file_path} not found."

    try:
        project_root = _get_project_root(file_path)
        git_info = _get_git_info(project_root)
        collection_name = _get_collection_name(git_info)
        q_client = _get_qdrant_client(project_root)

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        if len(content) > MAX_FILE_CHARS:
            return (
                f"⚠️ {file_path} is too large ({len(content):,} chars). "
                f"Split it into smaller modules or use index_local_directory."
            )

        ext = os.path.splitext(file_path)[1].lower()
        if ext in PYTHON_EXTS:
            tree = ast.parse(content)
            functions_found = [
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
        elif ext in TS_JS_EXTS:
            functions_found = _extract_ts_js_functions(content)
        else:
            functions_found = []

        get_model()

        async with _index_lock:
            _delete_existing_doc(q_client, collection_name, file_path)
            q_client.add(
                collection_name=collection_name,
                documents=[
                    f"File: {file_path}\nFunctions: {', '.join(functions_found)}\nSummary: {documentation_summary}\nCode:\n{content}"
                ],
                metadata=[{"path": file_path}],
            )

        return f"✅ Indexed {len(functions_found)} functions from {file_path} to {collection_name}."
    except Exception as e:
        return f"Indexing failed: {str(e)}"


@mcp.tool()
async def check_agentic_style(file_path: str):
    """
    Analyzes a source file for agent-compatibility issues:
      1. Missing type hints / TypeScript annotations (agents need these to parse inputs)
      2. Missing docstrings / JSDoc comments (agents use these as tool descriptions)
      3. Blocking I/O inside sync functions (causes IDE hangs)

    Supports Python, TypeScript, and JavaScript files.

    Args:
        file_path: Absolute or relative path to the source file.
    """
    if not os.path.exists(file_path):
        return f"Error: {file_path} not found."

    try:
        ext = os.path.splitext(file_path)[1].lower()
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        issues = []

        if ext in PYTHON_EXTS:
            tree = ast.parse(content)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not node.returns or not all(
                        arg.annotation for arg in node.args.args
                    ):
                        issues.append(
                            f"⚠️ '{node.name}' is missing type hints (agents need these to map inputs)."
                        )
                    if ast.get_docstring(node) is None:
                        issues.append(
                            f"❌ '{node.name}' has no docstring (the agent won't know how to use this tool)."
                        )
                    if isinstance(node, ast.FunctionDef):
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.Call) and getattr(
                                sub.func, "id", ""
                            ) in ["sleep", "read", "request"]:
                                issues.append(
                                    f"⚡ '{node.name}' uses blocking I/O. Convert to async to prevent IDE lag."
                                )

        elif ext in TS_JS_EXTS:
            issues = _check_ts_js_style(content)

        else:
            return f"⚠️ Unsupported file type '{ext}'. Supported: {', '.join(ALL_CODE_EXTS)}"

        return (
            "✅ This code is perfectly optimized for agentic workflows!"
            if not issues
            else "Optimization opportunities:\n" + "\n".join(issues)
        )
    except Exception as e:
        return f"Analysis error: {str(e)}"


@mcp.tool()
async def analyze_project_health(path: str = "."):
    """
    Walks the project directory and summarizes file counts by type.
    Useful for understanding the scope of a codebase before optimization.

    Args:
        path: Root directory to scan. Defaults to the current working directory.
    """
    try:
        file_counts = {}
        total = 0
        for root, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for f in files:
                ext = os.path.splitext(f)[1].lower()
                file_counts[ext] = file_counts.get(ext, 0) + 1
                total += 1

        top = sorted(file_counts.items(), key=lambda x: -x[1])[:15]
        breakdown = ", ".join(f"{ext or '(no ext)'}: {cnt}" for ext, cnt in top)
        code_files = sum(file_counts.get(e, 0) for e in ALL_CODE_EXTS)
        return (
            f"Found {total} files ({code_files} code files ready for optimization).\n"
            f"Top types: {breakdown}"
        )
    except Exception as e:
        return f"Error scanning directory: {str(e)}"


@mcp.tool()
async def index_local_directory(directory_path: str):
    """
    Recursively scans a folder and indexes all supported files into the
    persistent local RAG knowledge base. Previously indexed files are
    replaced, not duplicated.

    Args:
        directory_path: Absolute or relative path to the folder to index.
    """
    if not os.path.exists(directory_path):
        return f"Error: {directory_path} not found."

    project_root = _get_project_root(directory_path)
    git_info = _get_git_info(project_root)
    collection_name = _get_collection_name(git_info)
    q_client = _get_qdrant_client(project_root)

    get_model()
    count = 0
    skipped_too_large = 0
    errors: list[str] = []

    async with _index_lock:
        for root, dirs, files in os.walk(directory_path):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for file in files:
                if file.endswith(INDEXABLE_EXTS):
                    path = os.path.join(root, file)
                    try:
                        with open(path, "r", encoding="utf-8") as f:
                            content = f.read()
                        if len(content) > MAX_FILE_CHARS:
                            skipped_too_large += 1
                            continue
                        _delete_existing_doc(q_client, collection_name, path)
                        q_client.add(
                            collection_name=collection_name,
                            documents=[content],
                            metadata=[{"path": path}],
                        )
                        count += 1
                    except Exception as e:
                        errors.append(f"{path}: {e}")
                        continue

    parts = [f"✅ Indexing complete. Added {count} files to `{collection_name}`."]
    if skipped_too_large:
        parts.append(
            f"⚠️ {skipped_too_large} file(s) skipped — exceeded {MAX_FILE_CHARS:,} char limit."
        )
    if errors:
        sample = "\n  ".join(errors[:5])
        parts.append(f"❌ {len(errors)} file(s) failed:\n  {sample}")
        if len(errors) > 5:
            parts.append(f"  ... and {len(errors) - 5} more.")
    return "\n".join(parts)


@mcp.tool()
async def query_local_knowledge(
    query: str, path: str = ".", collection_name: str = None, limit: int = 3
):
    """
    Searches the local RAG knowledge base for code or documentation
    relevant to a query. Returns the most semantically similar snippets.

    Args:
        query: Natural-language description of what you're looking for.
        path: Path to resolve the project context. Defaults to current directory.
        collection_name: Optional explicit index/commit to query. If None, uses current commit index.
        limit: Number of results to return (default 3).
    """
    get_model()
    project_root = _get_project_root(path)
    q_client = _get_qdrant_client(project_root)

    if not collection_name:
        git_info = _get_git_info(project_root)
        collection_name = _get_collection_name(git_info)

    try:
        existing = [c.name for c in q_client.get_collections().collections]
        if collection_name not in existing:
            return f"⚠️ Collection '{collection_name}' not found. Either index the current commit, or pass a valid `collection_name` from list_available_indexes."

        results = q_client.query(
            collection_name=collection_name, query_text=query, limit=limit
        )
        if not results:
            return "No matching information found in local RAG."

        formatted = [
            f"Source: {res.metadata['path']}\nContent:\n{res.document}"
            for res in results
        ]
        return prune_context("\n" + "=" * 40 + "\n".join(formatted))
    except Exception as e:
        return f"Search error: {str(e)}"


@mcp.tool()
async def search_local_docs(query: str, path: str = ".", collection_name: str = None):
    """Alias for query_local_knowledge. Searches the private local documentation index."""
    return await query_local_knowledge(query, path, collection_name)


@mcp.tool()
async def index_project_docs(folder_path: str):
    """Alias for index_local_directory. Indexes a documentation or source folder."""
    return await index_local_directory(folder_path)


@mcp.tool()
async def read_large_log(file_path: str):
    """
    Reads a log file with automatic head+tail pruning to prevent token overflow.
    Both the beginning and end of the log are preserved, which is ideal for
    capturing startup context and the most recent error output.

    Args:
        file_path: Absolute or relative path to the log file.
    """
    if not os.path.exists(file_path):
        return f"Error: {file_path} not found."
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return prune_context(f.read())
    except Exception as e:
        return f"Read error: {str(e)}"


@mcp.tool()
async def get_function_source(file_path: str, function_name: str):
    """
    Extracts and returns the full source code of a single named function or
    class method. Supports Python (via AST) and TypeScript/JavaScript (via regex).
    Ideal for read→analyze→fix agent loops without loading the whole file.

    Args:
        file_path: Absolute or relative path to the source file.
        function_name: The exact name of the function or method to extract.
    """
    if not os.path.exists(file_path):
        return f"Error: {file_path} not found."

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            lines = content.splitlines()

        ext = os.path.splitext(file_path)[1].lower()

        if ext in PYTHON_EXTS:
            tree = ast.parse(content)
            for node in ast.walk(tree):
                if (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name == function_name
                ):
                    start = node.lineno - 1
                    end = node.end_lineno
                    snippet = "\n".join(lines[start:end])
                    return f"# {file_path}:{node.lineno}-{node.end_lineno}\n{snippet}"
            return f"Function '{function_name}' not found in {file_path}."

        elif ext in TS_JS_EXTS:
            pattern = re.compile(
                rf"(?:export\s+)?(?:async\s+)?(?:function\s+{re.escape(function_name)}"
                rf"|(?:const|let|var)\s+{re.escape(function_name)}\s*=)",
            )
            start_line = None
            for i, line in enumerate(lines):
                if pattern.search(line):
                    start_line = i
                    break
            if start_line is None:
                return f"Function '{function_name}' not found in {file_path}."

            depth = 0
            end_line = start_line
            found_open = False
            for i in range(start_line, len(lines)):
                depth += lines[i].count("{") - lines[i].count("}")
                if lines[i].count("{") > 0:
                    found_open = True
                if found_open and depth <= 0:
                    end_line = i
                    break

            snippet = "\n".join(lines[start_line : end_line + 1])
            return f"// {file_path}:{start_line + 1}-{end_line + 1}\n{snippet}"

        else:
            return f"⚠️ Unsupported file type '{ext}'. Supported: {', '.join(ALL_CODE_EXTS)}"

    except Exception as e:
        return f"Error extracting function: {str(e)}"


@mcp.tool()
async def git_diff_summary(path: str = "."):
    """
    Returns a summary of all uncommitted changes in the git repository.
    Includes both staged and unstaged modifications. Useful for giving
    the agent context on what's currently in-flight before a code review
    or commit.

    Args:
        path: Root directory of the git repository. Defaults to current directory.
    """
    try:

        def run_git(args):
            return subprocess.run(
                ["git"] + args,
                cwd=os.path.abspath(path),
                capture_output=True,
                text=True,
                timeout=15,
            )

        check = run_git(["rev-parse", "--is-inside-work-tree"])
        if check.returncode != 0:
            return f"⚠️ {path} is not inside a git repository."

        staged = run_git(["diff", "--cached", "--stat"]).stdout.strip()
        unstaged = run_git(["diff", "--stat"]).stdout.strip()
        untracked_raw = run_git(
            ["ls-files", "--others", "--exclude-standard"]
        ).stdout.strip()
        untracked = "\n".join(untracked_raw.splitlines()[:20]) if untracked_raw else ""

        diff_detail = run_git(["diff", "HEAD"]).stdout.strip()

        parts = []
        if staged:
            parts.append(f"📦 Staged changes:\n{staged}")
        if unstaged:
            parts.append(f"✏️ Unstaged changes:\n{unstaged}")
        if untracked:
            parts.append(f"❓ Untracked files:\n{untracked}")
        if not parts:
            return "✅ No uncommitted changes in the working tree."

        summary = "\n\n".join(parts)
        if diff_detail:
            summary += (
                f"\n\n--- Full diff ---\n{prune_context(diff_detail, max_chars=3000)}"
            )
        return summary

    except subprocess.TimeoutExpired:
        return "⚠️ git command timed out."
    except Exception as e:
        return f"Error reading git diff: {str(e)}"


@mcp.tool()
async def find_todos_and_fixmes(path: str = "."):
    """
    Recursively scans the project for TODO, FIXME, HACK, XXX, and NOTE
    comments across all code files. Returns a grouped list with file paths
    and line numbers so the agent can prioritize technical debt.

    Args:
        path: Root directory to scan. Defaults to current directory.
    """
    try:
        pattern = re.compile(
            r"#.*\b(TODO|FIXME|HACK|XXX|NOTE)\b.*|//.*\b(TODO|FIXME|HACK|XXX|NOTE)\b.*",
            re.IGNORECASE,
        )
        results = {}
        total = 0

        for root, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for file in files:
                if not file.endswith(ALL_CODE_EXTS):
                    continue
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        for lineno, line in enumerate(f, 1):
                            if pattern.search(line):
                                results.setdefault(file_path, []).append(
                                    f"  L{lineno}: {line.strip()}"
                                )
                                total += 1
                except Exception:
                    continue

        if not results:
            return "✅ No TODO/FIXME/HACK comments found in the project."

        lines = [f"Found {total} comment(s) across {len(results)} file(s):\n"]
        for file_path, comments in sorted(results.items()):
            lines.append(f"\n📄 {file_path}")
            lines.extend(comments)

        return prune_context("\n".join(lines))
    except Exception as e:
        return f"Error scanning for comments: {str(e)}"


@mcp.tool()
async def compare_files(path_a: str, path_b: str):
    """
    Produces a unified diff between two files. Useful for reviewing
    before/after changes when the agent is iterating on a refactor,
    or comparing two versions of a module.

    Args:
        path_a: Absolute or relative path to the original (before) file.
        path_b: Absolute or relative path to the modified (after) file.
    """
    for p in (path_a, path_b):
        if not os.path.exists(p):
            return f"Error: {p} not found."
    try:
        with open(path_a, "r", encoding="utf-8") as f:
            lines_a = f.readlines()
        with open(path_b, "r", encoding="utf-8") as f:
            lines_b = f.readlines()

        diff = list(
            difflib.unified_diff(lines_a, lines_b, fromfile=path_a, tofile=path_b)
        )
        if not diff:
            return "✅ Files are identical."

        return prune_context("".join(diff))
    except Exception as e:
        return f"Error comparing files: {str(e)}"


@mcp.tool()
async def reset_index(path: str = "."):
    """
    Deletes and recreates the local RAG collection for this project, wiping all indexed data.
    Use this when the vector schema is stale (e.g., after upgrading fastembed
    or qdrant-client) or to start fresh.
    """
    global _embed_model
    project_root = _get_project_root(path)
    q_client = _get_qdrant_client(project_root)

    try:
        existing = [c.name for c in q_client.get_collections().collections]
        if not existing:
            return "ℹ️ No collections found — nothing to reset."

        for c_name in existing:
            q_client.delete_collection(c_name)

        _embed_model = None
        return f"✅ All {len(existing)} indexes wiped for project {os.path.basename(project_root)}."
    except Exception as e:
        return f"Error resetting index: {str(e)}"


@mcp.tool()
async def get_index_status(path: str = "."):
    """
    Checks the indexing status of the project at the given path.
    Returns the current git branch, commit hash, and whether an index exists
    for the current commit in the database.
    """
    project_root = _get_project_root(path)
    git_info = _get_git_info(project_root)
    collection_name = _get_collection_name(git_info)

    try:
        q_client = _get_qdrant_client(project_root)
        existing = [c.name for c in q_client.get_collections().collections]

        if collection_name in existing:
            return f"✅ Index exists for current commit.\\nBranch: {git_info['branch']}\\nCommit: {git_info['commit']}\\nCollection: {collection_name}"
        else:
            return f"⚠️ No index found for current commit.\\nBranch: {git_info['branch']}\\nCommit: {git_info['commit']}\\nMissing Collection: {collection_name}\\n\\nAsk the user if they would like to index the current branch/commit."
    except Exception as e:
        return f"Error checking index status: {str(e)}"


@mcp.tool()
async def list_available_indexes(path: str = "."):
    """
    Lists all available git branch/commit indices stored for the given project.
    """
    project_root = _get_project_root(path)
    try:
        q_client = _get_qdrant_client(project_root)
        existing = [c.name for c in q_client.get_collections().collections]

        if not existing:
            return "No indexes found for this project."

        return "Available Indexes:\\n" + "\\n".join(f"- {name}" for name in existing)
    except Exception as e:
        return f"Error listing indexes: {str(e)}"


if __name__ == "__main__":
    sys.stdout = _original_stdout
    mcp.run()
