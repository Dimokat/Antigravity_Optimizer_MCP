import sys
import os
import json
import logging
import ast
import asyncio
import re
import difflib
import subprocess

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
    """Extracts git branch and current commit hash."""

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
    """
    Creates a Qdrant collection name scoped to the branch only.
    One persistent collection per branch — commits update it incrementally
    rather than creating a new collection each time.
    """
    branch = re.sub(r"[^a-zA-Z0-9]", "_", git_info["branch"])
    return f"branch_{branch}"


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


# --- Index state helpers -------------------------------------------------


def _get_state_path(project_root: str) -> str:
    """Returns the path to the JSON file that tracks last-indexed commits."""
    base_name = os.path.basename(project_root) or "Project"
    parent_dir = os.path.dirname(project_root)
    return os.path.join(
        parent_dir, f"{base_name}_Optimizer_MCP_data", "index_state.json"
    )


def _load_index_state(project_root: str) -> dict:
    """Loads the index state dict, keyed by collection name."""
    state_path = _get_state_path(project_root)
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_index_state(project_root: str, state: dict) -> None:
    """Persists the index state dict."""
    state_path = _get_state_path(project_root)
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


# --- Git diff helpers ----------------------------------------------------


def _get_changed_files(
    project_root: str, from_commit: str, to_commit: str
) -> tuple[list[str], list[str]]:
    """
    Returns (modified_or_added_paths, deleted_paths) between two commits.
    Paths are absolute.  Renames appear as (deleted old path, added new path).
    """
    try:
        res = subprocess.run(
            ["git", "diff", "--name-status", from_commit, to_commit],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        )
        modified: list[str] = []
        deleted: list[str] = []
        for line in res.stdout.strip().splitlines():
            if not line:
                continue
            parts = line.split("\t")
            status = parts[0][0]  # A, M, D, R, C, …
            if status == "D":
                deleted.append(os.path.join(project_root, parts[1]))
            elif status == "R":
                # Rename: old path deleted, new path added
                deleted.append(os.path.join(project_root, parts[1]))
                modified.append(os.path.join(project_root, parts[2]))
            else:
                modified.append(os.path.join(project_root, parts[-1]))
        return modified, deleted
    except Exception:
        return [], []


def _get_all_repo_files(project_root: str, commit: str) -> list[str]:
    """Lists all tracked files at a given commit. Used for initial full index."""
    try:
        res = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", commit],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return [
            os.path.join(project_root, p) for p in res.stdout.strip().splitlines() if p
        ]
    except Exception:
        return []


# -------------------------------------------------------------------------


def get_model():
    """
    Lazy-loads the heavy 100MB+ embedding model only when a RAG tool is called.
    This prevents the IDE from timing out during the initial handshake.
    """
    global _embed_model
    if _embed_model is None:
        from fastembed import TextEmbedding

        _embed_model = TextEmbedding()
    return _embed_model


def prune_context(text: str, max_chars: int = 5000) -> str:
    """
    Keeps tool output within the LLM's context window limits.
    Preserves both head and tail (ideal for log files).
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
    ".sql",
    ".prisma",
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
    """Remove any previously indexed vectors for a given file path."""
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


def _index_file(
    q_client: QdrantClient,
    collection_name: str,
    file_path: str,
    summary: str | None = None,
) -> str | None:
    """
    Indexes a single file.  Returns an error string on failure, None on success.
    Skips files that are not indexable or exceed the size limit.
    """
    if not any(file_path.endswith(ext) for ext in INDEXABLE_EXTS):
        return None
    if not os.path.isfile(file_path):
        return None
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        return f"{file_path}: {e}"

    if len(content) > MAX_FILE_CHARS:
        return f"{file_path}: exceeds {MAX_FILE_CHARS:,} char limit — skipped"

    ext = os.path.splitext(file_path)[1].lower()
    if ext in PYTHON_EXTS:
        try:
            tree = ast.parse(content)
            functions_found = [
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
        except SyntaxError:
            functions_found = []
    elif ext in TS_JS_EXTS:
        functions_found = _extract_ts_js_functions(content)
    else:
        functions_found = []

    doc = (
        f"File: {file_path}\n"
        f"Functions: {', '.join(functions_found)}\n"
        + (f"Summary: {summary}\n" if summary else "")
        + f"Code:\n{content}"
    )

    _delete_existing_doc(q_client, collection_name, file_path)
    q_client.add(
        collection_name=collection_name,
        documents=[doc],
        metadata=[{"path": file_path}],
    )
    return None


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

        get_model()

        async with _index_lock:
            error = _index_file(
                q_client, collection_name, file_path, documentation_summary
            )

        if error:
            return f"⚠️ {error}"

        ext = os.path.splitext(file_path)[1].lower()
        if ext in PYTHON_EXTS:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            tree = ast.parse(content)
            fn_count = sum(
                1
                for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
        elif ext in TS_JS_EXTS:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            fn_count = len(_extract_ts_js_functions(content))
        else:
            fn_count = 0

        return f"✅ Indexed {fn_count} functions from {file_path} into collection '{collection_name}'."
    except Exception as e:
        return f"Indexing failed: {str(e)}"


@mcp.tool()
async def check_agentic_style(file_path: str):
    """
    Analyzes a source file for agent-compatibility issues:
      1. Missing type hints / TypeScript annotations
      2. Missing docstrings / JSDoc comments
      3. Blocking I/O inside sync functions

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
    Incrementally indexes a folder into the persistent local RAG knowledge base.

    Strategy:
    - First run on a branch → full scan of all tracked files.
    - Subsequent runs → uses `git diff` to find only added/modified/deleted files
      since the last indexed commit, and patches the index accordingly.
    - Files deleted from git are removed from the index.
    - Files that haven't changed are left untouched (fast).

    Args:
        directory_path: Absolute or relative path to the folder to index.
    """
    if not os.path.exists(directory_path):
        return f"Error: {directory_path} not found."

    project_root = _get_project_root(directory_path)
    git_info = _get_git_info(project_root)
    current_commit = git_info["commit"]
    collection_name = _get_collection_name(git_info)
    q_client = _get_qdrant_client(project_root)

    get_model()

    state = _load_index_state(project_root)
    last_indexed_commit = state.get(collection_name)

    existing_collections = [c.name for c in q_client.get_collections().collections]
    collection_exists = collection_name in existing_collections

    # ------------------------------------------------------------------ #
    # Decide: full index vs incremental patch                              #
    # ------------------------------------------------------------------ #
    if not collection_exists or not last_indexed_commit:
        mode = "full"
    elif last_indexed_commit == current_commit:
        return (
            f"✅ Index is already up-to-date.\n"
            f"Branch: {git_info['branch']}  Commit: {current_commit[:7]}\n"
            f"Collection: {collection_name}"
        )
    else:
        mode = "incremental"

    count_added = 0
    count_deleted = 0
    count_skipped_large = 0
    errors: list[str] = []

    async with _index_lock:
        if mode == "full":
            # ---------------------------------------------------------- #
            # Full index: walk the directory                               #
            # ---------------------------------------------------------- #
            for root, dirs, files in os.walk(directory_path):
                dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
                for file in files:
                    if not file.endswith(INDEXABLE_EXTS):
                        continue
                    file_path = os.path.join(root, file)
                    err = _index_file(q_client, collection_name, file_path)
                    if err:
                        if "exceeds" in err:
                            count_skipped_large += 1
                        else:
                            errors.append(err)
                    else:
                        count_added += 1

        else:
            # ---------------------------------------------------------- #
            # Incremental patch: only touch what git says changed          #
            # ---------------------------------------------------------- #
            modified_files, deleted_files = _get_changed_files(
                project_root, last_indexed_commit, current_commit
            )

            # Remove deleted files from the index
            for file_path in deleted_files:
                try:
                    _delete_existing_doc(q_client, collection_name, file_path)
                    count_deleted += 1
                except Exception as e:
                    errors.append(f"{file_path}: {e}")

            # Re-index modified/added files that live inside directory_path
            for file_path in modified_files:
                # Only index files within the requested directory
                if not file_path.startswith(os.path.abspath(directory_path)):
                    continue
                if not file_path.endswith(INDEXABLE_EXTS):
                    continue
                if not os.path.isfile(file_path):
                    continue
                err = _index_file(q_client, collection_name, file_path)
                if err:
                    if "exceeds" in err:
                        count_skipped_large += 1
                    else:
                        errors.append(err)
                else:
                    count_added += 1

    # Persist the new indexed commit
    state[collection_name] = current_commit
    _save_index_state(project_root, state)

    if mode == "full":
        parts = [
            f"✅ Full index complete — {count_added} files added to `{collection_name}`.\n"
            f"Branch: {git_info['branch']}  Commit: {current_commit[:7]}"
        ]
    else:
        parts = [
            f"⚡ Incremental update complete.\n"
            f"Branch: {git_info['branch']}\n"
            f"From: {last_indexed_commit[:7]} → {current_commit[:7]}\n"
            f"  {count_added} file(s) re-indexed,  {count_deleted} file(s) removed from index."
        ]

    if count_skipped_large:
        parts.append(
            f"⚠️ {count_skipped_large} file(s) skipped — exceeded {MAX_FILE_CHARS:,} char limit."
        )
    if errors:
        sample = "\n  ".join(errors[:5])
        parts.append(f"❌ {len(errors)} file(s) failed:\n  {sample}")
        if len(errors) > 5:
            parts.append(f"  … and {len(errors) - 5} more.")

    return "\n".join(parts)


@mcp.tool()
async def query_local_knowledge(
    query: str, path: str = ".", collection_name: str = None, limit: int = 3
):
    """
    Searches the local RAG knowledge base for code or documentation
    relevant to a query.

    Args:
        query: Natural-language description of what you're looking for.
        path: Path to resolve the project context. Defaults to current directory.
        collection_name: Optional explicit collection to query. Defaults to current branch.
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
            return (
                f"⚠️ Collection '{collection_name}' not found. "
                f"Run index_local_directory first, or pass a valid collection_name from list_available_indexes."
            )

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
    Recursively scans the project for TODO, FIXME, HACK, XXX, and NOTE comments.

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
    Produces a unified diff between two files.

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
    Deletes and recreates the local RAG collection for this project, wiping all
    indexed data and the saved commit state.  Use this when the vector schema is
    stale (e.g., after upgrading fastembed or qdrant-client) or to start fresh.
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

        # Wipe the state file so the next index is treated as a fresh full run
        state_path = _get_state_path(project_root)
        if os.path.exists(state_path):
            os.remove(state_path)

        _embed_model = None
        return f"✅ All {len(existing)} indexes wiped for project {os.path.basename(project_root)}."
    except Exception as e:
        return f"Error resetting index: {str(e)}"


@mcp.tool()
async def get_index_status(path: str = "."):
    """
    Checks the indexing status of the project at the given path.

    Reports:
    - Current branch and HEAD commit
    - Last indexed commit (if any)
    - How many commits behind the index is (if stale)
    """
    project_root = _get_project_root(path)
    git_info = _get_git_info(project_root)
    collection_name = _get_collection_name(git_info)
    current_commit = git_info["commit"]

    try:
        q_client = _get_qdrant_client(project_root)
        existing = [c.name for c in q_client.get_collections().collections]
        state = _load_index_state(project_root)
        last_indexed = state.get(collection_name)

        lines = [
            f"Branch:      {git_info['branch']}",
            f"HEAD commit: {current_commit[:7]}  ({git_info['date']})",
            f"Collection:  {collection_name}",
        ]

        if collection_name not in existing or not last_indexed:
            lines.append("Status:      ⚠️  Not indexed yet — run index_local_directory.")
        elif last_indexed == current_commit:
            lines.append("Status:      ✅ Up-to-date")
        else:
            # Count how many commits are between last_indexed and HEAD
            try:
                res = subprocess.run(
                    ["git", "rev-list", "--count", f"{last_indexed}..{current_commit}"],
                    cwd=project_root,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                behind = int(res.stdout.strip())
            except Exception:
                behind = "?"

            lines.append(
                f"Status:      ⚡ Stale — index is {behind} commit(s) behind HEAD "
                f"(last indexed: {last_indexed[:7]})\n"
                f"             Run index_local_directory to apply an incremental update."
            )

        return "\n".join(lines)
    except Exception as e:
        return f"Error checking index status: {str(e)}"


@mcp.tool()
async def list_available_indexes(path: str = "."):
    """
    Lists all available branch indexes stored for the given project,
    along with their last indexed commit.
    """
    project_root = _get_project_root(path)
    try:
        q_client = _get_qdrant_client(project_root)
        existing = [c.name for c in q_client.get_collections().collections]

        if not existing:
            return "No indexes found for this project."

        state = _load_index_state(project_root)
        lines = ["Available indexes:"]
        for name in existing:
            commit = state.get(name, "unknown")
            lines.append(
                f"  - {name}  (last indexed commit: {commit[:7] if len(commit) > 7 else commit})"
            )

        return "\n".join(lines)
    except Exception as e:
        return f"Error listing indexes: {str(e)}"


if __name__ == "__main__":
    mcp.run()
