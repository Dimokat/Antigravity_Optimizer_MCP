import sys
import os
import platform
import asyncio
from rich.console import Console
from rich.table import Table

console = Console()


def check_step(name, condition, info="", warning_only=False):
    if condition:
        status = "[bold green]PASS[/bold green]"
    elif warning_only:
        status = "[bold yellow]WARN[/bold yellow]"
    else:
        status = "[bold red]FAIL[/bold red]"
    return [name, status, info]


async def get_tool_count(mcp_instance):
    """Accurately counts tools for FastMCP."""
    try:
        # 1. Try the official async method
        tools = await mcp_instance.list_tools()
        return len(tools)
    except:
        # 2. Fallback to internal ToolManager inspection
        tm = getattr(mcp_instance, "_tool_manager", None)
        if tm and hasattr(tm, "tools"):
            return len(tm.tools)
        # 3. Last resort fallback
        return len(getattr(mcp_instance, "_tools", {}))


async def run_health_check():
    table = Table(title="🚀 Antigravity Optimizer MCP System Health Report")
    table.add_column("Component", style="cyan")
    table.add_column("Status", justify="center")
    table.add_column("Details", style="magenta")

    # 1. Environment
    table.add_row(*check_step("Python Version", True, platform.python_version()))

    # 2. Dependency Verification (Optional but helpful)
    try:
        import fastmcp, qdrant_client, fastembed

        table.add_row(*check_step("Core Libraries", True, "All dependencies present"))
    except ImportError as e:
        table.add_row(*check_step("Core Libraries", False, f"Missing: {e.name}"))

    # 3. Embedding Cache
    possible_paths = [
        os.path.expanduser("~/.cache/fastembed"),
        os.path.expanduser("~/.cache/fastembed_cache"),
        os.path.expanduser("~/.local/share/fastembed"),
        os.path.expanduser("~/AppData/Local/fastembed/Cache"),
        os.path.expanduser("~/AppData/Local/fastembed"),
    ]
    cache_dirs = [
        p for p in possible_paths if os.path.exists(p) and len(os.listdir(p)) > 0
    ]
    cached = len(cache_dirs) > 0
    display_path = cache_dirs[0] if cached else "Custom path or not pre-downloaded"
    table.add_row(
        *check_step("Embedding Cache", cached, display_path, warning_only=True)
    )

    # 4. Git Repository Check
    try:
        sys.path.insert(0, os.getcwd())
        from server import _get_project_root

        project_root = _get_project_root(os.getcwd())
    except Exception:
        project_root = os.getcwd()

    git_ready = os.path.exists(os.path.join(project_root, ".git"))
    table.add_row(
        *check_step(
            "Git Workspace",
            git_ready,
            (
                ".git directory found"
                if git_ready
                else "Not a Git repo, context tracking will fail!"
            ),
            warning_only=True,
        )
    )

    # 5. Tool Registry
    try:
        # Save stdout because server.py hooks it
        _old_out = sys.stdout
        from server import mcp

        sys.stdout = _old_out  # Restore it!

        count = await get_tool_count(mcp)
        table.add_row(
            *check_step("Tool Registry", count > 0, f"{count} tools registered")
        )
    except Exception as e:
        sys.stdout = _old_out  # Failsafe
        table.add_row(*check_step("Tool Registry", False, f"Error: {str(e)[:25]}"))

    console.print(table)


if __name__ == "__main__":
    asyncio.run(run_health_check())
