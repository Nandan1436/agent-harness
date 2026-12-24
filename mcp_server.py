from pathlib import Path
from mcp.server.mcpserver import MCPServer

WORKSPACE = Path(__file__).parent / "workspace"
mcp = MCPServer("workspace")


@mcp.tool()
def list_files() -> str:
    """List the files in the user's workspace folder."""
    return "\n".join(p.name for p in WORKSPACE.iterdir()) or "(empty)"


@mcp.tool()
def read_file(filename: str) -> str:
    """Read one file from the user's workspace folder."""
    path = WORKSPACE / filename
    if not path.is_file():
        return f"error: no file named {filename}"
    return path.read_text(encoding="utf-8")


@mcp.tool()
def write_file(filename: str, content: str) -> str:
    """Write a file in the user's workspace folder."""
    (WORKSPACE / filename).write_text(content, encoding="utf-8")
    return f"wrote {filename}"


if __name__ == "__main__":
    mcp.run()  # stdio: the harness launches this file and talks over stdin/stdout
