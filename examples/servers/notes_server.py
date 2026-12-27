"""Demo MCP server: notes. (Run by Ablate over stdio.)"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("notes")
_NOTES: list[str] = []


@mcp.tool()
def add_note(text: str) -> str:
    """Save a short note or to-do item for the user."""
    _NOTES.append(text)
    return f"saved note #{len(_NOTES)}"


@mcp.tool()
def list_notes() -> str:
    """Notes."""  # deliberately vague, for the demo
    return "\n".join(f"{i + 1}. {n}" for i, n in enumerate(_NOTES)) or "(no notes)"


@mcp.tool()
def search_notes(query: str) -> str:
    """Find previously saved notes that contain a keyword."""
    hits = [n for n in _NOTES if query.lower() in n.lower()]
    return "\n".join(hits) or "(no matches)"


if __name__ == "__main__":
    mcp.run()
