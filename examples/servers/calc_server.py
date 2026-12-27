"""Demo MCP server: calculator. (Run by Ablate over stdio.)"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("calc")


@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers and return the sum."""
    return a + b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers and return the product."""
    return a * b


@mcp.tool()
def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a length between metres, kilometres and miles."""
    to_m = {"m": 1.0, "km": 1000.0, "mi": 1609.344}
    if from_unit not in to_m or to_unit not in to_m:
        return "unsupported unit"
    return f"{value * to_m[from_unit] / to_m[to_unit]:.4f} {to_unit}"


if __name__ == "__main__":
    mcp.run()
