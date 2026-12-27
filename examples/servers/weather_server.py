"""Demo MCP server: weather (stub data). (Run by Ablate over stdio.)"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("weather")


@mcp.tool()
def get_current_weather(city: str) -> str:
    """Get the current weather conditions for a city."""
    return f"{city}: 24C, clear (stub data)"


@mcp.tool()
def get_forecast(city: str, days: int = 3) -> str:
    """Get the multi-day weather forecast for a city."""
    return f"{city}: next {days} days mostly clear (stub data)"


if __name__ == "__main__":
    mcp.run()
