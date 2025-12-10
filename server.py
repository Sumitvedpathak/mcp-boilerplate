# server.py
from mcp.server.fastmcp import FastMCP

# Initialize the server with a name
mcp = FastMCP("MathServer")

# Define the first tool: Addition
@mcp.tool()
def add(a: int, b: int) -> int:
    """Adds two numbers."""
    return a + b

# Define the second tool: Subtraction
@mcp.tool()
def subtract(a: int, b: int) -> int:
    """Subtracts b from a."""
    return a - b

if __name__ == "__main__":
    # Run as an SSE (Server-Sent Events) web service on port 8000
    print("Starting MCP Server on http://localhost:8000/sse")
    mcp.run(transport="sse")