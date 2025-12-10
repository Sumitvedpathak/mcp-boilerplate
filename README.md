# MCP Boilerplate - Weather Server with LLM Clients

This project demonstrates a Model Context Protocol (MCP) server implementation with weather tools, along with two different LLM client implementations: one using Anthropic's Claude API and another using Ollama with local models.

## Project Structure

- `weather-server.py` - MCP server providing weather tools (alerts and forecasts)
- `weather-claude-client.py` - Client using Anthropic Claude API
- `weather-ollama-client.py` - Client using Ollama with local models
- `server.py` - Simple math server example
- `main.py` - LangChain integration example

## Features

### Weather Server Tools

1. **get_alerts** - Get weather alerts for a US state
   - Parameters: `state` (two-letter state code, e.g., "CA", "NY")
   
2. **get_forecast** - Get weather forecast for a location
   - Parameters: `latitude` (float), `longitude` (float)

## Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager (recommended) or pip
- For Claude client: Anthropic API key
- For Ollama client: [Ollama](https://ollama.ai/) installed with a compatible model

## Installation

1. Clone the repository
2. Install dependencies:

```bash
uv sync
```

Or with pip:

```bash
pip install -r requirements.txt
```

## Environment Setup

Create a `.env` file in the project root:

```env
# For Claude client
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# For Ollama client (optional - defaults to qwen2.5:7b)
OLLAMA_MODEL=qwen2.5:7b
```

## Usage

### 1. Claude Client (Anthropic)

The Claude client uses Anthropic's Claude API with native tool calling support.

**Setup:**
1. Set `ANTHROPIC_API_KEY` in your `.env` file
2. Ensure the weather server is accessible

**Run:**
```bash
uv run weather-claude-client.py weather-server.py
```

**Features:**
- Native tool calling support via Anthropic API
- Automatic tool detection and execution
- Multi-turn conversations with tool results

### 2. Ollama Client (Local Models)

The Ollama client uses local models via Ollama, with prompt-based tool calling for models that support it.

**Setup:**
1. Install [Ollama](https://ollama.ai/)
2. Pull a compatible model (see Model Recommendations below)
3. Optionally set `OLLAMA_MODEL` in your `.env` file

**Run:**
```bash
# Using default model from .env or qwen2.5:7b
uv run weather-ollama-client.py weather-server.py

# Or specify a model directly
uv run weather-ollama-client.py weather-server.py qwen2.5:7b
```

**Features:**
- Works with local models (no API costs)
- Robust parsing for incomplete/malformed tool calls
- Supports multiple tool call formats
- Debug output for troubleshooting

## Model Recommendations

For the Ollama client, use models that support tool calling. Recommended models:

### Recommended (Best Tool Calling Support):
- **qwen2.5:7b** - Excellent tool calling support, good balance of performance and capability
- **qwen2.5:14b** - Better performance, larger model
- **llama3.2** - Good tool calling support
- **mistral** - Strong structured output capabilities

### Minimum Requirements:
- Models with at least 7B parameters are recommended for reliable tool calling
- Models with 1.5B parameters (like qwen2.5:1.5b) may work but can struggle with structured outputs

**Pull a model:**
```bash
ollama pull qwen2.5:7b
```

## Example Queries

Once the client is running, you can ask questions like:

- "What's the weather in Chicago?"
- "Get weather alerts for California"
- "Show me the forecast for New York"
- "What are the weather alerts in Texas?"

## How It Works

### MCP Server (weather-server.py)
- Uses FastMCP to create an MCP server
- Exposes weather tools via stdio transport
- Connects to National Weather Service API

### Claude Client (weather-claude-client.py)
- Connects to MCP server via stdio
- Uses Anthropic's native tool calling API
- Automatically handles tool execution and result integration

### Ollama Client (weather-ollama-client.py)
- Connects to MCP server via stdio
- Uses prompt-based tool calling (since Ollama doesn't have native tool calling)
- Parses LLM responses to extract tool calls
- Handles incomplete/malformed XML tags robustly
- Matches tool arguments to tool schemas automatically

## Troubleshooting

### Ollama Client Issues

**Problem: Tool calls not being parsed**
- Ensure you're using a model with 7B+ parameters
- Check the debug output to see what the model is generating
- Try a different model (qwen2.5:7b is recommended)

**Problem: Model not found**
- Make sure Ollama is installed and running
- Pull the model: `ollama pull qwen2.5:7b`
- Check model name spelling

**Problem: Incomplete tool calls**
- The parser handles incomplete tags, but if issues persist, try:
  - Lowering temperature in the code (already set to 0.3)
  - Using a larger model
  - Improving the prompt (already includes examples)

### Claude Client Issues

**Problem: API key error**
- Ensure `ANTHROPIC_API_KEY` is set in `.env`
- Check that the API key is valid and has credits

**Problem: Connection issues**
- Ensure the weather server script path is correct
- Check that Python can execute the server script

## Dependencies

- `mcp>=1.23.3` - Model Context Protocol SDK
- `anthropic>=0.75.0` - Anthropic Claude API client
- `ollama>=0.6.1` - Ollama Python client
- `httpx` - HTTP client for weather API
- `python-dotenv` - Environment variable management

## License

This is a boilerplate/template project. Use as needed.

## Contributing

Feel free to extend this boilerplate with additional tools, clients, or improvements!

