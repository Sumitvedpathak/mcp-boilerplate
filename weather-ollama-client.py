import asyncio
from typing import Optional
from contextlib import AsyncExitStack
import os
import json
import re

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import ollama
from dotenv import load_dotenv

load_dotenv()  # load environment variables from .env
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")  # Default to llama3.2 if not set

class MCPClient:
    def __init__(self, model: str = None):
        # Initialize session and client objects
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.model = model or OLLAMA_MODEL
    # methods will go here

    async def connect_to_server(self, server_script_path: str):
        """Connect to an MCP server

        Args:
            server_script_path: Path to the server script (.py or .js)
        """
        is_python = server_script_path.endswith('.py')
        is_js = server_script_path.endswith('.js')
        if not (is_python or is_js):
            raise ValueError("Server script must be a .py or .js file")

        command = "python" if is_python else "node"
        server_params = StdioServerParameters(
            command=command,
            args=[server_script_path],
            env=None
        )

        stdio_transport = await self.exit_stack.enter_async_context(stdio_client(server_params))
        self.stdio, self.write = stdio_transport
        self.session = await self.exit_stack.enter_async_context(ClientSession(self.stdio, self.write))

        await self.session.initialize()

        # List available tools
        response = await self.session.list_tools()
        tools = response.tools
        print("\nConnected to server with tools:", [tool.name for tool in tools])

    def _format_tools_for_prompt(self, tools: list) -> str:
        """Format tools into a prompt-friendly string"""
        tool_descriptions = []
        for tool in tools:
            schema = tool.get("input_schema", {})
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            
            params = []
            for param_name, param_info in properties.items():
                param_type = param_info.get("type", "string")
                param_desc = param_info.get("description", "")
                is_required = param_name in required
                req_marker = " (required)" if is_required else " (optional)"
                params.append(f"  - {param_name} ({param_type}): {param_desc}{req_marker}")
            
            params_str = "\n".join(params) if params else "  (no parameters)"
            tool_descriptions.append(
                f"Tool: {tool['name']}\n"
                f"Description: {tool['description']}\n"
                f"Parameters:\n{params_str}\n"
            )
        
        return "\n".join(tool_descriptions)

    def _parse_tool_call(self, text: str, available_tools: list) -> Optional[dict]:
        """Parse tool call from LLM response. Looks for patterns like:
        <tool_call>tool_name</tool_call>
        <tool_args>{"param": "value"}</tool_args>
        or JSON format
        Also handles incomplete/malformed tags
        """
        tool_names = [tool["name"] for tool in available_tools]
        tool_dict = {tool["name"]: tool for tool in available_tools}
        
        # Try to find tool call in XML-like tags (both tags present and complete)
        tool_call_match = re.search(r'<tool_call>(.*?)</tool_call>', text, re.DOTALL | re.IGNORECASE)
        tool_args_match = re.search(r'<tool_args>(.*?)</tool_args>', text, re.DOTALL | re.IGNORECASE)
        
        if tool_call_match and tool_args_match:
            tool_name = tool_call_match.group(1).strip()
            args_str = tool_args_match.group(1).strip()
            if tool_name in tool_names:
                try:
                    args = json.loads(args_str)
                    return {"name": tool_name, "args": args}
                except json.JSONDecodeError:
                    pass
        
        # Handle incomplete/malformed XML tags - look for opening tag without closing
        # Pattern: <tool_call>tool_name (may be followed by newline, space, or end of text)
        incomplete_tool_call = re.search(r'<tool_call>\s*([^\s<]+)', text, re.IGNORECASE)
        if incomplete_tool_call:
            potential_tool_name = incomplete_tool_call.group(1).strip()
            # Check if it's a valid tool name
            if potential_tool_name in tool_names:
                # Try to find tool_args nearby (could be on same line or next few lines)
                # Look for tool_args within 500 characters after the tool_call
                start_pos = incomplete_tool_call.end()
                nearby_text = text[start_pos:start_pos + 500]
                
                # Try to find complete tool_args tag
                args_match = re.search(r'<tool_args>(.*?)</tool_args>', nearby_text, re.DOTALL | re.IGNORECASE)
                if args_match:
                    args_str = args_match.group(1).strip()
                    try:
                        args = json.loads(args_str)
                        return {"name": potential_tool_name, "args": args}
                    except json.JSONDecodeError:
                        pass
                
                # Try to find incomplete tool_args tag
                incomplete_args = re.search(r'<tool_args>\s*(\{.*)', nearby_text, re.DOTALL | re.IGNORECASE)
                if incomplete_args:
                    # Try to extract JSON even if tag is incomplete
                    json_candidate = incomplete_args.group(1).strip()
                    # Try to find a complete JSON object
                    json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', json_candidate)
                    if json_match:
                        try:
                            args = json.loads(json_match.group(0))
                            return {"name": potential_tool_name, "args": args}
                        except json.JSONDecodeError:
                            pass
                
                # If no tool_args tag found, search for any JSON object that might be arguments
                # Look for JSON objects in the nearby text
                json_objects = re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', nearby_text)
                for json_str in json_objects:
                    try:
                        args = json.loads(json_str)
                        if isinstance(args, dict) and args:
                            # Check if args match this tool's schema
                            tool_info = tool_dict[potential_tool_name]
                            schema = tool_info.get("input_schema", {})
                            properties = schema.get("properties", {})
                            required = schema.get("required", [])
                            
                            provided_keys = set(args.keys())
                            tool_params = set(properties.keys())
                            required_params = set(required)
                            
                            # Check if all provided args are valid for this tool
                            if (provided_keys.issubset(tool_params) and 
                                required_params.issubset(provided_keys)):
                                return {"name": potential_tool_name, "args": args}
                    except json.JSONDecodeError:
                        continue
        
        # If only tool_args is present, try to infer tool from arguments
        if tool_args_match and not tool_call_match:
            args_str = tool_args_match.group(1).strip()
            try:
                args = json.loads(args_str)
                # Try to match arguments to the right tool based on parameter names
                best_match = None
                best_score = 0
                
                for tool_name, tool_info in tool_dict.items():
                    schema = tool_info.get("input_schema", {})
                    properties = schema.get("properties", {})
                    required = schema.get("required", [])
                    
                    # Calculate match score
                    provided_keys = set(args.keys())
                    tool_params = set(properties.keys())
                    required_params = set(required)
                    
                    # Check if all provided args are valid for this tool
                    if not provided_keys.issubset(tool_params):
                        continue
                    
                    # Check if all required params are present
                    if not required_params.issubset(provided_keys):
                        continue
                    
                    # Score: more matching params = better match
                    score = len(provided_keys.intersection(tool_params))
                    if score > best_score:
                        best_score = score
                        best_match = {"name": tool_name, "args": args}
                
                if best_match:
                    return best_match
            except json.JSONDecodeError as e:
                print(f"Failed to parse tool_args JSON: {e}")
                pass
        
        # Try to find JSON object with tool name and arguments
        json_match = re.search(r'\{[^{}]*"tool"[^{}]*"name"[^{}]*\}', text)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                if "tool" in parsed and "name" in parsed["tool"]:
                    tool_name = parsed["tool"]["name"]
                    args = parsed.get("args", parsed.get("arguments", {}))
                    if tool_name in tool_names:
                        return {"name": tool_name, "args": args}
            except (json.JSONDecodeError, KeyError):
                pass
        
        # Try to find tool name directly in text followed by arguments
        for tool_name in tool_names:
            pattern = rf'\b{tool_name}\s*\([^)]*\)|\b{tool_name}\s*{{[^}}]*}}'
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                # Try to extract arguments
                args_match = re.search(r'\{[^}]*\}', match.group(0))
                if args_match:
                    try:
                        args = json.loads(args_match.group(0))
                        return {"name": tool_name, "args": args}
                    except json.JSONDecodeError:
                        pass
        
        # Last resort: try to find any JSON object and match it to a tool
        # Use a more robust regex to find JSON objects
        json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        json_objects = re.findall(json_pattern, text)
        for json_str in json_objects:
            try:
                args = json.loads(json_str)
                if isinstance(args, dict) and args:
                    # Try to match to a tool based on parameter names
                    best_match = None
                    best_score = 0
                    
                    for tool_name, tool_info in tool_dict.items():
                        schema = tool_info.get("input_schema", {})
                        properties = schema.get("properties", {})
                        required = schema.get("required", [])
                        
                        provided_keys = set(args.keys())
                        tool_params = set(properties.keys())
                        required_params = set(required)
                        
                        # Check if all provided args are valid for this tool
                        if not provided_keys.issubset(tool_params):
                            continue
                        
                        # Check if all required params are present
                        if not required_params.issubset(provided_keys):
                            continue
                        
                        score = len(provided_keys.intersection(tool_params))
                        if score > best_score:
                            best_score = score
                            best_match = {"name": tool_name, "args": args}
                    
                    if best_match:
                        return best_match
            except json.JSONDecodeError:
                continue
        
        return None

    async def process_query(self, query: str) -> str:
        """Process a query using Ollama and available tools"""
        # Get available tools from MCP server
        response = await self.session.list_tools()
        available_tools = [{
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.inputSchema
        } for tool in response.tools]

        # Create system prompt with tool information
        tools_prompt = self._format_tools_for_prompt(available_tools)
        system_prompt = f"""You are a helpful assistant with access to the following tools:

            {tools_prompt}

            IMPORTANT: When you need to use a tool, you MUST respond with BOTH tags on separate lines:
            <tool_call>tool_name</tool_call>
            <tool_args>{{"param1": "value1", "param2": "value2"}}</tool_args>

            Example for getting weather alerts in Illinois:
            <tool_call>get_alerts</tool_call>
            <tool_args>{{"state": "IL"}}</tool_args>

            Example for getting forecast for Chicago (latitude 41.8781, longitude -87.6298):
            <tool_call>get_forecast</tool_call>
            <tool_args>{{"latitude": 41.8781, "longitude": -87.6298}}</tool_args>
            
            Common city coordinates:
            - Chicago: latitude 41.8781, longitude -87.6298
            - New York: latitude 40.7128, longitude -74.0060
            - Los Angeles: latitude 34.0522, longitude -118.2437
            - San Francisco: latitude 37.7749, longitude -122.4194
            - Boston: latitude 42.3601, longitude -71.0589
            - Seattle: latitude 47.6062, longitude -122.3321

            After the tool is called, you will receive the result. Use that information to answer the user's question.

            If you don't need to use a tool, just respond normally with your answer."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ]

        final_text = []
        max_iterations = 5  # Prevent infinite loops
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            print(f"Iteration {iteration}\n")
            # Call Ollama
            response = ollama.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": 0.7,
                    "num_predict": 1000
                }
            )

            assistant_message = response["message"]["content"]
            print(f"\n{iteration}-Response (first 500 chars): {assistant_message[:500]}...")
            if len(assistant_message) > 500:
                print(f"Full response length: {len(assistant_message)} characters")
            
            # Debug: Show if we found tool tags
            has_tool_call_tag = "<tool_call>" in assistant_message or "<tool_call" in assistant_message.lower()
            has_tool_args_tag = "<tool_args>" in assistant_message or "<tool_args" in assistant_message.lower()
            if has_tool_call_tag or has_tool_args_tag:
                print(f"Debug: Found tool tags - tool_call: {has_tool_call_tag}, tool_args: {has_tool_args_tag}")

            # Check if the response contains a tool call
            tool_call = self._parse_tool_call(assistant_message, available_tools)
            
            if tool_call:
                print(f"✓ Parsed tool call: {tool_call}")
            else:
                print("✗ No tool call detected in response")
                # Show what we found for debugging
                if has_tool_call_tag or has_tool_args_tag:
                    print("  (Found tool tags but couldn't parse - showing relevant section)")
                    # Extract section with tool tags for debugging
                    tool_section = re.search(r'.{0,200}<tool_[^>]*>.*', assistant_message, re.DOTALL | re.IGNORECASE)
                    if tool_section:
                        print(f"  Relevant section: {tool_section.group(0)[:300]}...")

            if tool_call:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                
                final_text.append(f"[Calling tool {tool_name} with args {tool_args}]")
                
                # Execute tool call
                try:
                    result = await self.session.call_tool(tool_name, tool_args)
                    tool_result_text = result.content[0].text if result.content else str(result)
                    final_text.append(f"Tool result: {tool_result_text}")
                    
                    # Add assistant message and tool result to conversation
                    messages.append({
                        "role": "assistant",
                        "content": assistant_message
                    })
                    messages.append({
                        "role": "user",
                        "content": f"Tool {tool_name} returned: {tool_result_text}. Use this information to answer my original question."
                    })
                except Exception as e:
                    error_msg = f"Error calling tool {tool_name}: {str(e)}"
                    final_text.append(error_msg)
                    messages.append({
                        "role": "assistant",
                        "content": assistant_message
                    })
                    messages.append({
                        "role": "user",
                        "content": error_msg
                    })
            else:
                # No tool call, just return the response
                print(f"No tool call detected in response")
                final_text.append(assistant_message)
                break

        return "\n".join(final_text)

    async def chat_loop(self):
        """Run an interactive chat loop"""
        print("\nMCP Client Started!")
        print("Type your queries or 'quit' to exit.")

        while True:
            try:
                query = input("\nQuery: ").strip()

                if query.lower() == 'quit':
                    break

                response = await self.process_query(query)
                print("\n" + response)

            except Exception as e:
                print(f"\nError: {str(e)}")

    async def cleanup(self):
        """Clean up resources"""
        await self.exit_stack.aclose()

async def main():
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python weather-ollama-client.py <path_to_server_script> [ollama_model]")
        print("Example: python weather-ollama-client.py weather-server.py llama3.2")
        sys.exit(1)

    model = sys.argv[2] if len(sys.argv) > 2 else None
    client = MCPClient(model=model)
    try:
        await client.connect_to_server(sys.argv[1])
        await client.chat_loop()
    finally:
        await client.cleanup()

if __name__ == "__main__":
    asyncio.run(main())