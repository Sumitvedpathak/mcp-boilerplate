import asyncio
import os
from dotenv import load_dotenv
# Standard LangChain imports
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, create_model

# MCP imports
from mcp import ClientSession
from mcp.client.sse import sse_client

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

async def run_langchain_client():
    # 1. Connect to the MCP Server
    async with sse_client("http://localhost:8000/sse") as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            
            # Initialize connection
            await session.initialize()
            mcp_tools_list = await session.list_tools()
            
            # 2. Create the "Bridge": Convert MCP Tools to LangChain Tools
            langchain_tools = []

            for mcp_tool in mcp_tools_list.tools:
                # Convert MCP inputSchema to Pydantic model for LangChain
                args_schema = None
                tool_name = mcp_tool.name  # Capture for closure
                
                if mcp_tool.inputSchema and "properties" in mcp_tool.inputSchema:
                    # Create a dynamic Pydantic model from the inputSchema
                    fields = {}
                    for prop_name, prop_info in mcp_tool.inputSchema.get("properties", {}).items():
                        prop_type = prop_info.get("type", "string")
                        # Map JSON schema types to Python types
                        if prop_type == "integer":
                            field_type = int
                        elif prop_type == "number":
                            field_type = float
                        elif prop_type == "boolean":
                            field_type = bool
                        else:
                            field_type = str
                        
                        # Check if field is required
                        required = prop_name in mcp_tool.inputSchema.get("required", [])
                        if required:
                            fields[prop_name] = (field_type, ...)
                        else:
                            fields[prop_name] = (field_type | None, None)
                    
                    if fields:
                        args_schema = create_model(f"{tool_name}Arguments", **fields)
                        field_names = list(args_schema.model_fields.keys())  # Capture for closure
                    else:
                        field_names = []
                else:
                    field_names = []
                
                # We define a dynamic async function that calls the specific MCP tool
                async def dynamic_tool_func(*args, __tool_name=tool_name, __field_names=field_names, **kwargs):
                    # Handle case where LLM passes args as {'args': [val1, val2]}
                    if 'args' in kwargs and isinstance(kwargs['args'], list):
                        # Convert positional args to named args based on schema
                        if __field_names:
                            kwargs = {__field_names[i]: kwargs['args'][i] for i in range(min(len(kwargs['args']), len(__field_names)))}
                        else:
                            # Fallback: try to map to common parameter names
                            if len(kwargs['args']) >= 2:
                                kwargs = {'a': kwargs['args'][0], 'b': kwargs['args'][1]}
                        kwargs.pop('args', None)
                    
                    # Call the remote MCP server
                    result = await session.call_tool(__tool_name, arguments=kwargs)
                    return result.content[0].text

                # Wrap it as a LangChain StructuredTool
                # We use the schema provided by the MCP server to tell the LLM what arguments to use
                tool = StructuredTool.from_function(
                    func=None, # We only provide a coroutine for async
                    coroutine=dynamic_tool_func,
                    name=tool_name,
                    description=mcp_tool.description,
                    args_schema=args_schema
                )
                langchain_tools.append(tool)

            print(f"Loaded {len(langchain_tools)} tools from MCP Server: {[t.name for t in langchain_tools]}")

            # 3. Initialize LLM (OpenAI) and bind tools
            llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=OPENAI_API_KEY)
            llm_with_tools = llm.bind_tools(langchain_tools)

            # 4. Invoke the Chain
            query = "I have 5 apples and I find 2 more. Then I eat 3. How many do I have?"
            print(f"\nQuery: {query}")
            
            messages = [HumanMessage(content=query)]
            ai_msg = await llm_with_tools.ainvoke(messages)
            
            messages.append(ai_msg)

            # If the LLM wants to call tools, execute them
            for tool_call in ai_msg.tool_calls:
                print(f" >> LLM invoking tool: {tool_call['name']} with args {tool_call['args']}")
                
                # Find the matching tool in our list
                selected_tool = next(t for t in langchain_tools if t.name == tool_call['name'])
                
                # Handle argument format - convert {'args': [val1, val2]} to proper kwargs if needed
                tool_args = tool_call['args']
                if isinstance(tool_args, dict) and 'args' in tool_args and isinstance(tool_args['args'], list):
                    # Find the tool's schema to map args correctly
                    mcp_tool = next(t for t in mcp_tools_list.tools if t.name == tool_call['name'])
                    if mcp_tool.inputSchema and "properties" in mcp_tool.inputSchema:
                        field_names = list(mcp_tool.inputSchema.get("properties", {}).keys())
                        tool_args = {field_names[i]: tool_args['args'][i] for i in range(min(len(tool_args['args']), len(field_names)))}
                    else:
                        # Fallback
                        if len(tool_args['args']) >= 2:
                            tool_args = {'a': tool_args['args'][0], 'b': tool_args['args'][1]}
                
                # Run the tool (calls the MCP server under the hood)
                tool_output = await selected_tool.coroutine(**tool_args)
                print(f" >> Tool Output: {tool_output}")
                
                # (Optional) Feed result back to LLM for final answer...
                # For this bare minimum, we just print the calculation steps.

if __name__ == "__main__":
    asyncio.run(run_langchain_client())