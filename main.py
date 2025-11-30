import asyncio
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import ToolMessage

SERVERS = {
    "expense-tracker":{
        "transport":"stdio",
        "command":"/usr/bin/uv",
        "args":[
            "run",
            "fastmcp",
            "run",
            "/home/meharaz/Documents/Projects/mcp/expense-tracking-mcp-server/main.py"
        ]
    }
}

llm_model = HuggingFaceEndpoint(
    repo_id = "Qwen/Qwen3-8B",
    task = "text-generation"
)

model = ChatHuggingFace(llm=llm_model)

async def main():
    client = MultiServerMCPClient(SERVERS)
    tools= await client.get_tools()

    tool_list = {}
    for tool in tools:
        tool_list[tool.name] = tool

    model_with_tools = model.bind_tools(tools)

    print(tool_list)
    print("Hello from mcp-demo-client!")

    prompt= "Add 500 tk expense for food at 12 Nov, 2025. Let me know if you can add successfully."
    
    response = await model_with_tools.ainvoke(prompt)

    tool_name = response.tool_calls[0]["name"]
    tool_args = response.tool_calls[0]["args"]
    tool_id = response.tool_calls[0]["id"]   

    tool_ans = await tool_list[tool_name].ainvoke(tool_args)

    tool_msg = ToolMessage(tool_ans, tool_call_id = tool_id)

    final_ans = await model_with_tools.ainvoke([prompt, response, tool_msg])

    print(tool_msg)

    print(f"Tool_ans: {tool_ans}")
    print(f" tool_args: {tool_args}\n",
          f"tool_name: {tool_name}\n",
          f"tool_id: {tool_id}"
          )

    print(final_ans)


if __name__ == "__main__":
    asyncio.run(main())
