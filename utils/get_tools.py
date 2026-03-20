from langchain_mcp_adapters.client import MultiServerMCPClient
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# server_params = {
#     "web-search-server": {
#         "command": "C:\\Rushat\\Coffee Sessions\\Week-4\\LangGraph\\mcp_folder\\.venv\\Scripts\\uv.exe",
#         "args": ["tool", "run", "--from",
#                  "git+https://github.com/RushatPatil/tavily_wiki_websearch.git",
#                  "mcp-server"],
#         "transport": "stdio",
#         "env": {
#             "TAVILY_API_KEY": os.getenv("TAVILY_API_KEY"),
#             "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
#         }
#     }
# }

server_params = {
    "web-search-server": {
        "command": "C:\\Rushat\\Coffee Sessions\\Week-4\\LangGraph\\mcp_folder\\.venv\\Scripts\\uv.exe",
        "args": ["--directory", "C:\\Rushat\\Coffee Sessions\\Week-4\\LangGraph\\mcp_folder\\src", "run", "deployment.py"],
        "transport": "stdio"
    }
}

def get_mcp_client():
    return MultiServerMCPClient(server_params)