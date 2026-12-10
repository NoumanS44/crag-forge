import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()
client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

res = client.search("What is Corrective RAG (CRAG)?", max_results=3)
for r in res["results"]:
    print("-", r["title"])
    print("  ", r["url"])
    print("  ", r["content"][:150], "\n")
    