import sys
from app.crag.graph import build_graph

kb, q = sys.argv[1], sys.argv[2]
r = build_graph().invoke({"kb_id": kb, "question": q})

print("\nVERDICT:", r["verdict"])
print("\nANSWER:", r["answer"])
print("\nSOURCES:", *r["sources"], sep="\n  - ")