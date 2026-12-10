import sys
from pathlib import Path
from app.ingestion.pipeline import ingest_file

kb_id = sys.argv[1]
folder = Path(sys.argv[2])

for f in sorted(folder.iterdir()):
    if f.suffix.lower() in {".pdf", ".docx", ".txt", ".md"}:
        n = ingest_file(kb_id, str(f))
        print(f"✅ {f.name}: {n} chunks")
        