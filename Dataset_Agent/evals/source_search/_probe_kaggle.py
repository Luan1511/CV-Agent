import asyncio, sys, json
from src.sources.http import client
from src.sources.kaggle import KaggleAdapter
from src.core.terms import resolve_terms
async def main():
    terms = resolve_terms({"classes": ["motorcycle"], "task_type": "object_detection"})
    k = KaggleAdapter()
    async with client() as http:
        for q in sys.argv[1:]:
            found = await k.search(http, q, "object_detection")
            for c in found[:6]:
                files, complete = await k._list_files(http, c.dataset_id)
                exts = {}
                for f in files:
                    e = f.rsplit(".",1)[-1].lower() if "." in f else "(none)"
                    exts[e] = exts.get(e,0)+1
                await k.inspect(http, c, terms, "object_detection")
                print(c.dataset_id, len(files), complete, dict(sorted(exts.items(), key=lambda x:-x[1])[:6]))
                print("   ", c.label_type, c.class_names[:12], c.class_map, c.status, c.reject_reason, {k2: (v if not isinstance(v, list) else len(v)) for k2, v in c.access.items()})
                print("   ", [f for f in files if f.endswith((".yaml",".yml",".json",".txt",".xml",".csv"))][:8])
asyncio.run(main())
