import json
import pathlib
import re

root = pathlib.Path(__file__).resolve().parent.parent
config = json.loads((root / "subjects.json").read_text(encoding="utf-8"))["subjects"]

subjects = []
legacy = []

for sub in config:
    folder = root / sub["dir"]
    entries = []
    for path in folder.glob("*.py"):
        m = re.search(r"(\d+)\.py$", path.name)
        if not m:
            continue
        text = path.read_text(encoding="utf-8")
        first = text.splitlines()[0] if text else ""
        t = re.match(r"#\s*[A-Za-z]+\s*(\d+)\s*:\s*(.+)", first)
        title = t.group(2).strip() if t else path.stem
        entries.append({
            "n": int(m.group(1)),
            "title": title,
            "file": sub.get("prefix", "") + path.name,
            "url": "/" + sub["dir"].strip("/") + "/" + path.name,
            "lines": len(text.splitlines()),
        })
    entries.sort(key=lambda x: x["n"])
    subjects.append({"id": sub["id"], "name": sub["name"], "labs": entries})
    if sub["id"] == "faiml":
        legacy = [{"n": e["n"], "title": e["title"], "file": e["file"], "lines": e["lines"]} for e in entries]

(root / "index.json").write_text(json.dumps({"subjects": subjects}, indent=2) + "\n", encoding="utf-8")
(root / "labs.json").write_text(json.dumps({"labs": legacy}, indent=2) + "\n", encoding="utf-8")

for s in subjects:
    print("%s: %d lab(s)" % (s["id"], len(s["labs"])))
    for e in s["labs"]:
        print("  %d: %s (%s)" % (e["n"], e["title"], e["file"]))
