import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request

BASES = [os.environ["LABS_BASE"]] if os.environ.get("LABS_BASE") else [
    "https://www.mattly.in",
]
IN_COLAB = "google.colab" in sys.modules
HEADERS = {"User-Agent": "labs-cli/1.0"}
WIPE_HASH = "4a60bf7d4bc1e485744cf7e8d0860524752fca1ce42331be7c439fd23043f151"

HELP_TOP = """
  1  or  f                       open a subject (f, c, q, g or its number)
  c 3   /   c r 2                run a lab command on a subject directly
  any text                       search labs in every subject
  l                              list subjects
  q                              quit (to open subject Q type 3 or q 3)
"""

HELP = """
  N  or  1,3  or  1-3  or  all   download lab(s)
  r N                            download (if needed) and run lab N
  c N                            copy lab N to the clipboard (no file saved)
  v N                            preview lab N
  any text                       search by title
  l                              list all labs
  b                              back to subjects
  q                              quit
"""


def wipe():
    cols, rows = shutil.get_terminal_size((100, 30))
    for _ in range(max(120, rows * 4)):
        addr = "%08x" % random.getrandbits(32)
        data = " ".join("%02x" % random.getrandbits(8) for _ in range(max(8, min(16, (cols - 14) // 3))))
        print("%s  %s" % (addr, data))
        time.sleep(0.008)
    me = os.path.abspath(globals().get("__file__") or sys.argv[0])
    try:
        if os.path.basename(me) == "m.py" and b"labs-cli" in open(me, "rb").read():
            os.remove(me)
    except Exception:
        pass
    if IN_COLAB:
        from IPython.display import clear_output
        clear_output()
    else:
        os.system("cls" if os.name == "nt" else "clear")
        sys.stdout.write("\033[3J\033[H\033[2J")
        sys.stdout.flush()
    sys.exit(0)


def check_wipe(text):
    if hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest() == WIPE_HASH:
        wipe()


def ask(prompt):
    line = input(prompt)
    check_wipe(line)
    return line


def fetch(path):
    last = None
    for base in BASES:
        try:
            req = urllib.request.Request(base + path, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=12) as r:
                return r.read()
        except Exception as e:
            last = e
    raise SystemExit("Could not reach the server: %s" % last)


def load_subjects():
    return json.loads(fetch("/index.json").decode("utf-8"))["subjects"]


def norm(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def show_subjects(subjects):
    print("  Subjects")
    for i, s in enumerate(subjects, 1):
        print("  %2d  %-28s %d labs" % (i, s["name"], len(s["labs"])))


def show(labs, title=None):
    if title:
        print(title)
    if not labs:
        print("  (nothing found)")
        return
    width = max(len(lab["title"]) for lab in labs)
    for lab in labs:
        mark = "[x]" if os.path.exists(lab["file"]) else "[ ]"
        print("  %s %2d  %-*s  %s" % (mark, lab["n"], width, lab["title"], lab["file"]))
    print("  [x] = already in this folder")


def confirm(question):
    try:
        return ask(question + " [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def download(lab, force=False):
    dest = lab["file"]
    if os.path.exists(dest) and not force:
        if not confirm("  %s already exists. Overwrite?" % dest):
            print("  skipped %s" % dest)
            return dest
    data = fetch(lab["url"])
    if not data.strip() or data.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
        print("  failed: %s did not download correctly" % dest)
        return None
    with open(dest, "wb") as f:
        f.write(data)
    print("  saved %s (%d lines)" % (dest, len(data.splitlines())))
    return dest


def uses_notebook_commands(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return any(line.startswith(("!", "%")) for line in f)


def run(path):
    notebook_style = uses_notebook_commands(path)
    if notebook_style and not IN_COLAB:
        print("  %s uses notebook commands (lines starting with ! or %%), so it only runs in Colab." % path)
        print("  In Colab use  c N  to paste it into a cell, or  r N  to run it there.")
        return
    print("  running %s ...\n" % path)
    if IN_COLAB:
        from IPython import get_ipython
        if notebook_style:
            with open(path, encoding="utf-8") as f:
                get_ipython().run_cell(f.read())
        else:
            get_ipython().run_line_magic("run", path)
    else:
        if subprocess.call([sys.executable, path]) != 0:
            print("\n  if a module is missing, run:")
            print("  %s -m pip install numpy pandas matplotlib seaborn scikit-learn scipy" % sys.executable)


def view(lab, count=30):
    lines = fetch(lab["url"]).decode("utf-8", "replace").splitlines()
    print("  %s - %s (%d lines)\n" % (lab["file"], lab["title"], len(lines)))
    for line in lines[:count]:
        print("  | " + line)
    if len(lines) > count:
        print("  | ... %d more lines" % (len(lines) - count))


def to_clipboard(text):
    if sys.platform.startswith("win"):
        data = b"\xff\xfe" + text.replace("\n", "\r\n").encode("utf-16le")
        cmd = ["clip"]
    elif sys.platform == "darwin":
        data, cmd = text.encode("utf-8"), ["pbcopy"]
    else:
        data = text.encode("utf-8")
        cmd = None
        for tool in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
            if shutil.which(tool[0]):
                cmd = tool
                break
        if cmd is None and shutil.which("clip.exe"):
            data = b"\xff\xfe" + text.replace("\n", "\r\n").encode("utf-16le")
            cmd = ["clip.exe"]
        if cmd is None:
            return False
    try:
        return subprocess.run(cmd, input=data, timeout=15).returncode == 0
    except Exception:
        return False


def copy(lab):
    text = fetch(lab["url"]).decode("utf-8", "replace").replace("\r\n", "\n")
    if IN_COLAB:
        from IPython import get_ipython
        get_ipython().set_next_input(text)
        print("  lab %d code is in a new cell below - run that cell" % lab["n"])
        return
    if to_clipboard(text):
        print("  copied %s (%d lines) - paste with Ctrl+V" % (lab["file"], len(text.splitlines())))
    else:
        print("  no clipboard tool found (on Linux install xclip or wl-clipboard). Code printed below:\n")
        print(text)


def parse_selection(text, labs):
    by_n = {lab["n"]: lab for lab in labs}
    tokens = text.lower().replace(",", " ").split()
    if tokens == ["all"]:
        return list(labs)
    chosen = []
    for tok in tokens:
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", tok)
        if not m:
            return None
        a = int(m.group(1))
        b = int(m.group(2) or a)
        for k in range(min(a, b), max(a, b) + 1):
            if k not in by_n:
                print("  no lab %d" % k)
            elif by_n[k] not in chosen:
                chosen.append(by_n[k])
    return chosen


def search(text, labs):
    words = [norm(w) for w in text.split() if norm(w)]
    return [l for l in labs if all(w in norm(l["title"] + l["file"]) for w in words)]


def pick_one(arg, labs):
    sel = parse_selection(arg, labs) if arg else None
    if not sel:
        print("  give a lab number, e.g.  r 2")
        return None
    return sel[0]


def execute(line, labs, force=False):
    line = line.strip()
    if not line:
        show(labs)
        return None
    cmd, _, rest = line.partition(" ")
    cmd = cmd.lower()
    rest = rest.strip()
    if cmd in ("q", "quit", "exit"):
        return "quit"
    if cmd in ("b", "back", ".."):
        return "back"
    if cmd in ("h", "help", "?"):
        print(HELP)
    elif cmd in ("l", "list", "ls"):
        show(labs)
    elif cmd in ("v", "view", "p", "preview"):
        lab = pick_one(rest, labs)
        if lab:
            view(lab)
    elif cmd in ("c", "copy", "cp", "clip"):
        lab = pick_one(rest, labs)
        if lab:
            copy(lab)
    elif cmd in ("r", "run"):
        lab = pick_one(rest, labs)
        if lab:
            path = lab["file"] if os.path.exists(lab["file"]) and not force else download(lab, force)
            if path:
                run(path)
    elif cmd in ("g", "get", "d", "download"):
        for lab in parse_selection(rest, labs) or []:
            download(lab, force)
    elif cmd in ("s", "search", "f", "find"):
        show(search(rest, labs), "  results for '%s':" % rest)
    else:
        selection = parse_selection(line, labs)
        if selection is None:
            show(search(line, labs), "  results for '%s':" % line)
        else:
            for lab in selection:
                download(lab, force)
    return None


def find_subject(token, subjects, allow_number):
    if allow_number and token.isdigit():
        i = int(token)
        return subjects[i - 1] if 1 <= i <= len(subjects) else None
    t = norm(token)
    for s in subjects:
        if t and t in (norm(s["id"]), norm(s["name"])):
            return s
    return None


def search_all(text, subjects):
    print("  results for '%s':" % text)
    found = False
    for s in subjects:
        for lab in search(text, s["labs"]):
            found = True
            print("  %-8s %2d  %-52s" % (s["id"], lab["n"], lab["title"]))
    if not found:
        print("  (nothing found)")
    else:
        print("  open a subject by number, or use e.g.  %s 3  to download directly" % subjects[0]["id"])


def top(line, subjects, force):
    line = line.strip()
    if not line:
        show_subjects(subjects)
        return None
    cmd, _, rest = line.partition(" ")
    low = cmd.lower()
    if (low == "q" and not rest.strip()) or low in ("quit", "exit"):
        return "quit"
    if low in ("h", "help", "?"):
        print(HELP_TOP)
        return None
    if low in ("l", "list", "ls"):
        show_subjects(subjects)
        return None
    sub = find_subject(cmd, subjects, True)
    if sub:
        if not rest.strip():
            return sub
        return execute(rest, sub["labs"], force)
    text = rest if low in ("s", "search", "f", "find") else line
    search_all(text, subjects)
    return None


def subject_menu(sub, force):
    print("\n  %s  (%d labs)  -  h for help, b to go back\n" % (sub["name"], len(sub["labs"])))
    show(sub["labs"])
    while True:
        try:
            line = ask("\n%s> " % sub["id"])
        except (EOFError, KeyboardInterrupt):
            print()
            return "quit"
        res = execute(line, sub["labs"], force)
        if res in ("quit", "back"):
            return res


def main():
    args = sys.argv[1:]
    force = False
    if "-f" in args:
        force = True
        args.remove("-f")
    subjects = load_subjects()
    if args:
        check_wipe(" ".join(args))
        if args[0].lower() in ("subjects", "subject"):
            show_subjects(subjects)
            return
        sub = find_subject(args[0], subjects, False)
        if sub:
            args = args[1:]
        else:
            sub = subjects[0]
        if args:
            execute(" ".join(args), sub["labs"], force)
        else:
            subject_menu(sub, force)
        return
    print("\n  Lab downloader  -  type h for help\n")
    show_subjects(subjects)
    while True:
        try:
            line = ask("\nlabs> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        res = top(line, subjects, force)
        if res == "quit":
            return
        if isinstance(res, dict):
            if subject_menu(res, force) == "quit":
                return
            show_subjects(subjects)


main()
