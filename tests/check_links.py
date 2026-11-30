"""Fails when a Markdown file links to a file or anchor in the repository that does not exist.
usage: python tests/check_links.py
"""
import os
import re
import sys

bad = 0
for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if not d.startswith((".", "build", "third_party", "node_modules")) or d == ".github"]
    for name in files:
        if not name.endswith(".md"):
            continue
        path = os.path.join(root, name)
        text = open(path, encoding="utf-8").read()
        anchors = {re.sub(r"[^a-z0-9 -]", "", h.strip().lower()).replace(" ", "-") for h in re.findall(r"^#+ (.*)$", text, re.M)}
        for target in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'src="([^"]+)"', text):
            if re.match(r"^[a-z]+:", target):
                continue
            file, _, anchor = target.partition("#")
            if file:
                if not os.path.exists(os.path.normpath(os.path.join(root, file))):
                    print(f"{path}: missing {target}")
                    bad += 1
            elif anchor and anchor not in anchors:
                print(f"{path}: missing anchor #{anchor}")
                bad += 1
print("links ok" if not bad else f"{bad} broken links")
sys.exit(1 if bad else 0)
