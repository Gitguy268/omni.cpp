"""Compares omni's WordPiece tokenizer with Hugging Face `tokenizers` on tricky text.
usage: python tests/tokenizer_check.py <build/tokenize> <model folder with vocab.txt and tokenizer.json>
"""
import subprocess
import sys

from tokenizers import Tokenizer

tool, folder = sys.argv[1], sys.argv[2]
lines = [
    "Hello, world! How are you?",
    "Café crème brûlée in Zürich, naïve résumé.",
    "Ærøskøbing, Łódź, Đakovo and Œuvre: ŒUVRES complètes.",
    "東京は日本の首都です。北京也是。",
    "Unbelievablyunrecognizablesupercalifragilisticexpialidocious words",
    "e-mail: someone@example.com, 3.14159, $100.00 (approx.)",
    "Tabs\tand   spaces\nand emoji 😀 and ¿qué? ¡sí!",
    "İstanbul ılık ŞEHİR",
    "안녕하세요, 서울에 오신 것을 환영합니다",
    "Ελληνικά ΓΛΏΣΣΑ και ρωσικά: Привет, Мир!",
]
ref = Tokenizer.from_file(folder + "/tokenizer.json")
ref.no_padding()
ref.no_truncation()
out = subprocess.run([tool, folder + "/vocab.txt"], input="\n".join(l.replace("\n", " ") for l in lines) + "\n",
                     capture_output=True, text=True, check=True).stdout.splitlines()
bad = 0
for line, got in zip(lines, out):
    want = ref.encode(line.replace("\n", " ")).ids
    mine = [int(x) for x in got.split()]
    if mine != want:
        bad += 1
        print("DIFF:", line)
        print("  omni:", ref.decode(mine, skip_special_tokens=False), mine)
        print("  ref: ", ref.decode(want, skip_special_tokens=False), want)
print(f"{len(lines) - bad} of {len(lines)} lines match")
sys.exit(1 if bad else 0)
