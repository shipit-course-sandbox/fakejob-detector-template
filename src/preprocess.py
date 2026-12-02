"""Turn raw job-posting text into a list of lowercase word tokens.

IMPORTANT: web/predict.js repeats exactly these steps in JavaScript so the live app gives the
same answers as Python. If you change anything here, change predict.js too; tests/test_parity.py
checks that they agree.

Try it:  python src/preprocess.py "Hello <b>World</b>"
"""

import re
import sys

# An HTML tag: "<", then anything except ">", then ">". (Not "<.*>", which would also
# swallow the text *between* two tags.)
TAG_RE = re.compile(r"<[^>]*>")

# A token is a run of ASCII letters or digits. Everything else (spaces, punctuation,
# accented letters, emoji) separates tokens.
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def strip_html(text):
    """Replace every HTML tag with a space."""
    return TAG_RE.sub(" ", text)


def tokenize(text):
    """Strip HTML, split into ASCII letter/digit runs, lowercase each one."""
    return [token.lower() for token in TOKEN_RE.findall(strip_html(text))]


if __name__ == "__main__":
    print(" ".join(tokenize(" ".join(sys.argv[1:]))))
