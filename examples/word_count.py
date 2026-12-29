"""Map and reduce: the most common words in a set of text files.

    python examples/word_count.py --file notes.txt --file server.log --top 20

Files are cut into pieces at line ends. Each task counts one piece; the
submitter merges the counts. Without files it reads Python's own help text.
"""

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import _example

import lowcomm
from lowcomm.connector.batch import SubmitterAPI


def count(payload: bytes) -> bytes:
    words = Counter(re.findall(r"[^\W\d_]{4,}", payload.decode(errors="replace").lower()))
    return json.dumps(words).encode()


def pieces(data: bytes, size: int) -> Iterator[bytes]:
    start = 0
    while start < len(data):
        end = data.find(b"\n", start + size)
        end = len(data) if end < 0 else end + 1
        yield data[start:end]
        start = end


def submit(api: SubmitterAPI, args: argparse.Namespace) -> None:
    if args.files:
        texts = [path.read_bytes() for path in args.files]
    else:
        from pydoc_data.topics import topics

        texts = ["\n".join(topics.values()).encode()]
    payloads = [piece for text in texts for piece in pieces(text, args.piece_kb * 1000)]
    total: Counter[str] = Counter()
    for result in lowcomm.map_tasks("count", payloads, api=api):
        total.update(json.loads(result))
    print(f"{total.total():,} words in {len(payloads)} tasks")
    for word, n in total.most_common(args.top):
        print(f"{n:7,}  {word}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--file", dest="files", type=Path, action="append", default=[])
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--piece-kb", type=int, default=64, help="text per task")
    _example.run({"count": count}, submit, parser)
