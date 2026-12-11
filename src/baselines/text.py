"""
Text around formulas, for combining formula and text retrieval.

Each retrievable visual id gets the text around its representative instance (the one in
src.data.visual_index): its thread's title plus up to MAX_WINDOW tokens on each side of the
formula in its post. Each topic gets the same from its title and question. A text index ranks
formulas by what their posts are about, not by their form, so its run is fused with a formula
run (src.eval.fuse --method rrf).

  extract  one pass over Posts.V1.3.xml -> data/processed/text_context/context.parquet
  build    a BM25 index for one configuration -> data/processed/sparse/<name>
  search   a run for a split -> runs/<name>_<split>.tsv

Configuration (compared on dev); name text_w<window>_<math>[_nostem][_notitle]:
  --window N   tokens on each side of the formula, 0..MAX_WINDOW (0: title only)
  --math       other formulas in the window: none (dropped) or words (LaTeX commands written
               out, e.g. \\int -> integral: mathematical term expansion)
  --no-stem    no Porter stemming
  --no-title   leave out the thread title

Text processing: lowercase alphanumeric tokens, Lucene's English stopword set, Porter stemming
(nltk). A formula counts as one token when the window is cut, whatever --math is. A formula found
in neither its post's body nor its title (one in a comment) keeps only the thread title.

Usage (on the server; needs data/raw/arqmath/collection/Posts.V1.3.xml):
    python -m src.baselines.text extract --workers 12
    python -m src.baselines.text build --window 25 --math words --workers 12
    python -m src.baselines.text search --split dev --name text_w25_words
    python -m src.eval.fuse runs/bm25_dev.tsv runs/text_w25_words_dev.tsv --method rrf \\
        --run-id rrf_bm25_text --out runs/rrf_bm25_text_dev.tsv
"""

from __future__ import annotations

import argparse
import html
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache, partial
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

from src.baselines.bm25 import RUNS_DIR, SPARSE_DIR, BM25Index, count_matrix
from src.data.paths import PROCESSED_DIR, RAW_DIR, topics_dir
from src.data.visual_index import iter_batches
from src.eval.metrics import MAX_DEPTH, Run
from src.eval.runs import write_run

POSTS_FILE = RAW_DIR / "collection/Posts.V1.3.xml"
CONTEXT_FILE = PROCESSED_DIR / "text_context/context.parquet"
MAX_WINDOW = 50
MATH_MODES = ("none", "words")
MATH = "\t"  # first character of a formula token; the rest of the token is the formula's words

# Lucene's default English stopword set
STOPWORDS = frozenset("a an and are as at be but by for if in into is it no not of on or such "
                      "that the their then there these they this to was will with".split())

# LaTeX commands written out as the words prose uses for them; other commands keep their name
# (\alpha -> alpha) and layout or font commands are dropped.
EXPANSIONS = {
    "int": "integral", "iint": "integral", "iiint": "integral", "oint": "integral",
    "prod": "product", "frac": "fraction", "dfrac": "fraction", "tfrac": "fraction", "sqrt": "root",
    "lim": "limit", "limsup": "limit", "liminf": "limit", "infty": "infinity",
    "partial": "derivative", "nabla": "gradient", "binom": "binomial", "choose": "binomial",
    "log": "logarithm", "ln": "logarithm", "exp": "exponential",
    "sin": "sine", "cos": "cosine", "tan": "tangent", "det": "determinant",
    "mod": "modulo", "pmod": "modulo", "bmod": "modulo", "equiv": "congruent",
    "cup": "union", "cap": "intersection", "subseteq": "subset",
    "le": "less", "leq": "less", "ge": "greater", "geq": "greater",
}
LAYOUT = frozenset({
    "left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr",
    "mathrm", "mathbf", "mathit", "mathbb", "mathcal", "mathfrak", "mathsf", "boldsymbol",
    "text", "textrm", "textbf", "operatorname", "displaystyle", "limits", "quad", "qquad",
    "begin", "end", "hline", "label", "tag", "cdot", "cdots", "ldots", "dots", "vdots", "ddots",
    "times", "to", "over",
})

_SPAN_RE = re.compile(r'<span class="math-container" id="([^"]+)">(.*?)</span>', re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_WORD_RE = re.compile(r"[a-z0-9]+")
_COMMAND_RE = re.compile(r"\\(?:operatorname|text|textrm|mathrm)\s*\{([A-Za-z ]+)\}|\\([A-Za-z]+)")

ContextRow = Tuple[str, str, List[str], List[str], List[str]]  # visual id, status, title, left, right
SCHEMA = pa.schema([("visual_id", pa.string()), ("status", pa.string()), ("title", pa.list_(pa.string())),
                    ("left", pa.list_(pa.string())), ("right", pa.list_(pa.string()))])


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

def latex_words(latex: str) -> List[str]:
    """A formula's words (mathematical term expansion); its symbols are left to the formula index."""
    words: List[str] = []
    for text, command in _COMMAND_RE.findall(latex):
        if text:
            words.extend(text.lower().split())
        elif command not in LAYOUT:
            words.append(EXPANSIONS.get(command, command.lower()))
    return words


def _words(fragment: str) -> List[str]:
    return _WORD_RE.findall(html.unescape(_TAG_RE.sub(" ", fragment)).lower())


def html_tokens(text: str) -> Tuple[List[str], Dict[str, int]]:
    """Tokens of a post's HTML, each formula one token (MATH + its words), and {formula id: position}."""
    tokens: List[str] = []
    where: Dict[str, int] = {}
    pos = 0
    for m in _SPAN_RE.finditer(text):
        tokens.extend(_words(text[pos:m.start()]))
        where[m.group(1)] = len(tokens)
        tokens.append(MATH + " ".join(latex_words(html.unescape(m.group(2)))))
        pos = m.end()
    tokens.extend(_words(text[pos:]))
    return tokens, where


def around(formula_id: str, tokens: List[str], where: Dict[str, int], in_title: Dict[str, int],
           w: int = MAX_WINDOW) -> Tuple[str, List[str], List[str]]:
    """(status, left, right): w tokens on each side of the formula; the start of the post if the
    formula is in the title; nothing if it is in neither (a formula in a comment)."""
    if formula_id in where:
        at = where[formula_id]
        return "post", tokens[max(0, at - w):at], tokens[at + 1:at + 1 + w]
    if formula_id in in_title:
        return "title", [], tokens[:w]
    return "missing", [], []


@lru_cache(maxsize=None)
def _porter():
    from nltk.stem.porter import PorterStemmer  # only text indexes need nltk
    return PorterStemmer()


@lru_cache(maxsize=1 << 20)
def _stem(word: str) -> str:
    return _porter().stem(word)


def normalise(tokens: Iterable[str], math: str, stem: bool) -> List[str]:
    """Index terms: formulas dropped or written out, stopwords removed, words stemmed."""
    words: List[str] = []
    for token in tokens:
        if not token.startswith(MATH):
            words.append(token)
        elif math == "words":
            words.extend(token[1:].split())
    words = [w for w in words if w not in STOPWORDS]
    return [_stem(w) for w in words] if stem else words


class TextConfig(NamedTuple):
    window: int = 25
    math: str = "words"
    stem: bool = True
    title: bool = True

    @property
    def name(self) -> str:
        return "_".join(["text", f"w{self.window}", self.math] + ([] if self.stem else ["nostem"])
                        + ([] if self.title else ["notitle"]))

    def terms(self, title: Sequence[str], left: Sequence[str], right: Sequence[str]) -> List[str]:
        """Index terms of one formula's (or topic's) context."""
        window = list(left[max(0, len(left) - self.window):]) + list(right[:self.window])
        return normalise((list(title) if self.title else []) + window, self.math, self.stem)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _wanted_by_post() -> Dict[int, List[Tuple[str, str]]]:
    """{post id: [(formula id, visual id)]} of every representative instance."""
    by_post: Dict[int, List[Tuple[str, str]]] = {}
    for batch in iter_batches(["visual_id", "formula_id", "post_id"], batch_size=500_000):
        for vid, fid, pid in zip(*(batch.column(c).to_pylist() for c in ("visual_id", "formula_id", "post_id"))):
            by_post.setdefault(pid, []).append((str(fid), vid))
    return by_post


def _posts(path: Path) -> Iterator[Tuple[int, str, Optional[str], str, str]]:
    """(id, post type, parent id, title, body) of each post, streamed."""
    events = ET.iterparse(str(path), events=("start", "end"))
    _, root = next(events)
    for event, elem in events:
        if event == "end" and elem.tag == "row":
            yield (int(elem.get("Id")), elem.get("PostTypeId", ""), elem.get("ParentId"),
                   elem.get("Title", ""), elem.get("Body", ""))
            root.clear()


def _tasks(by_post: Dict[int, List[Tuple[str, str]]], path: Path) -> Iterator[tuple]:
    """(wanted formulas, thread title, body) of each post holding a representative instance; posts
    found are taken out of by_post. Answers come after their question in the dump."""
    titles: Dict[int, str] = {}
    for post_id, post_type, parent, title, body in _posts(path):
        if post_type == "1":
            titles[post_id] = title
        wanted = by_post.pop(post_id, None)
        if wanted:
            yield wanted, (title if post_type == "1" else titles.get(int(parent or 0), "")), body


def _context_rows(task: tuple) -> List[ContextRow]:
    wanted, title, body = task
    title_tokens, in_title = html_tokens(title)
    tokens, where = html_tokens(body)
    rows = []
    for formula_id, visual_id in wanted:
        status, left, right = around(formula_id, tokens, where, in_title)
        rows.append((visual_id, status, title_tokens, left, right))
    return rows


def _chunks(items: Iterable, size: int) -> Iterator[list]:
    chunk: list = []
    for item in items:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def extract(workers: int, posts: Path = POSTS_FILE, out: Path = CONTEXT_FILE, chunk: int = 20_000) -> None:
    """Write the context of every representative instance (one row per visual id found)."""
    t0 = time.time()
    with Pool(workers) as pool:  # forked before the lookup table is built, so workers don't copy it
        by_post = _wanted_by_post()
        print(f"{sum(map(len, by_post.values())):,} visual ids in {len(by_post):,} posts "
              f"({time.time() - t0:.0f}s)", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        status: Counter = Counter()
        with pq.ParquetWriter(str(out), SCHEMA) as writer:
            for tasks in _chunks(_tasks(by_post, posts), chunk):  # bounded, so posts never pile up
                rows = [row for post_rows in pool.map(_context_rows, tasks, chunksize=256) for row in post_rows]
                writer.write_table(pa.Table.from_pydict(dict(zip(SCHEMA.names, map(list, zip(*rows)))),
                                                        schema=SCHEMA))
                status.update(row[1] for row in rows)
                print(f"  {sum(status.values()):,} visual ids ({time.time() - t0:.0f}s)", flush=True)
    unmatched = sum(map(len, by_post.values()))
    print(f"Wrote {out}: {dict(status)}; {unmatched:,} visual ids whose post was not found")


# ---------------------------------------------------------------------------
# Index and search
# ---------------------------------------------------------------------------

def _terms_batch(rows: Sequence[tuple], config: TextConfig) -> List[List[str]]:
    return [config.terms(*row) for row in rows]


def build(config: TextConfig, workers: int, k1: float, b: float, context: Path = CONTEXT_FILE) -> BM25Index:
    doc_ids: List[str] = []

    def batches():
        for batch in pq.ParquetFile(str(context)).iter_batches(
                columns=["visual_id", "title", "left", "right"], batch_size=20_000):
            doc_ids.extend(batch.column("visual_id").to_pylist())
            yield list(zip(*(batch.column(c).to_pylist() for c in ("title", "left", "right"))))

    with Pool(workers) as pool:
        counts, vocab = count_matrix(pool.imap(partial(_terms_batch, config=config), batches()))
    index = BM25Index.from_counts(counts, vocab, doc_ids, k1=k1, b=b, model="bm25", scheme="text")
    index.params.update(config._asdict())
    return index


def topic_contexts(split: str) -> Dict[str, Tuple[List[str], List[str], List[str]]]:
    """{topic id: (title, left, right)} from the topic XML, cut like the collection's contexts."""
    xml_file, = topics_dir(split).glob("Topics*.xml")
    contexts = {}
    for elem in ET.parse(xml_file).getroot():
        topic_id, formula_id = elem.get("number"), (elem.findtext("Formula_Id") or "").strip()
        if not topic_id or not formula_id:
            continue
        title, in_title = html_tokens(elem.findtext("Title") or "")
        tokens, where = html_tokens(elem.findtext("Question") or "")
        _, left, right = around(formula_id, tokens, where, in_title)
        contexts[topic_id] = (title, left, right)
    return contexts


def search_topics(index: BM25Index, split: str, k: int = MAX_DEPTH) -> Run:
    config = TextConfig(**{field: index.params[field] for field in TextConfig._fields})
    return {topic_id: index.search(config.terms(*context), k)
            for topic_id, context in topic_contexts(split).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="the text around every representative formula")
    p_extract.add_argument("--workers", type=int, default=8)

    p_build = sub.add_parser("build", help="a BM25 index for one text configuration")
    p_build.add_argument("--window", type=int, default=25, help=f"tokens each side of the formula, 0..{MAX_WINDOW}")
    p_build.add_argument("--math", choices=MATH_MODES, default="words")
    p_build.add_argument("--no-stem", action="store_true")
    p_build.add_argument("--no-title", action="store_true")
    p_build.add_argument("--k1", type=float, default=1.2)
    p_build.add_argument("--b", type=float, default=0.75)
    p_build.add_argument("--workers", type=int, default=8)

    p_search = sub.add_parser("search", help="retrieve for every topic of a split and write a run file")
    p_search.add_argument("--split", required=True, help="train/dev/test or arqmath1/2/3")
    p_search.add_argument("--name", required=True, help="index name, e.g. text_w25_words")
    p_search.add_argument("--out", type=Path, help="run file (default runs/<name>_<split>.tsv)")
    args = parser.parse_args()

    if args.command == "extract":
        extract(args.workers)
    elif args.command == "build":
        if not 0 <= args.window <= MAX_WINDOW:
            parser.error(f"--window must be in 0..{MAX_WINDOW}, the extracted maximum")
        config = TextConfig(args.window, args.math, not args.no_stem, not args.no_title)
        index = build(config, args.workers, args.k1, args.b)
        index.save(SPARSE_DIR / config.name)
        print(f"{config.name} index saved to {SPARSE_DIR / config.name}: {index.params}")
    else:
        index = BM25Index.load(SPARSE_DIR / args.name)
        run = search_topics(index, args.split)
        out = args.out or RUNS_DIR / f"{args.name}_{args.split}.tsv"
        write_run(run, out, args.name)
        empty = [t for t, docs in run.items() if not docs]
        print(f"Wrote {out} ({len(run)} topics" + (f", {len(empty)} with no results: {empty[:5]}" if empty else "") + ")")


if __name__ == "__main__":
    main()