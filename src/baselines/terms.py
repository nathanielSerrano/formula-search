"""
Index terms for sparse (BM25 / TF-IDF) formula retrieval: one bag of terms per formula.

A scheme decides what a formula becomes:

  latex_words   LaTeX treated as plain text: lower-cased letter/digit runs, so commands
                lose their backslash and operators disappear (\\frac{a}{b} -> frac a b)
  latex_tokens  LaTeX-aware: commands (\\frac), single letters, numbers, operator characters
                including ^ and _; braces and spacing/sizing commands dropped; unigrams + bigrams
  slt_symbols   SLT leaf symbols in reading order + adjacent bigrams (the original baseline)
  slt_pairs     SLT node labels + symbol pairs (parent, relation, child), e.g. x -sup-> 2
  opt_pairs     OPT node labels + (operator, argument role, operand) pairs
  opt_paths     OPT node labels + paths from each leaf up to three edges towards the root
  tree_pairs    slt_pairs and opt_pairs in one bag

Levels (tree schemes only) add generalised copies of every node and pair/path term to the
same bag: "unified" maps variables to VAR and numbers to NUM (x^2-y matches a^2-b),
"structure" keeps only node types and operator names. Every tree term starts with its tree
(S/O) and, for generalised copies, its level (S~u, O~s), so different kinds of term never
collide; parts of a term are separated by tabs (symbols never contain tabs). A formula whose
tree cannot be built falls back to latex_tokens, so no formula is left without terms.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

from src.data.formula_graph import FormulaGraph, opt_graph, slt_graph
from src.data.mathml import parse
from src.pretrain.augment import variable_class

SCHEMES = ("latex_words", "latex_tokens", "slt_symbols", "slt_pairs", "opt_pairs", "opt_paths", "tree_pairs")
TREE_SCHEMES = ("slt_pairs", "opt_pairs", "opt_paths", "tree_pairs")
LEVELS = ("exact", "unified", "structure")
MAX_PATH_EDGES = 3

_IDENT_TAGS = {"mi", "ci", "csymbol"}
_NUMBER_TAGS = {"mn", "cn"}

# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")
_LATEX_RE = re.compile(r"\\[A-Za-z]+|\\.|[0-9]+(?:\.[0-9]+)?|[A-Za-z]|[^\s{}]")
_LATEX_SKIP = {r"\left", r"\right", r"\big", r"\Big", r"\bigg", r"\Bigg", r"\bigl", r"\bigr", r"\Bigl",
               r"\Bigr", r"\displaystyle", r"\textstyle", r"\limits", r"\nolimits",
               r"\,", r"\;", r"\:", r"\!", r"\ ", r"\quad", r"\qquad", "&", r"\\"}


def latex_words(latex: str) -> List[str]:
    """LaTeX as a text engine would see it: lower-cased letter/digit runs."""
    return _WORD_RE.findall(unicodedata.normalize("NFKC", latex or "").lower())


def latex_tokens(latex: str) -> List[str]:
    """LaTeX-aware tokens (commands, letters, numbers, operators) as unigrams + bigrams."""
    toks = [t for t in _LATEX_RE.findall(unicodedata.normalize("NFKC", latex or "")) if t not in _LATEX_SKIP]
    return [f"L\t{t}" for t in toks] + [f"L\t{a}\t{b}" for a, b in zip(toks, toks[1:])]


# ---------------------------------------------------------------------------
# The original baseline: SLT symbols (kept byte-for-byte so its index stays valid)
# ---------------------------------------------------------------------------

_LEAF_TAGS = {"mi", "mn", "mo", "mtext", "ms"}
_INVISIBLE = {"\u2061", "\u2062", "\u2063", "\u2064"}  # function application, invisible times/separator/plus
_LEGACY_LATEX_RE = re.compile(r"\\[A-Za-z]+|[A-Za-z0-9]|[^\s{}]")


def slt_symbols(slt: Optional[str]) -> Optional[List[str]]:
    """Leaf symbols of an SLT in document order, or None if it cannot be parsed."""
    root = parse(slt)
    if root is None:
        return None
    symbols = []
    for elem in root.iter():
        if elem.tag in _LEAF_TAGS and elem.text:
            s = unicodedata.normalize("NFKC", elem.text).strip()
            if s and s not in _INVISIBLE:
                symbols.append(s)
    return symbols


def slt_symbol_terms(slt: Optional[str], latex: str = "") -> List[str]:
    """Unigrams and adjacent bigrams of the SLT symbols (LaTeX tokens if there is no SLT)."""
    symbols = slt_symbols(slt)
    if symbols is None:
        symbols = _LEGACY_LATEX_RE.findall(latex or "")
    return symbols + [f"{a} {b}" for a, b in zip(symbols, symbols[1:])]


# ---------------------------------------------------------------------------
# Tree terms
# ---------------------------------------------------------------------------

def _label(tag: str, symbol: str, level: str) -> str:
    if level == "structure":
        return tag
    if level == "unified":
        if tag in _IDENT_TAGS and variable_class(symbol):
            return f"{tag}:VAR"
        if tag in _NUMBER_TAGS and symbol:
            return f"{tag}:NUM"
    return f"{tag}:{symbol}"


def _prefix(tree: str, level: str) -> str:
    return tree if level == "exact" else f"{tree}~{level[0]}"


def _labels(g: FormulaGraph, level: str) -> List[str]:
    return [_label(t, s, level) for t, s in zip(g.tags, g.symbols)]


def _pair_terms(g: FormulaGraph, prefix: str, lab: Sequence[str]) -> List[str]:
    return [f"{prefix}\t{lab[a]}\t{e}\t{lab[b]}" for a, b, e in g.edges]


def _path_terms(g: FormulaGraph, prefix: str, lab: Sequence[str], max_edges: int = MAX_PATH_EDGES) -> List[str]:
    """Paths from every leaf towards the root, 1..max_edges edges long, leaf first."""
    parent: Dict[int, Tuple[int, str]] = {}
    has_child = set()
    for a, b, e in g.edges:
        parent.setdefault(b, (a, e))
        has_child.add(a)
    out = []
    for leaf in range(g.num_nodes):
        if leaf in has_child:
            continue
        parts, node = [lab[leaf]], leaf
        for _ in range(max_edges):
            if node not in parent:
                break
            node, e = parent[node]
            parts += [e, lab[node]]
            out.append(prefix + "\t" + "\t".join(parts))
    return out


def _tree_terms(g: FormulaGraph, tree: str, kind: str, levels: Sequence[str]) -> List[str]:
    out: List[str] = []
    for level in levels:
        prefix, lab = _prefix(tree, level), _labels(g, level)
        out += [f"{prefix}\t{x}" for x in lab]
        out += _path_terms(g, prefix, lab) if kind == "paths" else _pair_terms(g, prefix, lab)
    return out


def formula_terms(scheme: str, slt: Optional[str], opt: Optional[str], latex: str = "",
                  levels: Sequence[str] = ("exact",)) -> List[str]:
    """The bag of index terms of one formula under a scheme (see the module docstring)."""
    if scheme == "slt_symbols":
        return slt_symbol_terms(slt, latex)
    if scheme == "latex_words":
        return latex_words(latex)
    if scheme == "latex_tokens":
        return latex_tokens(latex)
    if scheme not in TREE_SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")
    levels = [l for l in LEVELS if l == "exact" or l in levels]
    out: List[str] = []
    if scheme in ("slt_pairs", "tree_pairs"):
        g = slt_graph(slt)
        if g is not None:
            out += _tree_terms(g, "S", "pairs", levels)
    if scheme in ("opt_pairs", "opt_paths", "tree_pairs"):
        g = opt_graph(opt)
        if g is not None:
            out += _tree_terms(g, "O", "paths" if scheme == "opt_paths" else "pairs", levels)
    return out or latex_tokens(latex)