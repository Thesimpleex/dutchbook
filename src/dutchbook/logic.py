"""Propositional formulas: parsing, printing, evaluation and world enumeration.

Grammar (binding strength from tight to loose)::

    not    ~  !  ¬  not
    and    &  &&  ∧  and
    or     |  ||  ∨  or
    implies  ->  =>  →  implies      (right associative)
    iff    <->  <=>  ↔  iff          (associative)

Atoms are identifiers; ``true`` / ``false`` (or ``⊤`` / ``⊥``) are constants. Two function
forms take any number of formulas: ``exactly_one(A, B, C)`` and ``at_most_one(A, B, C)``.

*Background knowledge* is a list of formulas that hold in every world. It restricts the
worlds to those that satisfy all of them (:func:`world_space` with ``given``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

MAX_ATOMS = 22
"""Largest number of atoms for which worlds are enumerated (2**22 worlds)."""

_UNICODE = {"not": "¬", "and": "∧", "or": "∨", "implies": "→", "iff": "↔"}
_ASCII = {"not": "~", "and": "&", "or": "|", "implies": "->", "iff": "<->"}
_PRECEDENCE = {"iff": 0, "implies": 1, "or": 2, "and": 3, "not": 4}


class FormulaSyntaxError(ValueError):
    """Raised when a formula string cannot be parsed."""


class ContradictoryKnowledgeError(ValueError):
    """The background knowledge cannot be true: no world satisfies all of its formulas.

    ``conflict`` holds the formulas of a subset that is already contradictory on its own
    and has no contradictory proper subset.
    """

    def __init__(self, conflict: Sequence[Formula]) -> None:
        self.conflict = tuple(conflict)
        listed = "; ".join(f.ascii() for f in self.conflict)
        what = (
            f"'{listed}' is false in every world"
            if len(self.conflict) == 1
            else f"these cannot hold together: {listed}"
        )
        super().__init__(f"contradictory background knowledge: {what}")


class Formula:
    """Base class of all propositional formulas (immutable, hashable)."""

    __slots__ = ()

    def atoms(self) -> tuple[str, ...]:
        """Atom names in order of first appearance."""
        seen: dict[str, None] = {}
        self._collect(seen)
        return tuple(seen)

    def evaluate(self, values: Mapping[str, Any]) -> np.ndarray:
        """Truth value under an assignment; entries of ``values`` may be boolean arrays.

        Evaluation is vectorised: with arrays of length ``n`` the result is a boolean
        array of length ``n`` (one entry per world).
        """
        return np.asarray(self._eval(values), dtype=bool)

    def ascii(self) -> str:
        """Round-trippable ASCII rendering."""
        return _render(self, _ASCII, 0, "")

    def iff(self, other: Formula) -> Formula:
        return Iff(self, other)

    def __str__(self) -> str:
        return _render(self, _UNICODE, 0, "")

    def __invert__(self) -> Formula:
        return Not(self)

    def __and__(self, other: Formula) -> Formula:
        return And(self, other)

    def __or__(self, other: Formula) -> Formula:
        return Or(self, other)

    def __rshift__(self, other: Formula) -> Formula:
        return Implies(self, other)

    def _collect(self, seen: dict[str, None]) -> None:
        raise NotImplementedError

    def _eval(self, values: Mapping[str, Any]) -> Any:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class Atom(Formula):
    name: str

    def _collect(self, seen: dict[str, None]) -> None:
        seen.setdefault(self.name)

    def _eval(self, values: Mapping[str, Any]) -> Any:
        try:
            return values[self.name]
        except KeyError:
            raise KeyError(f"no truth value supplied for atom {self.name!r}") from None


@dataclass(frozen=True, slots=True)
class Const(Formula):
    value: bool

    def _collect(self, seen: dict[str, None]) -> None:
        return None

    def _eval(self, values: Mapping[str, Any]) -> Any:
        return np.bool_(self.value)


@dataclass(frozen=True, slots=True)
class Not(Formula):
    arg: Formula

    def _collect(self, seen: dict[str, None]) -> None:
        self.arg._collect(seen)

    def _eval(self, values: Mapping[str, Any]) -> Any:
        return ~np.asarray(self.arg._eval(values), dtype=bool)


@dataclass(frozen=True, slots=True)
class _Binary(Formula):
    left: Formula
    right: Formula

    def _collect(self, seen: dict[str, None]) -> None:
        self.left._collect(seen)
        self.right._collect(seen)


@dataclass(frozen=True, slots=True)
class And(_Binary):
    def _eval(self, values: Mapping[str, Any]) -> Any:
        return np.asarray(self.left._eval(values), dtype=bool) & np.asarray(
            self.right._eval(values), dtype=bool
        )


@dataclass(frozen=True, slots=True)
class Or(_Binary):
    def _eval(self, values: Mapping[str, Any]) -> Any:
        return np.asarray(self.left._eval(values), dtype=bool) | np.asarray(
            self.right._eval(values), dtype=bool
        )


@dataclass(frozen=True, slots=True)
class Implies(_Binary):
    def _eval(self, values: Mapping[str, Any]) -> Any:
        return ~np.asarray(self.left._eval(values), dtype=bool) | np.asarray(
            self.right._eval(values), dtype=bool
        )


@dataclass(frozen=True, slots=True)
class Iff(_Binary):
    def _eval(self, values: Mapping[str, Any]) -> Any:
        return np.asarray(self.left._eval(values), dtype=bool) == np.asarray(
            self.right._eval(values), dtype=bool
        )


@dataclass(frozen=True, slots=True)
class _Count(Formula):
    """A statement about how many of ``args`` are true."""

    args: tuple[Formula, ...]

    def _collect(self, seen: dict[str, None]) -> None:
        for f in self.args:
            f._collect(seen)

    def _number_true(self, values: Mapping[str, Any]) -> Any:
        total: Any = 0
        for f in self.args:
            total = total + np.asarray(f._eval(values), dtype=np.int64)
        return total


@dataclass(frozen=True, slots=True)
class ExactlyOne(_Count):
    """True when exactly one of the arguments is true."""

    def _eval(self, values: Mapping[str, Any]) -> Any:
        return self._number_true(values) == 1


@dataclass(frozen=True, slots=True)
class AtMostOne(_Count):
    """True when at most one of the arguments is true."""

    def _eval(self, values: Mapping[str, Any]) -> Any:
        return self._number_true(values) <= 1


_COUNT_NAME: dict[type, str] = {ExactlyOne: "exactly_one", AtMostOne: "at_most_one"}
_COUNT_CLASS: dict[str, type[_Count]] = {name: cls for cls, name in _COUNT_NAME.items()}


def exactly_one(formulas: Iterable[Formula | str]) -> ExactlyOne:
    """The formula "exactly one of ``formulas`` is true" (competing outcomes of one question)."""
    return ExactlyOne(_count_args(formulas))


def at_most_one(formulas: Iterable[Formula | str]) -> AtMostOne:
    """The formula "at most one of ``formulas`` is true" (mutually exclusive events)."""
    return AtMostOne(_count_args(formulas))


def _count_args(formulas: Iterable[Formula | str]) -> tuple[Formula, ...]:
    if isinstance(formulas, str):
        raise TypeError("pass a list of formulas, not a single string")
    args = tuple(as_formula(f) for f in formulas)
    if not args:
        raise ValueError("needs at least one formula")
    return args


_BINARY_KIND: dict[type, str] = {And: "and", Or: "or", Implies: "implies", Iff: "iff"}


def _render(f: Formula, symbols: Mapping[str, str], parent: int, side: str) -> str:
    """Render with the fewest parentheses that preserve the parse tree.

    ``side`` is ``"l"`` or ``"r"`` for an operand of a binary operator, so that equal
    precedence is parenthesised on the side opposite to the operator's associativity.
    """
    if isinstance(f, Atom):
        return f.name
    if isinstance(f, Const):
        return (
            ("⊤" if f.value else "⊥") if symbols is _UNICODE else ("true" if f.value else "false")
        )
    if isinstance(f, Not):
        return symbols["not"] + _render(f.arg, symbols, _PRECEDENCE["not"], "")
    if isinstance(f, _Count):
        inner = ", ".join(_render(a, symbols, 0, "") for a in f.args)
        return f"{_COUNT_NAME[type(f)]}({inner})"
    kind = _BINARY_KIND[type(f)]
    prec = _PRECEDENCE[kind]
    assert isinstance(f, _Binary)
    left = _render(f.left, symbols, prec, "l")
    right = _render(f.right, symbols, prec, "r")
    text = f"{left} {symbols[kind]} {right}"
    right_assoc = kind == "implies"
    needs = prec < parent or (prec == parent and (side == "l" if right_assoc else side == "r"))
    return f"({text})" if needs else text


_TOKEN = re.compile(
    r"""\s*(?:
        (?P<iff><->|<=>|↔|≡)
      | (?P<implies>->|=>|→|⊃)
      | (?P<and>&&|&|∧)
      | (?P<or>\|\||\||∨)
      | (?P<not>~|!|¬)
      | (?P<lpar>\()
      | (?P<rpar>\))
      | (?P<comma>,)
      | (?P<top>⊤)
      | (?P<bot>⊥)
      | (?P<word>[^\W\d]\w*)
    )""",
    re.VERBOSE,
)
_WORDS = {
    "and": "and",
    "or": "or",
    "not": "not",
    "implies": "implies",
    "iff": "iff",
    "true": "top",
    "false": "bot",
}


def _tokenize(text: str) -> list[tuple[str, str, int]]:
    tokens: list[tuple[str, str, int]] = []
    pos = 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        m = _TOKEN.match(text, pos)
        if m is None or m.end() == pos:
            bad = pos + len(text[pos:]) - len(text[pos:].lstrip())
            raise FormulaSyntaxError(_message(text, bad, f"unexpected character {text[bad]!r}"))
        kind = m.lastgroup or ""
        value = m.group(kind)
        start = m.start(kind)
        if kind == "word":
            kind = _WORDS.get(value.lower(), "atom")
        tokens.append((kind, value, start))
        pos = m.end()
    return tokens


def _message(text: str, pos: int, problem: str) -> str:
    return f"{problem} at position {pos} of '{text}'"


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _tokenize(text)
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i][0] if self.i < len(self.tokens) else None

    def take(self) -> tuple[str, str, int]:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def fail(self, problem: str) -> FormulaSyntaxError:
        pos = self.tokens[self.i][2] if self.i < len(self.tokens) else len(self.text)
        return FormulaSyntaxError(_message(self.text, pos, problem))

    def parse(self) -> Formula:
        if not self.tokens:
            raise FormulaSyntaxError("empty formula")
        f = self.iff()
        if self.i != len(self.tokens):
            hint = ""
            if self.tokens[self.i][0] == "atom" and self.tokens[self.i - 1][0] == "atom":
                hint = " (an event name is one word: join words with '_')"
            raise self.fail(f"unexpected {self.tokens[self.i][1]!r}{hint}")
        return f

    def iff(self) -> Formula:
        f = self.implies()
        while self.peek() == "iff":
            self.take()
            f = Iff(f, self.implies())
        return f

    def implies(self) -> Formula:
        f = self.disjunction()
        if self.peek() == "implies":
            self.take()
            return Implies(f, self.implies())
        return f

    def disjunction(self) -> Formula:
        f = self.conjunction()
        while self.peek() == "or":
            self.take()
            f = Or(f, self.conjunction())
        return f

    def conjunction(self) -> Formula:
        f = self.negation()
        while self.peek() == "and":
            self.take()
            f = And(f, self.negation())
        return f

    def negation(self) -> Formula:
        if self.peek() == "not":
            self.take()
            return Not(self.negation())
        return self.primary()

    def primary(self) -> Formula:
        kind = self.peek()
        if kind == "atom":
            _, name, _ = self.take()
            if name.lower() in _COUNT_CLASS and self.peek() == "lpar":
                return _COUNT_CLASS[name.lower()](self.arguments())
            return Atom(name)
        if kind == "top":
            self.take()
            return Const(True)
        if kind == "bot":
            self.take()
            return Const(False)
        if kind == "lpar":
            self.take()
            f = self.iff()
            if self.peek() != "rpar":
                raise self.fail("expected ')'")
            self.take()
            return f
        if kind is None:
            raise self.fail("unexpected end of formula")
        raise self.fail(f"unexpected {self.tokens[self.i][1]!r}")

    def arguments(self) -> tuple[Formula, ...]:
        """The parenthesised, comma-separated arguments of a function form."""
        self.take()
        args = [self.iff()]
        while self.peek() == "comma":
            self.take()
            args.append(self.iff())
        if self.peek() != "rpar":
            raise self.fail("expected ',' or ')'")
        self.take()
        return tuple(args)


def parse(text: str) -> Formula:
    """Parse a propositional formula.

    Raises
    ------
    FormulaSyntaxError
        With the offending position marked.
    """
    return _Parser(text).parse()


def as_formula(f: Formula | str) -> Formula:
    return parse(f) if isinstance(f, str) else f


def as_knowledge(given: Sequence[Formula | str] | Formula | str | None) -> tuple[Formula, ...]:
    """Background knowledge as a tuple of formulas (``None``: nothing is known)."""
    if given is None:
        return ()
    if isinstance(given, (str, Formula)):
        return (as_formula(given),)
    return tuple(as_formula(f) for f in given)


def collect_atoms(formulas: Iterable[Formula]) -> tuple[str, ...]:
    """Union of atoms in order of first appearance."""
    seen: dict[str, None] = {}
    for f in formulas:
        f._collect(seen)
    return tuple(seen)


def enumerate_worlds(n_atoms: int) -> np.ndarray:
    """All ``2**n_atoms`` truth assignments as a boolean array ``(2**n, n)``.

    Rows are ordered like a truth table with the first atom varying slowest and
    ``True`` before ``False`` (so the first row makes every atom true).
    """
    if n_atoms < 0:
        raise ValueError("n_atoms must be non-negative")
    if n_atoms > MAX_ATOMS:
        raise ValueError(
            f"{n_atoms} basic events exceed the enumeration limit of {MAX_ATOMS}; audits, "
            "repairs and quotes go beyond it with column generation"
        )
    idx = np.arange(1 << n_atoms, dtype=np.uint32)
    cols = [((idx >> np.uint32(n_atoms - 1 - i)) & np.uint32(1)) == 0 for i in range(n_atoms)]
    if not cols:
        return np.zeros((1, 0), dtype=bool)
    return np.stack(cols, axis=1)


@dataclass(frozen=True)
class WorldSpace:
    """Distinct truth patterns of a list of formulas.

    Attributes
    ----------
    formulas, atoms
        The formulas and the atoms they mention.
    W : ndarray, shape (k, m)
        One row per *distinct* truth pattern over the ``m`` formulas (0/1 floats).
        Worlds that agree on every formula are equivalent for coherence and are merged.
    assignments : ndarray of bool, shape (k, n_atoms)
        A representative truth assignment for every row of ``W``.
    given
        Background knowledge: only worlds that satisfy these formulas are listed.
    """

    formulas: tuple[Formula, ...]
    atoms: tuple[str, ...]
    W: np.ndarray
    assignments: np.ndarray
    given: tuple[Formula, ...] = ()

    def describe_world(self, row: int) -> str:
        """Representative assignment as a conjunction of literals, e.g. ``A ∧ ¬B``."""
        if not self.atoms:
            return "⊤"
        lits = [a if v else f"¬{a}" for a, v in zip(self.atoms, self.assignments[row], strict=True)]
        return " ∧ ".join(lits)


def pattern_keys(W: np.ndarray) -> np.ndarray:
    """One hashable key per row: a packed integer for up to 63 columns, else raw bytes."""
    m = W.shape[1]
    if m <= 63:
        weights = np.left_shift(np.uint64(1), np.arange(m, dtype=np.uint64))
        return (W.astype(np.uint64) @ weights).astype(np.uint64)
    packed = np.packbits(W.astype(np.uint8), axis=1)
    return np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1]))).ravel()


def world_space(
    formulas: Sequence[Formula | str],
    atoms: Sequence[str] | None = None,
    given: Sequence[Formula | str] | Formula | str | None = None,
) -> WorldSpace:
    """Enumerate worlds and the truth-value matrix of ``formulas``.

    Parameters
    ----------
    formulas
        Formulas or strings in the syntax of :func:`parse`.
    atoms
        Atom order. Defaults to order of first appearance; must cover every atom used.
    given
        Background knowledge: formulas that hold in every world. Worlds that violate one of
        them are dropped.

    Raises
    ------
    ContradictoryKnowledgeError
        If no world satisfies ``given``.
    """
    fs = tuple(as_formula(f) for f in formulas)
    known = as_knowledge(given)
    found = collect_atoms([*fs, *known])
    if atoms is None:
        atom_names = found
    else:
        atom_names = tuple(atoms)
        if len(set(atom_names)) != len(atom_names):
            raise ValueError("duplicate atom names")
        missing = [a for a in found if a not in atom_names]
        if missing:
            raise ValueError(f"formulas use atoms missing from `atoms`: {missing}")
    worlds = enumerate_worlds(len(atom_names))
    values = {a: worlds[:, i] for i, a in enumerate(atom_names)}
    if known:
        worlds = worlds[_admissible(known, values, worlds.shape[0])]
        values = {a: worlds[:, i] for i, a in enumerate(atom_names)}
    full = np.empty((worlds.shape[0], len(fs)), dtype=bool)
    for j, f in enumerate(fs):
        full[:, j] = np.broadcast_to(f.evaluate(values), (worlds.shape[0],))
    keys = pattern_keys(full)
    _, first = np.unique(keys, return_index=True)
    first.sort()
    return WorldSpace(
        formulas=fs,
        atoms=atom_names,
        W=full[first].astype(float),
        assignments=worlds[first],
        given=known,
    )


def _admissible(known: Sequence[Formula], values: Mapping[str, Any], n: int) -> np.ndarray:
    """Mask of the worlds that satisfy every formula of ``known``."""
    truth = np.stack([np.broadcast_to(f.evaluate(values), (n,)) for f in known])
    mask: np.ndarray = np.logical_and.reduce(truth, axis=0)
    if not mask.any():
        kept = drop_redundant(range(len(known)), lambda ix: not truth[ix].all(axis=0).any())
        raise ContradictoryKnowledgeError([known[i] for i in kept])
    return mask


def drop_redundant(items: Iterable[int], conflicting: Callable[[list[int]], bool]) -> list[int]:
    """Deletion filter: a subset of ``items`` that conflicts while no proper subset does.

    ``conflicting`` must be monotone (adding items keeps a conflict) and true for ``items``.
    Every item is dropped if the rest still conflicts; an item kept once stays necessary,
    because later subsets are smaller.
    """
    kept = list(items)
    for i in list(kept):
        rest = [j for j in kept if j != i]
        if rest and conflicting(rest):
            kept = rest
    return kept
