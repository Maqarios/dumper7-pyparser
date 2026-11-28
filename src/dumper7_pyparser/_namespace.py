"""Read-only ordered mapping that also answers attribute access."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, Generic, TypeVar, overload

T = TypeVar("T")
_D = TypeVar("_D")
_MISSING = object()


class Namespace(Mapping[str, T], Generic[T]):
    """Ordered, read-only ``str -> T`` mapping with attribute access.

    ``ns.Foo`` is the same as ``ns["Foo"]``. If a key is not present verbatim,
    a unique key ending in ``::Foo`` (Dumper-7's ``Package::Name`` form for
    colliding names) is accepted as well; two such candidates raise ``KeyError``.

    Attribute access can never shadow a key: Python resolves real attributes
    and methods (``keys``, ``get``, ...) before ``__getattr__`` runs, so a key
    with one of those names is reachable only through ``ns["keys"]``.

    A miss is the common case for callers that probe several namespaces
    (``classes.get(name) or structs.get(name)``), so the ``::Foo`` fallback is
    answered from an index of key tails built on the first miss, not by scanning
    every key: a dump can hold tens of thousands of classes.
    """

    __slots__ = ("_data", "_label", "_tails")

    _data: dict[str, T]
    _label: str
    _tails: dict[str, list[str]] | None

    def __init__(self, data: Mapping[str, T] | None = None, *, label: str = "namespace") -> None:
        object.__setattr__(self, "_data", dict(data) if data else {})
        object.__setattr__(self, "_label", label)
        object.__setattr__(self, "_tails", None)     # tail after a "::" -> the keys ending in it; built on the first miss

    def _index(self) -> dict[str, list[str]]:
        """Every tail that follows a ``::`` in a key, mapped to the keys ending in it (data order).

        ``A::B::C`` is listed under ``B::C`` and ``C``; overlapping separators count as
        ``str.endswith`` would see them (``A:::B`` under ``:B`` and ``B``). The mapping is
        read-only, so this is built once; two threads building it at once store equal dicts.
        """
        tails: dict[str, list[str]] = {}
        for k in self._data:
            pos = k.find("::")
            while pos >= 0:
                tails.setdefault(k[pos + 2:], []).append(k)
                pos = k.find("::", pos + 1)
        object.__setattr__(self, "_tails", tails)
        return tails

    def _find(self, key: str) -> T | Any:
        """The value for ``key`` (verbatim, else the unique key ending in ``::key``) or ``_MISSING``;
        ``KeyError`` when several keys end in it."""
        data = self._data
        if key in data:
            return data[key]
        suffix = "::" + key          # a non-str key fails here, as it always did
        tails = self._tails
        if tails is None:            # not "not tails": an empty index is built too, and kept
            tails = self._index()
        candidates = tails.get(suffix[2:])
        if candidates is None:
            return _MISSING
        if len(candidates) == 1:
            return data[candidates[0]]
        raise KeyError(f"{key!r} is ambiguous in {self._label}; candidates: {sorted(candidates)}")

    # -- mapping protocol ---------------------------------------------------

    def __getitem__(self, key: str) -> T:
        found = self._find(key)
        if found is _MISSING:
            raise KeyError(f"{key!r} not found in {self._label}")
        return found

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            return self._find(key) is not _MISSING
        except KeyError:        # ambiguous: no single answer
            return False

    @overload
    def get(self, key: str) -> T | None: ...
    @overload
    def get(self, key: str, default: _D) -> T | _D: ...

    def get(self, key: str, default: Any = None) -> Any:
        try:
            found = self._find(key)
        except KeyError:        # ambiguous: no single answer
            return default
        return default if found is _MISSING else found

    # -- attribute access ---------------------------------------------------

    def __getattr__(self, name: str) -> T:
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(str(exc)) from None

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{type(self).__name__} is read-only")

    def __dir__(self) -> list[str]:
        names = set(super().__dir__())
        names.update(k for k in self._data if k.isidentifier())
        return sorted(names)

    # -- misc ----------------------------------------------------------------

    def __repr__(self) -> str:
        return f"<Namespace {self._label}: {len(self._data)} entries>"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Namespace):
            return self._data == other._data
        if isinstance(other, Mapping):
            return self._data == dict(other)
        return NotImplemented

    def __hash__(self) -> int:  # Mapping sets __hash__ = None; keep it unhashable explicitly
        raise TypeError("Namespace is unhashable")


EMPTY: Namespace[Any] = Namespace(label="empty")
