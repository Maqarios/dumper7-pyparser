"""Parsed representations of Dumpspace entries."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from ._namespace import EMPTY, Namespace
from .types import TypeKind, TypeRef

if TYPE_CHECKING:
    from .dump import Dump

_V = TypeVar("_V")
_OWN_MEMBERS: Callable[[Struct], Namespace[Member]] = attrgetter("own_members")
_FUNCTIONS: Callable[[Struct], Namespace[Function]] = attrgetter("functions")

# The bits of the engine's ``EPropertyFlags`` that say how a property replicates (see :attr:`Member.property_flags`).
PROPERTY_NET = 0x20
PROPERTY_REP_SKIP = 0x8000_0000
PROPERTY_REP_NOTIFY = 0x1_0000_0000


@dataclass(slots=True)
class FileInfo:
    """Envelope metadata of one ``*Info.json`` file."""

    updated_at: datetime | None = None
    version: int | None = None
    credit: dict[str, Any] | None = None
    path: Path | None = None


@dataclass(slots=True)
class Member:
    """One field of a class or struct.

    ``property_flags`` is the raw 64-bit ``EPropertyFlags`` of the property: ``None`` when the dump does not say
    (unknown), 0 when it says there are none. It is static reflection data: it does not prove that the actor
    replicates, who receives the value or who has authority. An inline struct's fields carry no Net flag of their own.
    """

    name: str
    owner: str
    type: TypeRef
    offset: int
    size: int
    array_dim: int = 1
    bit_offset: int | None = None
    property_flags: int | None = None

    @property
    def is_bitfield(self) -> bool:
        return self.bit_offset is not None

    @property
    def is_replicated(self) -> bool | None:
        """Flagged ``Net`` and not ``RepSkip``; ``None`` when the flags are unknown."""
        flags = self.property_flags
        if flags is None:
            return None
        return flags & (PROPERTY_NET | PROPERTY_REP_SKIP) == PROPERTY_NET

    @property
    def rep_notify(self) -> bool | None:
        """Replicated with an ``OnRep`` function (``RepNotify``); ``None`` when the flags are unknown."""
        flags = self.property_flags
        if flags is None:
            return None
        return bool(self.is_replicated and flags & PROPERTY_REP_NOTIFY)

    @property
    def rep_skip(self) -> bool | None:
        """Excluded from the replication of its struct (``RepSkip``); ``None`` when the flags are unknown."""
        flags = self.property_flags
        if flags is None:
            return None
        return bool(flags & PROPERTY_REP_SKIP)

    @property
    def element_size(self) -> int:
        """Size of one element for fixed arrays (``size`` is the whole array)."""
        return self.size // self.array_dim if self.array_dim > 0 else self.size

    def __int__(self) -> int:
        return self.offset

    def __index__(self) -> int:
        return self.offset

    def __str__(self) -> str:
        suffix = f"[{self.array_dim}]" if self.array_dim > 1 else ""
        bits = f" : bit {self.bit_offset}" if self.bit_offset is not None else ""
        return f"{self.type} {self.name}{suffix} @ 0x{self.offset:X} (size 0x{self.size:X}){bits}"


GapKind = Literal["hole", "tail", "header", "missing_parent"]


@dataclass(frozen=True, slots=True)
class Gap:
    """A byte range ``[start, end)`` of a struct that no reflected member covers (see :meth:`Dump.gaps`).

    ``owner`` is the struct name whose byte range holds the gap (the missing parent's name for
    ``"missing_parent"``). ``kind``: ``"hole"`` (between members), ``"tail"`` (up to the end of the owner's
    range), ``"header"`` (the unreflected ``UObject`` header of a member-less root class) or
    ``"missing_parent"`` (bytes of a parent the dump does not define). ``padding`` is true when alignment alone
    explains the gap. ``soft`` counts the gap's trailing bytes that some descendant in the dump covers with a member of its own
    (on any gap, not only the last one).
    """

    start: int
    end: int
    owner: str
    kind: GapKind
    padding: bool
    soft: int = 0

    @property
    def size(self) -> int:
        return self.end - self.start

    def __str__(self) -> str:
        pad = " padding" if self.padding else ""
        soft = f" soft 0x{self.soft:X}" if self.soft else ""
        return f"{self.kind} {self.owner} 0x{self.start:X}..0x{self.end:X} (size 0x{self.size:X}){pad}{soft}"


@dataclass(frozen=True, slots=True)
class Param:
    name: str
    type: TypeRef

    @property
    def is_reference(self) -> bool:
        return self.type.is_reference

    def __str__(self) -> str:
        return f"{self.type} {self.name}".strip()


@dataclass(slots=True)
class Function:
    """One UFunction of a class."""

    name: str
    owner: str
    return_type: TypeRef
    params: tuple[Param, ...]
    offset: int
    flags_raw: str

    @property
    def flags(self) -> tuple[str, ...]:
        return tuple(f for f in self.flags_raw.split("|") if f)

    def has_flag(self, flag: str) -> bool:
        return flag in self.flags

    @property
    def signature(self) -> str:
        return f"{self.return_type} {self.name}({', '.join(str(p) for p in self.params)})"

    def __int__(self) -> int:
        return self.offset

    def __index__(self) -> int:
        return self.offset

    def __str__(self) -> str:
        return f"{self.signature} @ 0x{self.offset:X}"


@dataclass(slots=True)
class EnumDef:
    """A UEnum: name, underlying integer type, and ordered ``name -> value`` map."""

    name: str
    underlying_type: str
    values: Namespace[int]

    def __getattr__(self, name: str) -> int:
        if name.startswith("_"):  # never resolve private/dunder names against enumerators
            raise AttributeError(name)
        try:
            return self.values[name]
        except KeyError as exc:
            raise AttributeError(f"enum {self.name}: {exc}") from None

    def __getitem__(self, name: str) -> int:
        return self.values[name]

    def __contains__(self, name: object) -> bool:
        return name in self.values

    def __iter__(self) -> Iterator[tuple[str, int]]:
        return iter(self.values.items())

    def __len__(self) -> int:
        return len(self.values)

    def name_of(self, value: int) -> str | None:
        """First enumerator name with this value, or ``None``."""
        for name, v in self.values.items():
            if v == value:
                return name
        return None

    def __str__(self) -> str:
        return f"enum {self.name} : {self.underlying_type} ({len(self.values)} values)"


@dataclass(slots=True, eq=False)
class Struct:
    """A UClass or UScriptStruct (both share one layout in Dumpspace)."""

    name: str
    kind: TypeKind
    size: int
    parents: tuple[str, ...]
    own_members: Namespace[Member]
    functions: Namespace[Function] = field(default_factory=lambda: EMPTY)
    _dump: Dump | None = field(default=None, repr=False)
    _members_cache: Namespace[Member] | None = field(default=None, repr=False)
    _functions_cache: Namespace[Function] | None = field(default=None, repr=False)

    # -- hierarchy ------------------------------------------------------------

    @property
    def is_class(self) -> bool:
        return self.kind is TypeKind.CLASS

    @property
    def parent_name(self) -> str | None:
        return self.parents[0] if self.parents else None

    @property
    def parent(self) -> Struct | None:
        return self._lookup(self.parent_name) if self.parents else None

    def ancestors(self) -> Iterator[Struct]:
        """Parents in order, most-derived first. Names missing from the dump are skipped."""
        for name in self.parents:
            found = self._lookup(name)
            if found is not None:
                yield found

    def is_subclass_of(self, name: str) -> bool:
        return name in self.parents or any(p.endswith("::" + name) for p in self.parents)

    def _lookup(self, name: str | None) -> Struct | None:
        if name is None or self._dump is None:
            return None
        return self._dump.find_struct(name)

    def _inherited(self, table: Callable[[Struct], Namespace[_V]], what: str) -> Namespace[_V]:
        """Merge ``table`` over the ancestors; the most-derived declaration wins."""
        if not self.parents:
            return table(self)
        data: dict[str, _V] = {}
        for ancestor in reversed(list(self.ancestors())):
            data.update(table(ancestor))
        data.update(table(self))
        return Namespace(data, label=f"{what} of {self.name}")

    def _declared(self, name: str, table: Callable[[Struct], Namespace[_V]]) -> tuple[_V, Struct] | None:
        """First struct (self, then ancestors) whose own ``table`` has ``name``."""
        own = table(self)
        if name in own:
            return own[name], self
        for ancestor in self.ancestors():
            t = table(ancestor)
            if name in t:
                return t[name], ancestor
        return None

    # -- members --------------------------------------------------------------

    @property
    def members(self) -> Namespace[Member]:
        """All members including inherited ones; the most-derived declaration wins."""
        cached = self._members_cache
        if cached is not None:
            return cached
        merged = self._inherited(_OWN_MEMBERS, "members")
        self._members_cache = merged
        return merged

    def find_member(self, name: str) -> tuple[Member, Struct] | None:
        """Return ``(member, declaring struct)`` walking the inheritance chain."""
        return self._declared(name, _OWN_MEMBERS)

    # -- functions ------------------------------------------------------------

    @property
    def all_functions(self) -> Namespace[Function]:
        """Own plus inherited functions; the most-derived declaration wins."""
        cached = self._functions_cache
        if cached is not None:
            return cached
        merged = self._inherited(_FUNCTIONS, "functions")
        self._functions_cache = merged
        return merged

    def find_function(self, name: str) -> tuple[Function, Struct] | None:
        """Return ``(function, declaring struct)`` walking the inheritance chain."""
        return self._declared(name, _FUNCTIONS)

    # -- attribute-style access (members first, then functions) ---------------

    def __getattr__(self, name: str) -> Member | Function:
        if name.startswith("_"):  # guards against recursion if a slot is unset (copy/pickle)
            raise AttributeError(name)
        member = self.members.get(name)
        if member is not None:
            return member
        func = self.all_functions.get(name)
        if func is not None:
            return func
        raise AttributeError(f"{self.name} has no member or function {name!r}")

    def __getitem__(self, name: str) -> Member | Function:
        try:
            return self.members[name]
        except KeyError:
            pass
        try:
            return self.all_functions[name]
        except KeyError:
            raise KeyError(f"{self.name} has no member or function {name!r}") from None

    def __contains__(self, name: object) -> bool:
        return name in self.members or name in self.all_functions

    def __dir__(self) -> list[str]:
        names = set(object.__dir__(self))
        names.update(k for k in self.members if k.isidentifier())
        names.update(k for k in self.all_functions if k.isidentifier())
        return sorted(names)

    def __repr__(self) -> str:
        kw = "class" if self.is_class else "struct"
        base = f" : {self.parent_name}" if self.parents else ""
        return f"<{kw} {self.name}{base} size=0x{self.size:X} members={len(self.own_members)}>"

    __str__ = __repr__
