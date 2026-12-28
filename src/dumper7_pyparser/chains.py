"""Pointer chains: describe how to reach a member in memory, using only the dump.

This is an opt-in query layer over :class:`~dumper7_pyparser.Dump`. It never reads
memory. A :class:`Chain` is data (ordered :class:`Hop` steps) plus a rendered
string; walk it with whatever memory reader you use::

    from dumper7_pyparser.chains import chain, find_paths

    c = chain(dump, "GWorld.PersistentLevel.Actors[0]")
    c.offsets      # [0x591F8F8, 0x30, 0x98, 0x0]  (module-relative, Cheat-Engine style)
    print(c.render())

    for route in find_paths(dump, "GWorld", "APlayerController"):
        print(route.path)

Offsets contract for ``Chain.offsets``::

    addr = base                      # module image base, or an instance address
    for off in offsets[:-1]:
        addr = read_pointer(addr + off)
    result = addr + offsets[-1]      # address OF the final member

If ``result_is_pointer`` the final member is itself a pointer: read it once more
to reach the object it points at.

``Chain.handles`` lists the pointer reads whose 8 bytes are a GObjects handle (a weak, soft or lazy pointer) and not
an address; such a hop exists only when :func:`chain` is called with ``handles=True``, so a caller that walks
``offsets`` alone never reads handle bytes as an address.

A last path element ``@0x04:float`` names a raw type at a byte offset in a struct the dump
gives no members for (see :func:`chain`). ``@0x7A0:ptr`` names an unreflected pointer, which a path may continue
through: ``@0x7A0:ptr(UFoo)`` casts the pointee to the class ``UFoo`` (its members follow), a bare ``@0x7A0:ptr`` leads
into untyped memory where only raw segments follow. Its hop has ``deref`` true and ``Hop.raw == "ptr"``; with a cast
``Hop.cast`` is the class, without one the type is ``void*``.

With ``typed=True`` a raw segment may name any type the dump can size, ``@0x2B8:TArray<AActor*>[2](APawn)``: from
there on it walks like a member of that type. Its hop has ``Hop.raw`` set to the type's text (see :func:`chain`).

Index steps cover fixed C arrays, ``TArray`` and the sparse containers ``TSet``/``TMap``
(``Map[3].Value``; see :func:`chain`); their strides need type alignments, which the
dump does not record and :func:`alignment` reconstructs.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

from ._namespace import _MISSING, Namespace
from .models import EnumDef, Member, Struct
from .types import HANDLE_FAMILIES, PLAIN_DEREF_FAMILIES, SYNTHETIC_TYPES, TypeKind, TypeRef, compact_text

if TYPE_CHECKING:
    from .dump import Dump

__all__ = ["HANDLE_FAMILIES", "PLAIN_DEREF_FAMILIES", "RAW_POINTER", "RAW_TYPES", "SIMD_ALIGNED", "SPARSE_CONTAINERS", "Chain", "ChainError",
           "Hop", "PairLayout", "alignment", "chain", "element_size", "find_paths", "pair_layout", "pair_struct", "parse_path", "raw_cast",
           "raw_parts", "raw_segment", "set_element_layout"]


class ChainError(LookupError):
    """A path cannot be described from the dump (unknown name, bad index, opaque type, ...)."""


# Sizes of primitives the dump names but never defines. Anything else must come
# from the dump (struct sizes, enum underlying types, the size its members give a
# type) or be a pointer. FName is deliberately absent: its size differs between
# engine builds (8 or 12 bytes), so it is taken from the dump's own FName members.
PRIMITIVE_SIZES: dict[str, int] = {
    "bool": 1, "char": 1, "int8": 1, "uint8": 1,
    "int16": 2, "uint16": 2,
    "int32": 4, "uint32": 4, "float": 4,
    "int64": 8, "uint64": 8, "double": 8,
    "FString": 16,  # TArray<wchar_t>: pointer + num + max
    "FUtf8StrProperty_": 16, "FAnsiStrProperty_": 16,  # TArray<char> headers, like FString
}

_STRING_HEADERS = frozenset({"FString", "FUtf8StrProperty_", "FAnsiStrProperty_"})   # sized by PRIMITIVE_SIZES, never raw reading types

# Friendly names for the globals Dumper-7 writes to OffsetsInfo.json.
GLOBAL_ALIASES: dict[str, str] = {
    "GWorld": "OFFSET_GWORLD",
    "GObjects": "OFFSET_GOBJECTS",
    "GNames": "OFFSET_GNAMES",
}

# What lives at each global. GWorld is a UWorld* (so the root hop dereferences);
# the others are inline engine-internal objects that dumps normally do not define.
GLOBAL_TYPES: dict[str, TypeRef] = {
    "OFFSET_GWORLD": TypeRef("UWorld", TypeKind.CLASS, "*"),
    "OFFSET_GOBJECTS": TypeRef("FUObjectArray", TypeKind.STRUCT),
    "OFFSET_GNAMES": TypeRef("FNamePool", TypeKind.STRUCT),
}

_NAME = r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*"
_INDEX = r"(?:\[([0-9]{1,10})\])?"       # ASCII digits, and few enough that int() takes them
_TOKEN_RE = re.compile(rf"({_NAME}){_INDEX}(?:\(({_NAME})\))?")
_RAW_RE = re.compile(rf"@(0[xX][0-9A-Fa-f]{{1,8}}|[0-9]{{1,10}}):([A-Za-z0-9_]+)(?:\(({_NAME})\))?")

# The readings a raw offset segment (``@0x04:float``) can name: the dump's own primitive names, case-sensitive.
RAW_TYPES: tuple[str, ...] = ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
                              "float", "double")

# The raw reading that is a pointer, ``@0x7A0:ptr``: not a member of RAW_TYPES (it has no primitive size, and a path may
# continue through it, with an optional class cast, ``@0x7A0:ptr(UFoo)``).
RAW_POINTER = "ptr"

# Typed raw segments (``typed=True``): ``@off:Type[index](Cast)``, ``Type := Name | Name<Arg, ...>``, ``Arg := Type["*"]``.
# A top-level ``*`` is parsed too, so that it can be refused by name.
_TYPED_RE = re.compile(r"@(0[xX][0-9A-Fa-f]{1,8}|[0-9]{1,10}):(.*)")
_NAME_RE = re.compile(_NAME)
_COMMA_RE = re.compile(r", *")
_SUFFIX_RE = re.compile(rf"{_INDEX}(?:\(({_NAME})\))?")
_MAX_TYPE_DEPTH = 16                     # nesting of template arguments; bounds the recursion on hostile text

# Template arguments per template name; every other name takes none.
_TEMPLATE_ARITY: dict[str, int] = {
    "TArray": 1, "TSet": 1, "TMap": 2, "TPair": 2, "TSubclassOf": 1, "TScriptInterface": 1, "TWeakObjectPtr": 1,
    "TSoftObjectPtr": 1, "TSoftClassPtr": 1, "TLazyObjectPtr": 1, "TOptional": 1, "TFieldPath": 1,
}

# Templates whose object a runtime check verifies by its class, so a typed segment takes only a class pointer in them.
_CLASS_ARGUMENT_TEMPLATES = frozenset({"TSubclassOf", "TScriptInterface", "TWeakObjectPtr", "TSoftObjectPtr", "TSoftClassPtr",
                                       "TLazyObjectPtr"})

# Synthetic structs whose members are their template arguments.
_ARGUMENT_STRUCTS = ("TPair", "TOptional")

# Sizes of a typed segment the dump cannot size because none of its members has that type (64-bit layouts).
_TYPED_FALLBACK_SIZES: dict[str, int] = {"TArray": 16, "TWeakObjectPtr": 8}

# Owner of a raw hop in memory no struct describes (behind an uncast raw pointer).
_UNTYPED_OWNER = "<untyped memory>"


# -- data ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Hop:
    """One memory step: add ``offset`` to the current address; ``type`` lives there."""

    label: str
    offset: int
    type: TypeRef
    deref: bool
    member: Member | None = None
    index: int | None = None
    stride: int | None = None
    note: str = ""
    cast: Struct | None = None      # the pointer was re-typed to this subclass (a plain pointer's ``type`` already says so).
                                    # On a raw pointer hop it is no re-typing of a declared type: there is none, the target is any
                                    # class of the dump and nothing checked it; a runtime guard must verify the object is of that class.
    via: str | None = None          # None: ``deref`` reads an address. "weak" / "soft" / "soft_class" / "lazy": it reads a handle
    raw: str | None = None          # a raw segment's reading: the scalar type name, "ptr" for a raw pointer, or with ``typed`` the
                                    # type's text ("FVector", "TArray<AActor*>"); None for a member hop.
                                    # Set on the raw hop itself only: the hops after it (members, elements) are ordinary, so scan
                                    # every hop (or use ``Chain.through_raw`` / ``through_raw_pointer``), not the last one. On a
                                    # cast raw pointer ``type`` and ``cast`` are authoritative: ``member.type`` stays ``void*`` and
                                    # ``member.owner`` is "<untyped memory>" behind an uncast pointer (not a struct name).

    def describe(self) -> str:
        text = f"+0x{self.offset:X}".ljust(8) + f" {self.label} : {self.type}"
        if self.index is not None and self.stride is not None:
            text += f"  (index {self.index} x {self.stride})"
        if self.note:
            text += f"  -> {self.note}"
        elif self.deref:
            text += f"  -> deref via {self.via} handle" if self.via else "  -> deref"
        return text


@dataclass(frozen=True, slots=True)
class Chain:
    """An ordered list of hops from a base to a member. See the module docstring for the contract."""

    path: str
    base: str  # "module" (rooted at an OffsetsInfo global) or "object" (rooted at a struct instance)
    root_name: str
    root: Struct | None
    hops: tuple[Hop, ...]

    @property
    def result_type(self) -> TypeRef:
        return self.hops[-1].type

    @property
    def result_is_pointer(self) -> bool:
        return self.hops[-1].deref

    @property
    def through_raw(self) -> bool:
        """True when a hop other than the last is raw (``Hop.raw`` set): the value's address depends on a reading the
        dump does not reflect. A path that merely ends on a raw segment is false."""
        return any(hop.raw is not None for hop in self.hops[:-1])

    @property
    def through_raw_pointer(self) -> bool:
        """True when a pointer or handle that lies in unreflected bytes is followed before the last hop: a raw pointer
        (``Hop.raw == "ptr"``), a typed raw hop that dereferences (``TArray<..>[i]``, ``TWeakObjectPtr<..>``, ...), or
        a pointer member of a struct a typed segment named. The value is read through it and nothing verifies it. A
        path that merely ends on one is false."""
        first = next((i for i, hop in enumerate(self.hops) if hop.raw is not None), len(self.hops))
        return any(hop.deref for hop in self.hops[first:-1])

    @property
    def offsets(self) -> list[int]:
        """Cheat-Engine style offsets: every entry but the last ends in a pointer read."""
        return self._reads()[0]

    @property
    def handles(self) -> tuple[int, ...]:
        """The positions in :attr:`offsets` whose pointer read yields a handle, not an address.

        ``k`` is in ``handles`` when the 8 bytes read at ``addr + offsets[k]`` are the first 8 bytes of a weak, soft,
        soft-class or lazy pointer: ``(int32 object index, int32 serial)``, to resolve through GObjects instead of
        reading them as an address. For ``k < len(offsets) - 1`` that read is the one the walk makes; ``k ==
        len(offsets) - 1`` appears when the chain ends on a handle member, the read the caller makes because
        :attr:`result_is_pointer` is true. Ascending; ``()`` for every chain made without ``handles=True``.
        """
        return self._reads()[1]

    def _reads(self) -> tuple[list[int], tuple[int, ...]]:
        out: list[int] = []
        handles: list[int] = []
        acc = 0
        last = len(self.hops) - 1
        for i, hop in enumerate(self.hops):
            acc += hop.offset
            if hop.deref and i < last:
                if hop.via is not None:
                    handles.append(len(out))
                out.append(acc)
                acc = 0
        if self.hops[-1].deref and self.hops[-1].via is not None:
            handles.append(len(out))
        out.append(acc)
        return out, tuple(handles)

    def render(self) -> str:
        head = "[module base]" if self.base == "module" else f"[{self.root_name} instance]"
        lines = [self.path, "  " + head]
        lines.extend("  " + hop.describe() for hop in self.hops)
        lines.append("  offsets: [" + ", ".join(f"0x{o:X}" for o in self.offsets) + "]")
        return "\n".join(lines)

    def __str__(self) -> str:
        return f"{self.path}: " + " -> ".join(f"0x{o:X}" for o in self.offsets) + f"  ({self.result_type})"


# -- parsing ---------------------------------------------------------------------------


class _TypeExpr(NamedTuple):
    """A type as a typed segment writes it, before the dump is asked what its names mean."""

    name: str
    args: tuple[_TypeExpr, ...]
    pointer: bool


class _TypedSegment(NamedTuple):
    offset: int
    type: _TypeExpr
    slot: int | None                     # the ``[index]``
    cast: str | None


def _expr_text(expr: _TypeExpr) -> str:
    """The canonical text of ``expr``: no spaces, so it parses back to ``expr``."""
    args = f"<{','.join(map(_expr_text, expr.args))}>" if expr.args else ""
    return f"{expr.name}{args}{'*' if expr.pointer else ''}"


def _scan_type(text: str, pos: int = 0, depth: int = 0) -> tuple[_TypeExpr, int] | None:
    """The type that starts at ``text[pos]`` and the position after it; ``None`` when none does."""
    m = _NAME_RE.match(text, pos)
    if m is None or depth > _MAX_TYPE_DEPTH:
        return None
    pos = m.end()
    args: list[_TypeExpr] = []
    if text.startswith("<", pos):
        pos += 1
        while True:
            found = _scan_type(text, pos, depth + 1)
            if found is None:
                return None
            args.append(found[0])
            pos = found[1]
            if text.startswith(">", pos):
                break
            comma = _COMMA_RE.match(text, pos)
            if comma is None:
                return None
            pos = comma.end()
        pos += 1
    pointer = text.startswith("*", pos)
    return _TypeExpr(m.group(), tuple(args), pointer), pos + pointer


def _raw_offset(text: str) -> int | None:
    """The offset a segment writes, hex or decimal; ``None`` over 32 bits."""
    offset = int(text, 0 if text[:2] in ("0x", "0X") else 10)
    return offset if offset <= 0xFFFFFFFF else None


def _typed_segment(token: str) -> _TypedSegment | None:
    """``token`` as a typed raw segment, syntax only; ``None`` when it is none.

    A scalar of :data:`RAW_TYPES` takes no index and no cast and ``ptr`` no index, as without ``typed``. A top-level
    ``*`` is returned (``type.pointer``) for the caller to refuse.
    """
    m = _TYPED_RE.fullmatch(token)
    if m is None:
        return None
    offset, rest = _raw_offset(m.group(1)), m.group(2)
    scanned = _scan_type(rest)
    if offset is None or scanned is None:
        return None
    expr, end = scanned
    tail = _SUFFIX_RE.fullmatch(rest, end)
    if tail is None:
        return None
    index, cast = None if tail.group(1) is None else int(tail.group(1)), tail.group(2)
    if not expr.args and not expr.pointer:
        if expr.name in RAW_TYPES and (index is not None or cast is not None):
            return None
        if expr.name == RAW_POINTER and index is not None:
            return None
    return _TypedSegment(offset, expr, index, cast)


def _pointer_refusal(text: str) -> ChainError:
    return ChainError(f"bad raw type {text!r}: a top-level '*' is not a raw type; name a raw pointer "
                      f"@offset:{RAW_POINTER}({text.rstrip('*')})")


def raw_segment(offset: int, type: str, cast: str | None = None, *, typed: bool = False) -> str:
    """The canonical raw offset segment, ``@0x{offset:02X}:{type}``: ``raw_segment(4, "float")`` is ``"@0x04:float"``.

    Put it last in a path (``Opaque[0].Value.@0x04:float``) to name ``type`` at ``offset`` bytes into a struct or
    class the dump gives no members for (see :func:`chain`). ``type`` ``"ptr"`` (:data:`RAW_POINTER`) names a
    pointer, which a path may continue through; only it takes a ``cast``, a class name:
    ``raw_segment(0x7A0, "ptr", "UFoo")`` is ``"@0x7A0:ptr(UFoo)"``.

    With ``typed`` any type text of :func:`chain`'s typed grammar is taken, written canonically (no spaces), with or
    without a ``cast``. Only the syntax is checked; whether the dump knows and can size the type is :func:`chain`'s say.
    """
    takes_cast = type == RAW_POINTER
    if typed and type not in RAW_TYPES and type != RAW_POINTER:
        scanned = _scan_type(type)
        if scanned is None or scanned[1] != len(type):
            raise ChainError(f"bad raw type {type!r} (expected Name or Name<Arg, ...>)")
        if scanned[0].pointer:
            raise _pointer_refusal(type)
        type, takes_cast = _expr_text(scanned[0]), True
    elif type not in RAW_TYPES and type != RAW_POINTER:
        raise ChainError(f"bad raw type {type!r} (expected one of {', '.join(RAW_TYPES)}, {RAW_POINTER})")
    if not 0 <= offset <= 0xFFFFFFFF:
        raise ChainError(f"bad raw offset {offset}: expected 0 to 0xFFFFFFFF")
    if cast is None:
        return f"@0x{offset:02X}:{type}"
    if not takes_cast:
        raise ChainError(f"a raw {type} segment takes no cast: only {RAW_POINTER} does ({raw_segment(offset, RAW_POINTER, 'UClass')})")
    if re.fullmatch(_NAME, cast) is None:
        subject = "a raw pointer" if type == RAW_POINTER else f"raw {type}"
        raise ChainError(f"bad cast {cast!r} for {subject}: not a valid class name (identifiers joined by '::')")
    return f"@0x{offset:02X}:{type}({cast})"


def raw_parts(token: str, *, typed: bool = False) -> tuple[int, str] | None:
    """``(offset, type)`` of a raw segment such as ``@0x04:float`` (hex or decimal offset), else ``None``.

    ``None`` for anything :func:`parse_path` would not take as a raw segment: a normal name, a type outside
    :data:`RAW_TYPES` and not ``ptr``, an offset over 32 bits, a cast on anything but ``ptr``. A pointer token,
    ``@0x7A0:ptr`` or ``@0x7A0:ptr(UFoo)``, gives ``(0x7A0, "ptr")``; :func:`raw_cast` gives its cast.

    With ``typed`` a typed segment, with or without ``[index]`` and ``(Cast)``, gives ``(offset, canonical type)``.
    """
    if typed:
        segment = _typed_segment(token)
        if segment is None or segment.type.pointer:
            return None
        return segment.offset, _expr_text(segment.type)
    m = _RAW_RE.fullmatch(token)
    if m is None or (m.group(2) not in RAW_TYPES and m.group(2) != RAW_POINTER):
        return None
    if m.group(3) is not None and m.group(2) != RAW_POINTER:
        return None
    offset = _raw_offset(m.group(1))
    if offset is None:
        return None
    return offset, m.group(2)


def raw_cast(token: str, *, typed: bool = False) -> str | None:
    """The class name of a raw pointer token, ``raw_cast("@0x7A0:ptr(UFoo)") == "UFoo"``; ``None`` for no cast or
    anything that is not a raw pointer segment. With ``typed``, the cast of any typed segment that has one."""
    if typed:
        segment = _typed_segment(token)
        return segment.cast if segment is not None and not segment.type.pointer else None
    parts = raw_parts(token)
    if parts is None or parts[1] != RAW_POINTER:
        return None
    m = _RAW_RE.fullmatch(token)
    return m.group(3) if m is not None else None


def parse_path(path: str, *, typed: bool = False) -> list[tuple[str, int | None, str | None]]:
    """Split ``"A.B[3](D).C"`` into ``[("A", None, None), ("B", 3, "D"), ("C", None, None)]``:
    one ``(name, index, cast)`` per element.

    Names may contain ``::`` (package prefixes, or the ``Owner::Member`` form). ``(D)``
    re-types the pointer the element holds as its subclass ``D`` (see :func:`chain`).

    A raw offset segment, ``@0x04:float``, comes back as ``(canonical, None, None)`` with the
    canonical text of :func:`raw_segment`; it takes no index and no cast. A raw pointer,
    ``@0x7A0:ptr(UFoo)``, comes back like a member with a cast: ``("@0x7A0:ptr", None, "UFoo")``. With ``typed`` a
    typed segment comes back like a member too: ``("@0x10:TArray<AActor*>", 2, "APawn")``.
    """
    pieces = path.strip().split(".")
    tokens: list[tuple[str, int | None, str | None]] = []
    for piece in pieces:
        if typed and piece.startswith("@"):
            segment = _typed_segment(piece)
            if segment is None:
                raise ChainError(f"bad path element {piece!r} in {path!r}: a typed raw segment is @<offset>:<type>[index](Cast) with "
                                 f"the offset hex (0x4) or decimal, at most 32 bits, and the type Name or Name<Arg, ...>; a scalar "
                                 f"takes no index or cast, {RAW_POINTER} no index")
            text = _expr_text(segment.type)
            if segment.type.pointer:
                raise _pointer_refusal(text)
            tokens.append((raw_segment(segment.offset, text, typed=True), segment.slot, segment.cast))
            continue
        raw = raw_parts(piece)
        if raw is not None:
            tokens.append((raw_segment(*raw), None, raw_cast(piece)))
            continue
        m = _TOKEN_RE.fullmatch(piece)
        if not m and piece.startswith("@"):
            raise ChainError(f"bad path element {piece!r} in {path!r}: a raw segment is @<offset>:<type> with the offset hex "
                             f"(0x4) or decimal, at most 32 bits, and the type one of RAW_TYPES ({', '.join(RAW_TYPES)}) "
                             f"or {RAW_POINTER}; only {RAW_POINTER} takes a cast, @<offset>:{RAW_POINTER}(Class)")
        if not m:
            raise ChainError(f"bad path element {piece!r} in {path!r} (expected Name, Name[index], Name(Cast) or @offset:type)")
        tokens.append((m.group(1), int(m.group(2)) if m.group(2) is not None else None, m.group(3)))
    if not tokens:
        raise ChainError("empty path")
    return tokens


def _enum_size(dump: Dump, ref: TypeRef) -> int | None:
    """Size of the enum's underlying primitive; ``None`` when the dump lacks the enum or the type.

    Dumper-7 takes the underlying type from the enum's values, which need not be the size a property of it has: see
    :func:`element_size`, which asks the members first.
    """
    enum = dump.enums.get(ref.name)
    if enum is not None and enum.underlying_type in PRIMITIVE_SIZES:
        return PRIMITIVE_SIZES[enum.underlying_type]
    return None


def element_size(dump: Dump, ref: TypeRef, pointer_size: int = 8) -> int:
    """Byte size of one ``ref`` value, for array strides.

    Pointers, structs the dump defines and primitives are exact. An enum takes the size the
    dump's own members of it agree on, else (none, or they disagree) its underlying type. Any
    other type (``FName``, ``FText``, ``TSubclassOf<...>``, ...) takes the size the dump's own
    members of that type agree on, see
    :meth:`Dump.observed_size`. ``TOptional<T>`` takes the size of that exact type
    (:meth:`Dump.observed_size_of`) and raises ``ChainError`` when no member of the dump has it;
    ``FDelegateProperty_`` and ``TFieldPath`` take their synthetic struct's size when ``type_of`` serves one.
    """
    if ref.is_pointer:
        return pointer_size
    if ref.name in SYNTHETIC_TYPES and ref.name != "TPair":
        if ref.name == "TOptional" and ref.sub_types:       # sized per full type: the name-keyed size mixes every T
            size = dump.observed_size_of(ref)
            if size:
                return size
            raise ChainError(f"unknown element size for {ref}: no member of the dump has exactly this type")
        defined = dump.type_of(ref)
        if isinstance(defined, Struct):
            return defined.size
    if ref.kind in (TypeKind.CLASS, TypeKind.STRUCT):
        defined = dump.type_of(ref)
        if isinstance(defined, Struct):
            return defined.size
    if ref.name in PRIMITIVE_SIZES and not ref.sub_types:
        return PRIMITIVE_SIZES[ref.name]
    if ref.kind is TypeKind.ENUM:
        size = dump.observed_size(ref.name) or _enum_size(dump, ref)
        if size:
            return size
    observed = dump.observed_size(ref.name)
    if observed:
        return observed
    raise ChainError(f"unknown element size for {ref}")


# -- sparse containers (TSet / TMap) --------------------------------------------------

# Containers whose elements live in a TSparseArray: ``TSet<T>`` and ``TMap<K, V>`` (a
# TSet of ``TPair<K, V>``). Both are 80 bytes with the element data pointer at +0, like a
# TArray, so an index step is the same two hops. Which slots are live is not in the dump:
# the allocation bit array at +0x10 (inline words; at the pointer at +0x20 when MaxBits >
# 128) says, and ``Num - NumFreeIndices`` (+0x08, +0x34) counts them.
SPARSE_CONTAINERS: tuple[str, ...] = ("TMap", "TSet")

# Engine types declared ``alignas(16)`` (SIMD): the dump's members cannot reveal that, so
# their structs, and every struct holding one, are raised to 16 here.
SIMD_ALIGNED: dict[str, int] = {
    name: 16
    for base in ("FQuat", "FVector4", "FPlane")
    for name in (base, base + "4f", base + "4d")
} | {
    "FMatrix": 16, "FMatrix44f": 16, "FMatrix44d": 16,
    "FTransform": 16, "FTransform3f": 16, "FTransform3d": 16,
}


def _round_up(n: int, align: int) -> int:
    return (n + align - 1) // align * align


def _pow2_dividing(n: int) -> int:
    """The largest power of two that divides ``n`` (1 for 0)."""
    return n & -n if n > 0 else 1


def alignment(dump: Dump, ref: TypeRef, pointer_size: int = 8, _seen: frozenset[str] = frozenset()) -> int:
    """Alignment of one ``ref`` value, as the engine's compiler lays it out.

    Pointers and primitives are exact; an enum aligns to its :func:`element_size`, and to 1 when the dump does not
    say its underlying type. A struct the dump defines takes the largest
    alignment of its members (recursively), raised to 16 for the SIMD types in
    ``SIMD_ALIGNED`` and the structs that hold them. Any other type (``FName``, ``FText``,
    ``TSubclassOf<...>``, ``TWeakObjectPtr<...>``, ...) takes what the offsets of the
    dump's own members of that type reveal, see :meth:`Dump.observed_alignment`, or the
    largest power of two dividing its observed size. ``TOptional<T>`` aligns as ``T``. Raises ``ChainError`` for a type the
    dump never mentions.
    """
    if ref.is_pointer:
        return pointer_size
    if ref.is_pair:
        return pair_layout(dump, ref.sub_types[0], ref.sub_types[1], pointer_size).align
    if ref.name == "TOptional" and ref.sub_types:           # the value comes first; the set flag is a byte
        return alignment(dump, ref.sub_types[0], pointer_size, _seen)
    if ref.name in SIMD_ALIGNED and not ref.sub_types:
        return SIMD_ALIGNED[ref.name]
    if ref.name in PRIMITIVE_SIZES and not ref.sub_types:
        return 8 if ref.name in _STRING_HEADERS else PRIMITIVE_SIZES[ref.name]   # pointer + two int32
    if ref.kind is TypeKind.ENUM:
        return 1 if _enum_size(dump, ref) is None else min(_pow2_dividing(element_size(dump, ref, pointer_size)), 8)
    if ref.kind in (TypeKind.CLASS, TypeKind.STRUCT) and not ref.sub_types:
        defined = dump.type_of(ref)
        if isinstance(defined, Struct):
            if defined.name in _seen:
                return 1
            seen = _seen | {defined.name}
            align = 1
            for member in defined.members.values():
                if member.bit_offset is not None:
                    continue
                try:
                    align = max(align, alignment(dump, member.type, pointer_size, seen))
                except ChainError:
                    continue                      # an unsized member cannot raise the alignment
            if align == 1 and not defined.members:
                align = min(_pow2_dividing(defined.size), 8)
            return align
    observed = dump.observed_alignment(ref.name)
    if observed:
        return observed
    size = dump.observed_size(ref.name)
    if size:
        return min(_pow2_dividing(size), 8)
    raise ChainError(f"unknown alignment for {ref}")


@dataclass(frozen=True, slots=True)
class PairLayout:
    """Where ``Key`` and ``Value`` sit inside a ``TPair<K, V>`` (a TMap slot's payload)."""

    key_size: int
    key_align: int
    value_offset: int
    value_size: int
    value_align: int
    size: int
    align: int


def pair_layout(dump: Dump, key: TypeRef, value: TypeRef, pointer_size: int = 8) -> PairLayout:
    """Layout of ``TPair<key, value>``: ``Key`` at 0, ``Value`` at the next offset aligned
    for it, the whole padded to the stricter alignment (the compiler's rule for a struct of
    two fields)."""
    key_size, key_align = element_size(dump, key, pointer_size), alignment(dump, key, pointer_size)
    value_size, value_align = element_size(dump, value, pointer_size), alignment(dump, value, pointer_size)
    value_offset = _round_up(key_size, value_align)
    align = max(key_align, value_align)
    return PairLayout(key_size, key_align, value_offset, value_size, value_align, _round_up(value_offset + value_size, align), align)


def pair_struct(dump: Dump, key: TypeRef, value: TypeRef, pointer_size: int = 8) -> Struct:
    """The synthetic ``TPair<key, value>`` struct a TMap slot holds; see :meth:`Dump.pair_struct`."""
    return dump.pair_struct(key, value, pointer_size)


def set_element_layout(dump: Dump, elem: TypeRef, pointer_size: int = 8) -> tuple[int, int, int]:
    """``(size, align, stride)`` of a ``TSet``/``TMap`` slot holding ``elem``.

    A slot is ``TSetElement<T> { T Value; int32 HashNextId; int32 HashIndex; }``: the
    two hash fields follow the value at the next multiple of 4 and the whole is padded to
    the value's alignment (the sparse array's free-list link, two int32, never exceeds
    it). ``size`` is the value's own size, the stride the distance between slots. For a
    ``TMap`` pass ``TypeRef.pair(K, V)``.
    """
    size = element_size(dump, elem, pointer_size)
    align = alignment(dump, elem, pointer_size)
    stride = _round_up(_round_up(size, 4) + 8, max(align, 4))
    return size, align, stride


# -- walking ----------------------------------------------------------------------------


def _global_key(name: str) -> str | None:
    if name in GLOBAL_ALIASES:
        return GLOBAL_ALIASES[name]
    if name.startswith("OFFSET_"):
        return name
    return None


def _struct_for(dump: Dump, ref: TypeRef) -> Struct | None:
    found = dump.type_of(ref)
    return found if isinstance(found, Struct) else None


def _resolve_root(
    dump: Dump, tokens: list[tuple[str, int | None, str | None]]
) -> tuple[str, str, Hop | None, Struct | None, TypeRef | None, list[Any]]:
    """Return ``(base, root_name, root_hop, cursor_struct, cursor_type, remaining_tokens)``."""
    name, index, cast = tokens[0]
    if cast is not None:
        raise ChainError(f"root {name} cannot be cast: name the class you want as the root instead")
    key = _global_key(name)
    if key is not None:
        if index is not None:
            raise ChainError(f"global {name} cannot be indexed")
        if key not in dump.offsets:
            raise ChainError(f"{key} not present in OffsetsInfo.json")
        ref = GLOBAL_TYPES.get(key, TypeRef("void"))
        hop = Hop(name, dump.offsets[key], ref, ref.is_pointer)
        return "module", name, hop, _struct_for(dump, ref), ref, tokens[1:]

    struct = dump.find_struct(name)
    if struct is not None:
        if index is not None:
            raise ChainError(f"root {name} cannot be indexed")
        return "object", struct.name, None, struct, None, tokens[1:]

    # Owner::Member shorthand, like Dump.resolve()
    owner, sep, member = name.rpartition("::")
    if sep:
        struct = dump.find_struct(owner)
        if struct is not None:
            return "object", struct.name, None, struct, None, [(member, index, None), *tokens[1:]]

    raise ChainError(f"unknown root {name!r}: not a class, struct, or OffsetsInfo global")


def _require_cursor(cursor: Struct | None, cur_type: TypeRef | None, at: str) -> Struct:
    if cursor is not None:
        return cursor
    assert cur_type is not None
    if cur_type.name in ("TArray", "TSet"):
        raise ChainError(f"{at} is {cur_type}; add an index like {at}[0] to reach an element")
    if cur_type.name == "TMap":
        raise ChainError(f"{at} is {cur_type}; add a slot index like {at}[0] to reach its Key/Value pair")
    if cur_type.family == "multicast_delegate":
        raise ChainError(f"{at} is {cur_type}; add an index like {at}[0] to reach a delegate")
    if cur_type.kind in (TypeKind.CLASS, TypeKind.STRUCT):
        raise ChainError(f"cannot descend into {at}: {cur_type.name} is not defined in the dump")
    raise ChainError(f"cannot descend into {at}: {cur_type} is not a class or struct")


def _hop_via(ref: TypeRef, handles: bool) -> tuple[bool, str | None, bool]:
    """``(deref, via, typed_here)`` of a hop whose value has type ``ref``.

    A pointer reads an address. ``TSubclassOf`` and ``TScriptInterface`` also read an address (their first 8 bytes). A
    weak, soft, soft-class or lazy pointer reads a handle, but only with ``handles``; without it the hop is a plain
    value, as before. ``typed_here`` is true when the object the hop leads to is not ``ref`` minus its ``*``
    (see :func:`_pointee`).
    """
    if ref.is_pointer:
        return True, None, False
    family = ref.family
    if family in PLAIN_DEREF_FAMILIES:
        return True, None, True
    if handles and family in HANDLE_FAMILIES:
        return True, family, True
    return False, None, False


def _pointee(dump: Dump, ref: TypeRef, typed_here: bool) -> Struct | None:
    """The struct a hop leads to: the dump's ``UClass`` for ``TSubclassOf`` and ``TSoftClassPtr`` (the pointee is a
    class object, whatever the template argument says), ``UObject`` for ``TScriptInterface`` (an interface is in no
    parent chain), the template argument's class for a weak, soft or lazy pointer, else the struct of ``ref``."""
    if not typed_here:
        return _struct_for(dump, ref)
    family = ref.family
    if family in ("class_ref", "soft_class"):
        return dump.find_struct("UClass")
    if family == "interface":
        return dump.find_struct("UObject")
    return _struct_for(dump, ref.sub_types[0]) if ref.sub_types else None


def _opaque_bound(dump: Dump, last: Hop, cur_type: TypeRef) -> int | None:
    """Bytes a raw segment may span after the member behind ``last``, whose type has no struct to bound it.

    ``None`` when ``last`` is not a value of an undefined type this applies to: a pointer or handle (the pointee has its
    own bounds), a primitive, enum, name, string or container, a type with a definition. The member's size
    bounds it: one element's size for a fixed array, indexed or not (``Arr.@0x04:int32`` means element 0, as
    ``Arr.Field`` does for a defined struct), ``element_size`` for a container element.
    """
    if last.deref or cur_type.is_pointer or last.cast is not None:
        return None
    family = cur_type.family
    if family in HANDLE_FAMILIES or family in ("name", "string", "utf8_string", "ansi_string", "array", "set", "map", "multicast_delegate"):
        return None
    if cur_type.name in PRIMITIVE_SIZES or cur_type.kind is TypeKind.ENUM:
        return None
    member = last.member
    if member is None:
        if last.index is None:
            return None
        try:
            return element_size(dump, cur_type)
        except ChainError:
            return None
    return member.element_size                                   # element 0 of an unindexed fixed array, like a defined struct


def _raw_owner(dump: Dump, name: str, offset: int, size: int, *, hops: list[Hop], cursor: Struct | None,
               cur_type: TypeRef | None, native: bool, at: str) -> str:
    """The owner of the ``size`` bytes a raw segment names at ``offset``, after checking that they fit.

    They are bounded by the opaque member behind ``hops[-1]``, else by the current struct; behind an uncast raw pointer
    (``native``) by nothing.
    """
    if native:
        return _UNTYPED_OWNER
    bound = _opaque_bound(dump, hops[-1], cur_type) if cursor is None and hops and cur_type is not None else None
    if bound is not None:
        if offset + size > bound:
            raise ChainError(f"{at}.{name} reaches byte 0x{offset + size:X} but {at} ({cur_type}) is 0x{bound:X} bytes")
        member = hops[-1].member
        return member.owner if member is not None else str(cur_type)
    struct = _require_cursor(cursor, cur_type, at)
    if offset + size > struct.size:
        raise ChainError(f"{at}.{name} reaches byte 0x{offset + size:X} but {struct.name} is 0x{struct.size:X} bytes")
    return struct.name


def _lookup(namespace: Namespace[Struct] | Namespace[EnumDef], name: str) -> str | None:
    """The key ``name`` names in ``namespace`` (verbatim or a unique ``::`` tail), ``None`` for none."""
    try:
        found = namespace._find(name)            # ``get`` would answer an ambiguous name like a missing one
    except KeyError as exc:
        raise ChainError(str(exc.args[0])) from None
    return None if found is _MISSING else found.name


def _type_ref(dump: Dump, expr: _TypeExpr) -> TypeRef:
    """The :class:`TypeRef` of a typed segment's type, or of a template argument inside it.

    A name is a scalar of :data:`RAW_TYPES`, else a struct, else an enum, else a known family; a class only as a
    pointer; else a name the dump's own member types use. The dump's own ref is returned when it has one with the same
    text, so kind letters match; otherwise each name takes the kind the dump gives it elsewhere.
    """
    name = expr.name
    refs, kinds = dump._member_type_index()
    if name == RAW_POINTER:
        raise ChainError(f"{RAW_POINTER} is not a template argument or a template: a raw pointer segment is "
                         f"@offset:{RAW_POINTER}(Class)")
    arity = _TEMPLATE_ARITY.get(name, 0)
    stars = "*" if expr.pointer else ""
    if arity or expr.args:
        if not arity:
            raise ChainError(f"{name!r} takes no template arguments")
        if len(expr.args) != arity:
            raise ChainError(f"{name} takes {arity} template argument(s), not {len(expr.args)}")
        if expr.pointer:
            raise ChainError(f"{_expr_text(expr)!r}: a pointer to a template is no type the parser reads")
        sub_types = tuple(_type_ref(dump, arg) for arg in expr.args)
        if name in _CLASS_ARGUMENT_TEMPLATES and not (sub_types[0].is_pointer and sub_types[0].kind is TypeKind.CLASS):
            raise ChainError(f"{name} takes a class pointer, such as {name}<UObject*>, not {compact_text(sub_types[0])}")
        built = TypeRef.pair(*sub_types) if name == "TPair" else TypeRef(name, kinds.get(name, TypeKind.DEFAULT), "", sub_types)
    elif expr.pointer:
        key = _lookup(dump.classes, name) or _lookup(dump.structs, name)
        if key is None:
            found = refs.get(name + stars)
            if found is None:
                raise ChainError(f"unknown type name {name!r}: {name}* is a pointer to no class or struct of the dump")
            return found
        target = dump.classes.get(key) or dump.structs[key]
        built = TypeRef(key, target.kind, stars)
    elif name in RAW_TYPES:
        built = TypeRef(name)
    elif (key := _lookup(dump.structs, name)) is not None:
        built = TypeRef(key, TypeKind.STRUCT)
    elif (key := _lookup(dump.enums, name)) is not None:
        built = TypeRef(key, TypeKind.ENUM)
    elif TypeRef(name).family or name in PRIMITIVE_SIZES:
        built = TypeRef(name, kinds.get(name, TypeKind.DEFAULT))
    elif _lookup(dump.classes, name) is not None:
        raise ChainError(f"{name} is a class by value, which no member holds: write {name}* inside a template, "
                         f"or @offset:{RAW_POINTER}({name})")
    elif name in refs:
        return refs[name]
    else:
        raise ChainError(f"unknown type name {name!r}: not a struct, enum or type the dump uses")
    return refs.get(compact_text(built), built)


def _typed_member(dump: Dump, name: str, parts: tuple[int, str], *, hops: list[Hop], cursor: Struct | None,
                  cur_type: TypeRef | None, native: bool, at: str, pointer_size: int) -> Member:
    """The member a typed segment ``name`` (``parts`` is its :func:`raw_parts`) stands for, sized and bounds-checked.

    The member's name is the segment written with the names the dump resolved (``FOnly`` -> ``Pkg::FOnly``).
    """
    offset, text = parts
    scanned = _scan_type(text)
    assert scanned is not None                                   # parse_path canonicalised it
    ref = _type_ref(dump, scanned[0])
    try:
        size = element_size(dump, ref, pointer_size)
    except ChainError as exc:
        size, reason = _TYPED_FALLBACK_SIZES.get(ref.name, 0), str(exc)
    else:
        reason = f"the dump gives {ref} no size"
    if size <= 0:
        raise ChainError(f"{at}.{name}: {ref} cannot be sized ({reason})")
    owner = _raw_owner(dump, name, offset, size, hops=hops, cursor=cursor, cur_type=cur_type, native=native, at=at)
    return Member(raw_segment(offset, compact_text(ref), typed=True), owner, ref, offset, size)


def _raw_hop(dump: Dump, path: str, name: str, raw: tuple[int, str], cast: str | None, *, last: bool, hops: list[Hop],
             cursor: Struct | None, cur_type: TypeRef | None, native: bool, at: str, pointer_size: int) -> tuple[Hop, str]:
    """The hop of the scalar or pointer segment ``name`` (``raw`` is its :func:`raw_parts`), and the new ``at`` text.

    A scalar segment must be ``last`` in the path. Its bytes are bounded as :func:`_raw_owner` says. A ``ptr`` hop has
    ``deref`` true: with ``cast`` it is cast to that class (``Hop.cast``), without one it leads into untyped memory.
    """
    offset, raw_type = raw
    is_ptr = raw_type == RAW_POINTER
    if not is_ptr and not last:
        raise ChainError(f"bad path {path!r}: the raw segment {name} must be the last element")
    size = pointer_size if is_ptr else PRIMITIVE_SIZES[raw_type]
    owner = _raw_owner(dump, name, offset, size, hops=hops, cursor=cursor, cur_type=cur_type, native=native, at=at)
    if not is_ptr:
        ref = TypeRef(raw_type)
        return Hop(name, offset, ref, False, Member(name, owner, ref, offset, size), raw=raw_type), at
    ptr_ref = TypeRef("void", TypeKind.DEFAULT, "*")
    member = Member(name, owner, ptr_ref, offset, size)
    at = f"{at}.{name}"
    if cast is None:
        return Hop(name, offset, ptr_ref, True, member, note="deref into untyped memory", raw=RAW_POINTER), at
    target = dump.find_struct(cast)
    if target is None:
        raise ChainError(f"cannot cast {at} to {cast!r}: not defined in the dump")
    if not target.is_class:
        raise ChainError(f"cannot cast {at} to {target.name}: it is a struct, and only a class can be the target of a raw "
                         f"pointer (what it points at cannot be verified at run time)")
    hop = Hop(name, offset, TypeRef(target.name, target.kind, "*"), True, member, cast=target,
              note=f"deref as {target.name} (raw pointer)", raw=RAW_POINTER)
    return hop, f"{at}({target.name})"


def chain(dump: Dump, path: str, *, pointer_size: int = 8, handles: bool = False, typed: bool = False) -> Chain:
    """Describe the hops needed to reach ``path``, e.g. ``"GWorld.Levels[0].Actors"``.

    Roots: a class/struct name (object-relative chain), ``Owner::Member``, or an
    OffsetsInfo global (``GWorld``, ``OFFSET_GWORLD``, ...; module-relative chain).
    Index steps are supported for fixed C arrays (of values or of object pointers: ``Slots[2].Health``
    indexes, then dereferences), ``TArray``, ``TSet`` and ``TMap``, and for a
    ``FMulticastInlineDelegateProperty_`` member, which indexes like a ``TArray`` of ``FDelegateProperty_``
    (``Multi[0].FunctionName``). A
    ``TSet``/``TMap`` index is the slot in the engine's sparse array (holes included):
    ``Map[3]`` is a ``TPair<K, V>`` with ``.Key`` and ``.Value`` members, ``Set[3]`` the
    element itself; the stride comes from :func:`set_element_layout`. The dump cannot say
    whether a slot is live, the walker must test the container's allocation bits.

    A ``TSubclassOf<X>`` member is a pointer to a class object: the chain descends through it as a plain
    dereference into the dump's ``UClass`` (not ``X``). A ``TScriptInterface<X>`` member is descended the same way
    through its object pointer (its first 8 bytes), into ``UObject`` (not the interface, which is in no parent
    chain). Neither needs ``handles``.

    A weak, soft, soft-class or lazy pointer member (``TWeakObjectPtr<X>``, ``TSoftObjectPtr<X>``,
    ``TSoftClassPtr<X>``, ``TLazyObjectPtr<X>``) holds a handle in its first 8 bytes, an ``(int32 index, int32
    serial)`` pair to resolve through GObjects, not an address. With ``handles=True`` a hop through one is
    allowed: ``deref`` is true, ``via`` names the family, the next member is looked up in ``X`` (``UClass`` for a soft
    class pointer), and the hop is listed in :attr:`Chain.handles`. With the default ``handles=False`` such a
    member is a plain value and descending through it is a ``ChainError``, so a caller that reads ``offsets``
    as addresses can never read handle bytes as one.

    A cast, ``Controller(APlayerController).PlayerCameraManager`` or
    ``Attributes[0](UAttributeSet_Oxygen).Oxygen``, re-types an object pointer as one of
    its subclasses so the walk can continue into members the declared type lacks. The
    cast class must be defined in the dump and be the declared class or derive from it;
    the dump cannot know what the object really is at run time, so the caller must. A cast
    on a ``TSubclassOf`` hop is checked against ``UClass``, on a ``TScriptInterface`` hop against ``UObject``, on a
    handle hop against the template argument; the hop keeps its member's type and records the target in ``cast``.

    A last element ``@0x04:float`` (``@<offset>:<type>``, offset hex or decimal, type one of
    :data:`RAW_TYPES`) names ``type`` at that byte offset inside the struct or class before it,
    for types the dump gives no members. It must fit inside the struct's size, cannot be the
    root, and nothing may follow it; the hop is shaped like a member's, labelled with the
    canonical text of :func:`raw_segment`; after a cast the bounds are the cast target's. It is also
    accepted after a plain member whose type has no definition and no synthetic struct
    (``FOptionalProperty_``, ``FText``, ...; not a primitive, enum, name, string, container or handle
    pointer), bounded by that member's size (one element's size for a fixed array, indexed or not).

    A raw pointer ``@0x7A0:ptr`` (``pointer_size`` bytes at the offset, bounded like a scalar raw segment) may be last or
    be continued; every raw hop has ``Hop.raw`` set. ``@0x7A0:ptr(UFoo)`` casts the pointee to the class ``UFoo`` (a
    class the dump defines, a struct is refused), then the path goes on in ``UFoo``'s members or raw segments bounded
    by ``UFoo.size``. A bare ``@0x7A0:ptr`` leads into untyped memory: only raw segments (scalars, or another
    ``ptr``) may follow, with no size bound beyond the 32-bit offset cap; a member or index there is a ``ChainError``.

    With ``typed=True`` a raw segment may name any type: ``@<offset>:Type[index](Cast)``, ``Type := Name |
    Name<Arg, ...>``, ``Arg := Type["*"]`` (``@0x2B4:FVector.X``, ``@0x2B8:TArray<AActor*>[2](APawn).Health``,
    ``@0x2C8:FName``). The segment stands for a member of that type at that offset: indexes, casts, handles (which
    still need ``handles=True``) and struct members work as on a reflected one, and it may be followed. It must fit
    the struct as a scalar does, at the size of :func:`element_size` (16 for a ``TArray`` and 8 for a
    ``TWeakObjectPtr`` the dump has no member of). A name is a struct, an enum or a type the dump's members use, a
    class only behind ``*`` inside a template; a top-level ``*`` is refused (``ptr(UFoo)`` is the pointer spelling).
    The object templates (``TWeakObjectPtr``, ``TSubclassOf``, ...) take only a class pointer, and a struct pointer
    that is an element, key or value of a typed container may end a path but not be followed: what it points at cannot
    be verified at run time. Its hop has ``Hop.raw`` set to the canonical type text, with the names the dump resolved,
    which is also how ``Chain.path`` writes the segment. Scalars and ``ptr`` behave as without ``typed``.
    """
    tokens = parse_path(path, typed=typed)
    if tokens[0][0].startswith("@"):
        raise ChainError(f"bad path {path!r}: a path cannot start with a raw segment")
    base, root_name, root_hop, cursor, cur_type, rest = _resolve_root(dump, tokens)
    root_struct = cursor
    hops: list[Hop] = [root_hop] if root_hop is not None else []
    pieces: list[str] = [root_name]
    at = root_name
    typed_here = False                    # the cursor was chosen by _pointee, not read off cur_type
    native = False                        # the cursor is untyped memory behind an uncast raw pointer: only raw segments follow
    templated = False                     # cur_type is a typed segment's type or one of its template arguments
    unverifiable = False                  # ... and a struct pointer: nothing can check what it points at, so it ends the path
    for position, (name, index, cast) in enumerate(rest):
        if unverifiable:
            raise ChainError(f"cannot follow {at} ({cur_type}): a struct pointer of a typed segment cannot be verified at run time")
        raw = raw_parts(name, typed=typed)
        if raw is not None and (raw[1] in RAW_TYPES or raw[1] == RAW_POINTER):
            hop, at = _raw_hop(dump, path, name, raw, cast, last=position == len(rest) - 1, hops=hops, cursor=cursor,
                               cur_type=cur_type, native=native, at=at, pointer_size=pointer_size)
            hops.append(hop)
            if hop.raw != RAW_POINTER:
                pieces.append(name)
                break
            target = hop.cast
            pieces.append(f"{name}({target.name})" if target is not None else name)
            cursor, cur_type, native, typed_here = target, hop.type if target is not None else None, target is None, False
            continue
        if raw is not None:                # a typed segment: a member of its own, walked like any other from here on
            member = _typed_member(dump, name, raw, hops=hops, cursor=cursor, cur_type=cur_type, native=native, at=at,
                                   pointer_size=pointer_size)
            name, holder, native, templated = member.name, member.owner, False, True
        elif native:
            raise ChainError(f"{at} points into untyped memory, so {name!r} cannot follow: continue with a raw segment "
                             f"@offset:type, or cast the pointer so the dump's members apply ({pieces[-1]}(UClass))")
        else:
            struct = _require_cursor(cursor, cur_type, at)
            templated = templated and cur_type is not None and cur_type.name in _ARGUMENT_STRUCTS
            found = struct.find_member(name)
            if found is None:
                searched = [struct.name] + [a.name for a in struct.ancestors()]
                raise ChainError(f"{struct.name} has no member {name!r} (searched {', '.join(searched)})")
            member, holder = found[0], struct.name
        first = len(hops)
        label = f"{name}[{index}]" if index is not None else name
        at = f"{at}.{label}"

        if index is None:
            deref, via, typed_here = _hop_via(member.type, handles)
            hops.append(Hop(name, member.offset, member.type, deref, member, via=via))
            cur_type = member.type
        elif member.array_dim > 1:
            if index >= member.array_dim:
                raise ChainError(f"index {index} out of range for {holder}.{name}[{member.array_dim}]")
            stride = member.element_size
            deref, via, typed_here = _hop_via(member.type, handles)
            hops.append(Hop(label, member.offset + index * stride, member.type, deref, member, index, stride, via=via))
            cur_type = member.type
        elif (member.type.name == "TArray" and len(member.type.sub_types) == 1) or member.type.family == "multicast_delegate":
            if member.type.name == "TArray":
                elem = member.type.sub_types[0]
            else:
                elem = TypeRef("FDelegateProperty_")
            stride = element_size(dump, elem, pointer_size)
            deref, via, typed_here = _hop_via(elem, handles)
            hops.append(Hop(name, member.offset, member.type, True, member, note="read Data pointer"))
            hops.append(Hop(f"[{index}]", index * stride, elem, deref, None, index, stride, via=via))
            cur_type = elem
        elif member.type.name in SPARSE_CONTAINERS and member.type.sub_types and not member.type.is_pointer:
            if member.type.name == "TMap":
                if len(member.type.sub_types) < 2:
                    raise ChainError(f"{holder}.{name} is {member.type}: no key/value types")
                elem = TypeRef.pair(*member.type.sub_types[:2])
            else:
                elem = member.type.sub_types[0]
            _, _, stride = set_element_layout(dump, elem, pointer_size)
            deref, via, typed_here = _hop_via(elem, handles)
            hops.append(Hop(name, member.offset, member.type, True, member, note="read Elements.Data pointer"))
            hops.append(Hop(f"[{index}]", index * stride, elem, deref, None, index, stride, via=via))
            cur_type = elem
        else:
            raise ChainError(f"{holder}.{name} is {member.type}, not an indexable array")
        if raw is not None:
            hops[first] = replace(hops[first], raw=compact_text(member.type))      # never missing: callers decide what is safe by it

        declared = _pointee(dump, cur_type, typed_here)
        if cast is not None:
            if not hops[-1].deref or declared is None:
                raise ChainError(f"{at} is {cur_type}, not a pointer to a class or struct the dump defines: nothing to cast")
            target = dump.find_struct(cast)
            if target is None:
                raise ChainError(f"cannot cast {at} to {cast!r}: not defined in the dump")
            if target is not declared and not target.is_subclass_of(declared.name):
                raise ChainError(f"cannot cast {at} to {target.name}: it does not derive from {declared.name}")
            label = f"{label}({target.name})"
            at = f"{at}({target.name})"
            if typed_here:
                note = f"deref as {target.name} (declared {declared.name})" if hops[-1].via is None else \
                    f"resolve {hops[-1].via} handle as {target.name} (declared {declared.name})"
                hops[-1] = replace(hops[-1], cast=target, note=note)
                declared = target
            else:
                cur_type = replace(cur_type, name=target.name, kind=target.kind)
                hops[-1] = replace(hops[-1], type=cur_type, cast=target, note=f"deref as {target.name} (declared {declared.name}*)")
                declared = _struct_for(dump, cur_type)

        pieces.append(label)
        cursor = declared
        unverifiable = templated and cur_type.is_pointer and declared is not None and not declared.is_class

    if not hops:
        raise ChainError(f"path {path!r} names a type but no member")
    return Chain(".".join(pieces), base, root_name, root_struct, tuple(hops))


# -- discovery --------------------------------------------------------------------------


def _edge(dump: Dump, member: Member) -> tuple[str, Struct] | None:
    """The struct a member leads to, with the path label to get there, or ``None``."""
    ref = member.type
    if ref.name == "TArray" and len(ref.sub_types) == 1:
        target = _struct_for(dump, ref.sub_types[0])
        return (f"{member.name}[0]", target) if target is not None else None
    if ref.kind in (TypeKind.CLASS, TypeKind.STRUCT) and not ref.sub_types:
        target = _struct_for(dump, ref)
        if target is not None:
            return (f"{member.name}[0]" if member.array_dim > 1 else member.name, target)
    return None


def _name_matches(name: str, wanted: str) -> bool:
    return name == wanted or name.endswith("::" + wanted)


def find_paths(
    dump: Dump,
    src: str,
    dst: str,
    *,
    max_depth: int = 3,
    include_subclasses: bool = True,
    limit: int = 50,
    pointer_size: int = 8,
) -> list[Chain]:
    """Member routes from ``src`` (a type or a global like ``GWorld``) to type ``dst``.

    Follows plain pointers, embedded structs, fixed arrays and ``TArray`` elements
    (as ``[0]``); ``TMap``/``TSet``/smart pointers are opaque. Shortest routes first.
    """
    _, root_name, _, start, cur_type, rest = _resolve_root(dump, [(src, None, None)])
    if rest:
        raise ChainError(f"find_paths src must be a type or global, got {src!r}")
    if start is None:
        assert cur_type is not None
        raise ChainError(f"cannot search from {src}: {cur_type.name} is not defined in the dump")

    def matches(s: Struct) -> bool:
        return _name_matches(s.name, dst) or (include_subclasses and s.is_subclass_of(dst))

    found: list[str] = []
    queue: deque[tuple[Struct, list[str], frozenset[str]]] = deque([(start, [root_name], frozenset({start.name}))])
    while queue and len(found) < limit:
        node, pieces, seen = queue.popleft()
        if len(pieces) - 1 >= max_depth:
            continue
        for member in node.members.values():
            edge = _edge(dump, member)
            if edge is None or edge[1].name in seen:
                continue
            label, target = edge
            new_pieces = [*pieces, label]
            if matches(target):
                found.append(".".join(new_pieces))
                if len(found) >= limit:
                    break
            queue.append((target, new_pieces, seen | {target.name}))

    # BFS already yields shortest routes first; within a depth, member declaration order.
    found.sort(key=lambda p: p.count("."))
    return [chain(dump, p, pointer_size=pointer_size) for p in found]
