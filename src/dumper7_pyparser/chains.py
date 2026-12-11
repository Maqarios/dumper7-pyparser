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
gives no members for (see :func:`chain`).

Index steps cover fixed C arrays, ``TArray`` and the sparse containers ``TSet``/``TMap``
(``Map[3].Value``; see :func:`chain`); their strides need type alignments, which the
dump does not record and :func:`alignment` reconstructs.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .models import Member, Struct
from .types import HANDLE_FAMILIES, PLAIN_DEREF_FAMILIES, SYNTHETIC_TYPES, TypeKind, TypeRef

if TYPE_CHECKING:
    from .dump import Dump

__all__ = ["HANDLE_FAMILIES", "PLAIN_DEREF_FAMILIES", "RAW_TYPES", "SIMD_ALIGNED", "SPARSE_CONTAINERS", "Chain", "ChainError", "Hop",
           "PairLayout", "alignment", "chain", "element_size", "find_paths", "pair_layout", "pair_struct", "parse_path", "raw_parts", "raw_segment",
           "set_element_layout"]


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
_TOKEN_RE = re.compile(rf"({_NAME})(?:\[(\d+)\])?(?:\(({_NAME})\))?")
_RAW_RE = re.compile(r"@(0[xX][0-9A-Fa-f]{1,8}|[0-9]{1,10}):([A-Za-z0-9_]+)")

# The readings a raw offset segment (``@0x04:float``) can name: the dump's own primitive names, case-sensitive.
RAW_TYPES: tuple[str, ...] = ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
                              "float", "double")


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
    cast: Struct | None = None      # the pointer was re-typed to this subclass (a plain pointer's ``type`` already says so)
    via: str | None = None          # None: ``deref`` reads an address. "weak" / "soft" / "soft_class" / "lazy": it reads a handle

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


def raw_segment(offset: int, type: str) -> str:
    """The canonical raw offset segment, ``@0x{offset:02X}:{type}``: ``raw_segment(4, "float")`` is ``"@0x04:float"``.

    Put it last in a path (``Opaque[0].Value.@0x04:float``) to name ``type`` at ``offset`` bytes into a struct or
    class the dump gives no members for (see :func:`chain`).
    """
    if type not in RAW_TYPES:
        raise ChainError(f"bad raw type {type!r} (expected one of {', '.join(RAW_TYPES)})")
    if not 0 <= offset <= 0xFFFFFFFF:
        raise ChainError(f"bad raw offset {offset}: expected 0 to 0xFFFFFFFF")
    return f"@0x{offset:02X}:{type}"


def raw_parts(token: str) -> tuple[int, str] | None:
    """``(offset, type)`` of a raw segment such as ``@0x04:float`` (hex or decimal offset), else ``None``.

    ``None`` for anything :func:`parse_path` would not take as a raw segment: a normal name, a type outside
    :data:`RAW_TYPES`, an offset over 32 bits.
    """
    m = _RAW_RE.fullmatch(token)
    if m is None or m.group(2) not in RAW_TYPES:
        return None
    offset = int(m.group(1), 0 if m.group(1)[:2] in ("0x", "0X") else 10)
    if offset > 0xFFFFFFFF:
        return None
    return offset, m.group(2)


def parse_path(path: str) -> list[tuple[str, int | None, str | None]]:
    """Split ``"A.B[3](D).C"`` into ``[("A", None, None), ("B", 3, "D"), ("C", None, None)]``:
    one ``(name, index, cast)`` per element.

    Names may contain ``::`` (package prefixes, or the ``Owner::Member`` form). ``(D)``
    re-types the pointer the element holds as its subclass ``D`` (see :func:`chain`).

    A raw offset segment, ``@0x04:float``, comes back as ``(canonical, None, None)`` with the
    canonical text of :func:`raw_segment`; it takes no index and no cast.
    """
    pieces = path.strip().split(".")
    tokens: list[tuple[str, int | None, str | None]] = []
    for piece in pieces:
        raw = raw_parts(piece)
        if raw is not None:
            tokens.append((raw_segment(*raw), None, None))
            continue
        m = _TOKEN_RE.fullmatch(piece)
        if not m and piece.startswith("@"):
            raise ChainError(f"bad path element {piece!r} in {path!r}: a raw segment is @<offset>:<type> with the offset hex "
                             f"(0x4) or decimal, at most 32 bits, and the type one of RAW_TYPES ({', '.join(RAW_TYPES)})")
        if not m:
            raise ChainError(f"bad path element {piece!r} in {path!r} (expected Name, Name[index], Name(Cast) or @offset:type)")
        tokens.append((m.group(1), int(m.group(2)) if m.group(2) is not None else None, m.group(3)))
    if not tokens:
        raise ChainError("empty path")
    return tokens


def _enum_size(dump: Dump, ref: TypeRef) -> int | None:
    """Size of the enum's underlying primitive; ``None`` when the dump lacks the enum or the type."""
    enum = dump.enums.get(ref.name)
    if enum is not None and enum.underlying_type in PRIMITIVE_SIZES:
        return PRIMITIVE_SIZES[enum.underlying_type]
    return None


def element_size(dump: Dump, ref: TypeRef, pointer_size: int = 8) -> int:
    """Byte size of one ``ref`` value, for array strides.

    Pointers, structs the dump defines, primitives and enums (their underlying type)
    are exact. Any other type (``FName``, ``FText``, ``TSubclassOf<...>``, ...) takes
    the size the dump's own members of that type agree on, see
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
        size = _enum_size(dump, ref)
        if size is not None:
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

    Pointers, primitives and enums are exact. A struct the dump defines takes the largest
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
        size = _enum_size(dump, ref)
        return 1 if size is None else size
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


def chain(dump: Dump, path: str, *, pointer_size: int = 8, handles: bool = False) -> Chain:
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
    """
    tokens = parse_path(path)
    if tokens[0][0].startswith("@"):
        raise ChainError(f"bad path {path!r}: a path cannot start with a raw segment")
    base, root_name, root_hop, cursor, cur_type, rest = _resolve_root(dump, tokens)
    root_struct = cursor
    hops: list[Hop] = [root_hop] if root_hop is not None else []
    pieces: list[str] = [root_name]
    at = root_name
    typed_here = False                    # the cursor was chosen by _pointee, not read off cur_type

    for position, (name, index, cast) in enumerate(rest):
        raw = raw_parts(name)
        if raw is not None and position != len(rest) - 1:
            raise ChainError(f"bad path {path!r}: the raw segment {name} must be the last element")
        bound = _opaque_bound(dump, hops[-1], cur_type) if raw is not None and cursor is None and hops and cur_type is not None else None
        if raw is not None and bound is not None:
            offset, raw_type = raw
            size = PRIMITIVE_SIZES[raw_type]
            last = hops[-1]
            if offset + size > bound:
                raise ChainError(f"{at}.{name} reaches byte 0x{offset + size:X} but {at} ({cur_type}) is 0x{bound:X} bytes")
            ref = TypeRef(raw_type)
            owner = last.member.owner if last.member is not None else str(cur_type)
            member = Member(name, owner, ref, offset, size)
            hops.append(Hop(name, offset, ref, False, member))
            pieces.append(name)
            break
        struct = _require_cursor(cursor, cur_type, at)
        if raw is not None:
            offset, raw_type = raw
            size = PRIMITIVE_SIZES[raw_type]
            if offset + size > struct.size:
                raise ChainError(f"{at}.{name} reaches byte 0x{offset + size:X} but {struct.name} is 0x{struct.size:X} bytes")
            ref = TypeRef(raw_type)
            member = Member(name, struct.name, ref, offset, size)
            hops.append(Hop(name, offset, ref, False, member))
            pieces.append(name)
            break
        found = struct.find_member(name)
        if found is None:
            searched = [struct.name] + [a.name for a in struct.ancestors()]
            raise ChainError(f"{struct.name} has no member {name!r} (searched {', '.join(searched)})")
        member, _ = found
        label = f"{name}[{index}]" if index is not None else name
        at = f"{at}.{label}"

        if index is None:
            deref, via, typed_here = _hop_via(member.type, handles)
            hops.append(Hop(name, member.offset, member.type, deref, member, via=via))
            cur_type = member.type
        elif member.array_dim > 1:
            if index >= member.array_dim:
                raise ChainError(f"index {index} out of range for {struct.name}.{name}[{member.array_dim}]")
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
                    raise ChainError(f"{struct.name}.{name} is {member.type}: no key/value types")
                elem = TypeRef.pair(*member.type.sub_types[:2])
            else:
                elem = member.type.sub_types[0]
            _, _, stride = set_element_layout(dump, elem, pointer_size)
            deref, via, typed_here = _hop_via(elem, handles)
            hops.append(Hop(name, member.offset, member.type, True, member, note="read Elements.Data pointer"))
            hops.append(Hop(f"[{index}]", index * stride, elem, deref, None, index, stride, via=via))
            cur_type = elem
        else:
            raise ChainError(f"{struct.name}.{name} is {member.type}, not an indexable array")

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
