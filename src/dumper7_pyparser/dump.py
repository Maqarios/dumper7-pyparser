"""The ``Dump`` aggregate and the ``load_dump`` entry point."""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Any

from . import _io, _parse
from ._namespace import EMPTY, Namespace
from .models import EnumDef, FileInfo, Function, Gap, GapKind, Member, Struct
from .types import SYNTHETIC_TYPES, TypeKind, TypeRef, compact_text

_KINDS = ("classes", "structs", "enums", "functions", "offsets")


class Dump:
    """All five Dumpspace files, cross-linked.

    ``dump.classes.UWorld.PersistentLevel`` -> :class:`Member`
    ``dump.structs.FVector.X``              -> :class:`Member`
    ``dump.enums.EFoo.Bar``                 -> ``int``
    ``dump.functions.UWorld.GetName``       -> :class:`Function`
    ``dump.offsets.OFFSET_GWORLD``          -> ``int``
    """

    __slots__ = ("_families", "_gap_claims", "_gaps", "_has_property_flags", "_member_types", "_observed_alignments",
                 "_observed_optionals", "_observed_sizes", "_pairs", "_subclasses", "_synthetics", "classes", "enums", "functions", "info",
                 "offsets", "source", "structs")

    def __init__(
        self,
        *,
        classes: Namespace[Struct] | None = None,
        structs: Namespace[Struct] | None = None,
        enums: Namespace[EnumDef] | None = None,
        functions: Namespace[Namespace[Function]] | None = None,
        offsets: Namespace[int] | None = None,
        info: Namespace[FileInfo] | None = None,
        source: Path | None = None,
    ) -> None:
        self.classes: Namespace[Struct] = classes if classes is not None else Namespace(label="classes")
        self.structs: Namespace[Struct] = structs if structs is not None else Namespace(label="structs")
        self.enums: Namespace[EnumDef] = enums if enums is not None else Namespace(label="enums")
        self.functions: Namespace[Namespace[Function]] = (
            functions if functions is not None else Namespace(label="functions")
        )
        self.offsets: Namespace[int] = offsets if offsets is not None else Namespace(label="offsets")
        self.info: Namespace[FileInfo] = info if info is not None else Namespace(label="info")
        self.source = source
        self._link()

    def _link(self) -> None:
        self._has_property_flags: bool | None = None
        self._member_types: tuple[dict[str, TypeRef], dict[str, TypeKind]] | None = None
        self._observed_sizes: dict[str, int | None] | None = None
        self._observed_alignments: dict[str, int] | None = None
        self._observed_optionals: dict[TypeRef, int | None] = {}
        self._synthetics: dict[TypeRef, Struct | None] = {}
        self._pairs: dict[tuple[TypeRef, TypeRef, int], Struct] = {}
        self._subclasses: dict[Struct, tuple[Struct, ...]] | None = None
        self._families: dict[Struct, tuple[Struct, ...]] = {}
        self._gaps: dict[tuple[Struct, int], tuple[Gap, ...]] = {}
        self._gap_claims: dict[Struct, int] | None = None
        for ns in (self.classes, self.structs):
            for struct in ns.values():
                struct._dump = self
                struct._members_cache = None
                struct._functions_cache = None
                struct.functions = self.functions.get(struct.name, EMPTY)

    # -- construction ---------------------------------------------------------

    @classmethod
    def from_raw(
        cls,
        *,
        classes: Any = None,
        structs: Any = None,
        enums: Any = None,
        functions: Any = None,
        offsets: Any = None,
        source: Path | None = None,
    ) -> Dump:
        """Build from already-decoded JSON (envelope or bare ``data`` list per kind)."""
        raw = {"classes": classes, "structs": structs, "enums": enums, "functions": functions, "offsets": offsets}
        parsed: dict[str, Any] = {}
        info: dict[str, FileInfo] = {}
        for kind, value in raw.items():
            if value is None:
                continue
            data, file_info = _io.unwrap(value)
            parsed[kind] = _parse_kind(kind, data)
            info[kind] = file_info
        return cls(**parsed, info=Namespace(info, label="info"), source=source)

    @classmethod
    def from_files(cls, *, strict: bool = False, source: Path | None = None, **paths: str | Path | None) -> Dump:
        """Build from explicit file paths: ``Dump.from_files(classes=..., offsets=...)``."""
        unknown = set(paths) - set(_KINDS)
        if unknown:
            raise TypeError(f"unknown dump kinds: {sorted(unknown)}")
        parsed: dict[str, Any] = {}
        info: dict[str, FileInfo] = {}
        for kind, path in paths.items():
            if path is None:
                continue
            path = Path(path)
            if not path.is_file():
                if strict:
                    raise FileNotFoundError(path)
                continue
            data, file_info = _io.unwrap(_io.read_json(path), path)
            parsed[kind] = _parse_kind(kind, data)
            info[kind] = file_info
        return cls(**parsed, info=Namespace(info, label="info"), source=source)

    # -- lookup -----------------------------------------------------------------

    @property
    def has_property_flags(self) -> bool:
        """Whether any own member of a class or struct has :attr:`Member.property_flags`.

        Computed on first use and cached; a dump without flags is the worst case, every member is looked at once.
        """
        found = self._has_property_flags
        if found is None:
            found = self._has_property_flags = any(
                member.property_flags is not None
                for namespace in (self.classes, self.structs)
                for struct in namespace.values()
                for member in struct.own_members.values()
            )
        return found

    def find_struct(self, name: str) -> Struct | None:
        """Class or struct by name (classes first)."""
        found = self.classes.get(name)
        if found is None:
            found = self.structs.get(name)
        return found

    def find(self, name: str) -> Struct | EnumDef | None:
        """Class, struct or enum by name, in that precedence."""
        found = self.find_struct(name)
        return found if found is not None else self.enums.get(name)

    def type_of(self, ref: TypeRef) -> Struct | EnumDef | None:
        """The definition a :class:`TypeRef` points at, or ``None`` for primitives/unknowns.

        Templates have no definition in the dump, with these exceptions, all served as cached synthetic
        :class:`Struct` objects (the same object comes back for an equal ref; a pointer-typed ref gets none):

        - ``TPair<K, V>`` (what a ``TMap`` slot holds): :meth:`pair_struct`, so a chain can continue into
          ``.Key`` / ``.Value``.
        - ``TOptional<T>``: ``Value: T`` at 0, plus ``bIsSet: bool`` at ``element_size(T)`` when the size the
          dump's members give this exact ``TOptional<T>`` (:meth:`observed_size_of`) is larger than ``T``'s. An equal
          size is the intrusive unset state: ``Value`` only. The struct's size is the observed size; ``None`` for a
          ``TOptional<T>`` never observed as a plain member or whose ``T`` cannot be sized. ``T`` is sized with the
          default 8-byte pointer (``type_of`` has no pointer-size argument, and the cache is keyed by ref alone).
        - ``FDelegateProperty_`` (one delegate, what a multicast delegate holds an array of): ``Object:
          TWeakObjectPtr<UObject*>`` at 0 and ``FunctionName: FName`` at 8, sized 8 + the dump's ``FName`` size.
          Served only when the dump's plain members of that type have exactly that size, or when it has none.
        - ``TFieldPath<...>``: ``ResolvedOwner: TWeakObjectPtr<UStruct*>`` at 8 and ``Path: TArray<FName>`` at 16,
          served only when the dump's plain members of the type are 32 bytes. The field order is an engine
          hypothesis (the dump reflects no member of it), checked in game by whoever reads it.
        """
        name = ref.name
        if name in SYNTHETIC_TYPES:                           # one set test: every other ref pays nothing more
            if name == "TPair":
                if ref.is_pair:
                    return self.pair_struct(ref.sub_types[0], ref.sub_types[1])
            elif not ref.is_pointer:
                synthetic = self._synthetic_struct(ref)
                if synthetic is not None:
                    return synthetic
        if ref.kind is TypeKind.CLASS:
            return self.classes.get(name) or self.structs.get(name)
        if ref.kind is TypeKind.STRUCT:
            return self.structs.get(name) or self.classes.get(name)
        if ref.kind is TypeKind.ENUM:
            return self.enums.get(name)
        return None

    def _synthetic_struct(self, ref: TypeRef) -> Struct | None:
        """The cached synthetic struct of a ``TOptional`` / ``FDelegateProperty_`` / ``TFieldPath`` ref, or ``None``."""
        cache = self._synthetics
        if ref in cache:
            return cache[ref]
        name = ref.name
        if name == "TOptional":
            built = self._optional_struct(ref)
        else:
            sizes = self._observed_sizes
            if sizes is None:
                sizes = self._observe()[0]
            if name == "FDelegateProperty_":
                built = self._delegate_struct(ref, sizes)
            else:
                built = self._field_path_struct(ref, sizes)
        cache[ref] = built
        return built

    def _make_struct(self, ref: TypeRef, size: int, members: list[Member]) -> Struct:
        text = str(ref)
        return Struct(text, TypeKind.STRUCT, size, (), Namespace({m.name: m for m in members}, label=text), _dump=self)

    def _optional_struct(self, ref: TypeRef) -> Struct | None:
        from .chains import ChainError, element_size

        if not ref.sub_types:
            return None
        total = self.observed_size_of(ref)
        if not total:
            return None
        inner = ref.sub_types[0]
        try:
            size = element_size(self, inner)
        except ChainError:
            return None
        if total < size:
            return None
        owner = str(ref)
        members = [Member("Value", owner, inner, 0, size)]
        if total > size:
            members.append(Member("bIsSet", owner, TypeRef("bool"), size, 1))
        return self._make_struct(ref, total, members)

    def _delegate_struct(self, ref: TypeRef, sizes: dict[str, int | None]) -> Struct | None:
        fname = sizes.get("FName")
        if not fname:
            return None
        size = 8 + fname
        if "FDelegateProperty_" in sizes and sizes["FDelegateProperty_"] != size:    # a plain member exists and disagrees
            return None
        owner = str(ref)
        weak = TypeRef("TWeakObjectPtr", TypeKind.DEFAULT, "", (TypeRef("UObject", TypeKind.CLASS, "*"),))
        return self._make_struct(ref, size, [Member("Object", owner, weak, 0, 8), Member("FunctionName", owner, TypeRef("FName"), 8, fname)])

    def _field_path_struct(self, ref: TypeRef, sizes: dict[str, int | None]) -> Struct | None:
        if sizes.get("TFieldPath") != 32:
            return None
        owner = str(ref)
        weak = TypeRef("TWeakObjectPtr", TypeKind.DEFAULT, "", (TypeRef("UStruct", TypeKind.CLASS, "*"),))
        path = TypeRef("TArray", TypeKind.CLASS, "", (TypeRef("FName"),))
        return self._make_struct(ref, 32, [Member("ResolvedOwner", owner, weak, 8, 8), Member("Path", owner, path, 16, 16)])

    def pair_struct(self, key: TypeRef, value: TypeRef, pointer_size: int = 8) -> Struct:
        """The ``TPair<key, value>`` a ``TMap`` slot holds, as a synthetic :class:`Struct`.

        ``Key`` sits at offset 0, ``Value`` at the first offset aligned for it; the sizes
        and alignments come from :func:`dumper7_pyparser.chains.pair_layout`. Cached per
        pair of types, so the same object comes back every time (the ``members`` cache
        and identity checks work as for dump-defined structs). Raises ``ChainError``
        when a side cannot be sized.
        """
        cached = self._pairs.get((key, value, pointer_size))
        if cached is None:
            from .chains import pair_layout

            layout = pair_layout(self, key, value, pointer_size)
            name = f"TPair<{key}, {value}>"
            members = Namespace({
                "Key": Member("Key", name, key, 0, layout.key_size),
                "Value": Member("Value", name, value, layout.value_offset, layout.value_size),
            }, label=name)
            cached = Struct(name, TypeKind.STRUCT, layout.size, (), members, _dump=self)
            self._pairs[(key, value, pointer_size)] = cached
        return cached

    def subclasses(self, struct: Struct) -> tuple[Struct, ...]:
        """The classes and structs of this dump whose first parent resolves to ``struct``.

        Classes first, then structs, each kind in dump order. A parent name that is missing or
        ambiguous makes its class a root (listed under nothing); a class that resolves to itself
        as its parent is not listed. ``()`` for a leaf and for a struct this dump does not hold.
        The index is built on the first call.
        """
        return self._subclass_index().get(struct, ())

    def _subclass_index(self) -> dict[Struct, tuple[Struct, ...]]:
        """Parent -> its direct subclasses, built in one pass on first use."""
        index = self._subclasses
        if index is None:
            lists: dict[Struct, list[Struct]] = {}
            for ns in (self.classes, self.structs):
                for c in ns.values():
                    if c.parents:
                        parent = self.find_struct(c.parents[0])
                        if parent is not None and parent is not c:
                            lists.setdefault(parent, []).append(c)
            index = {parent: tuple(subs) for parent, subs in lists.items()}
            self._subclasses = index
        return index

    def family(self, struct: Struct) -> tuple[Struct, ...]:
        """``struct`` and everything deriving from it, in a fixed order that is part of the contract.

        Start with ``[struct]``; repeatedly take the last struct not yet expanded and append its
        :meth:`subclasses` as a block. ``A>{B, C}, B>{D}, C>{E}`` gives ``(A, B, C, E, D)``.
        Every struct appears once, so a parent cycle ends. ``(struct,)`` for a leaf and for a
        struct this dump does not hold.
        """
        fams = self._families
        cached = fams.get(struct)
        if cached is not None:
            return cached
        index = self._subclass_index()
        if struct not in index:
            return (struct,)
        out, stack, seen = [struct], [struct], {struct}
        while stack:
            for sub in index.get(stack.pop(), ()):
                if sub not in seen:
                    seen.add(sub)
                    out.append(sub)
                    stack.append(sub)
        result = tuple(out)
        fams[struct] = result
        return result

    def gaps(self, struct: Struct, pointer_size: int = 8) -> tuple[Gap, ...]:
        """The byte ranges of ``[0, struct.size)`` that no reflected member covers, sorted by ``start``.

        *Levels*: the struct and the ancestors the dump defines, root first. Level ``i`` owns
        ``[b(i-1), b(i))``, ``b(i)`` being its ``size`` clamped so boundaries never decrease and never
        pass ``struct.size``, which ends the last level. *Coverage* is the union of every level's own
        members (a bitfield covers its byte, a size-0 member nothing; a parent member shadowed by a
        child's same-named one still counts). A gap is a maximal uncovered run inside one level's range;
        ``owner`` is that level's name.

        ``kind``: ``"header"`` for the gaps of a root level of a class that has no own members; a name in
        ``struct.parents`` the dump does not define (``ancestors()`` skips it) turns the gap bytes of the
        nearest defined level below it that precede that level's first own member (all its range if it
        has none) into ``"missing_parent"`` with that name as ``owner`` (with several consecutive missing
        names, the one nearest to the level; it takes precedence over ``"header"``); else ``"tail"`` for a gap ending at
        its level's upper boundary and ``"hole"`` for the rest. ``padding`` is true when rounding ``start``
        up to the alignment of what begins at ``end`` (a member starting there, the largest alignment of
        them, 1 for a bitfield; else the owning level's struct alignment) reaches ``end``; where
        ``chains.alignment`` raises, the largest power of two dividing ``end``, at most 8, stands in. Header
        and missing-parent gaps are never padding. ``soft``, on every gap, is how many of its trailing bytes
        some descendant in the dump covers with an own member: with ``claimed_from = struct.size - claim``
        (``claim``: the most trailing bytes any descendant's lowest non-empty own member reaches below
        ``struct.size``, 0 if none), ``soft = max(0, end - max(start, claimed_from))`` (exact for the dump's
        classes). Built on first use and cached per ``(struct, pointer_size)``; the first call builds one
        lazy dump-wide ``claim`` index.
        """
        key = (struct, pointer_size)
        cached = self._gaps.get(key)
        if cached is None:
            cached = self._compute_gaps(struct, pointer_size)
            self._gaps[key] = cached
        return cached

    def _gap_claim_index(self) -> dict[Struct, int]:
        """Ancestor -> most trailing bytes (``size - lowest own member offset``) a descendant claims.

        A size-0 member covers nothing, so it is not a descendant's lowest member (a bitfield covers its byte).
        """
        index = self._gap_claims
        if index is None:
            index = {}
            for ns in (self.classes, self.structs):
                for s in ns.values():
                    offsets = [m.offset for m in s.own_members.values() if m.size > 0 or m.bit_offset is not None]
                    if not offsets:
                        continue
                    low = min(offsets)
                    for anc in s.ancestors():
                        if anc is not s and anc.size > low:
                            index[anc] = max(index.get(anc, 0), anc.size - low)
            self._gap_claims = index
        return index

    def _compute_gaps(self, struct: Struct, pointer_size: int) -> tuple[Gap, ...]:
        from .chains import ChainError, alignment

        total = struct.size
        # (struct, name of the nearest missing parent just above it)
        levels: list[tuple[Struct, str | None]] = []
        missing: str | None = None
        seen: set[int] = {id(struct)}
        for name in reversed(struct.parents):
            found = self.find_struct(name)
            if found is None:
                missing = name
            elif id(found) not in seen:
                seen.add(id(found))
                levels.append((found, missing))
                missing = None
        levels.append((struct, missing))
        bounds: list[int] = []
        prev = 0
        for lvl, _ in levels:
            prev = min(max(prev, lvl.size), total)
            bounds.append(prev)
        bounds[-1] = total
        spans: list[tuple[int, int]] = []
        starts: dict[int, list[Member]] = {}
        for lvl, _ in levels:
            for m in lvl.own_members.values():
                starts.setdefault(m.offset, []).append(m)
                lo, hi = max(m.offset, 0), min(m.offset + (1 if m.bit_offset is not None else m.size), total)
                if hi > lo:
                    spans.append((lo, hi))
        spans.sort()
        merged: list[list[int]] = []
        for lo, hi in spans:
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])

        def align_at(gap_end: int, level: Struct) -> int:
            def pow2() -> int:
                return min(gap_end & -gap_end, 8)

            def of(ref: TypeRef) -> int:
                try:
                    return alignment(self, ref, pointer_size)
                except ChainError:
                    return pow2()

            at = starts.get(gap_end)
            if at:
                return max(1 if m.bit_offset is not None else of(m.type) for m in at)
            return of(TypeRef(level.name, TypeKind.CLASS if level.is_class else TypeKind.STRUCT))

        claimed_from = total - self._gap_claim_index().get(struct, 0)
        out: list[Gap] = []
        lo_bound = 0
        for i, (lvl, miss) in enumerate(levels):
            hi_bound = bounds[i]
            if hi_bound > lo_bound:
                first = min((m.offset for m in lvl.own_members.values()), default=hi_bound)
                header = i == 0 and struct.is_class and not lvl.own_members and miss is None
                pieces: list[tuple[int, int]] = []
                cur = lo_bound
                for a, b in merged:
                    if b <= cur:
                        continue
                    if a >= hi_bound:
                        break
                    if a > cur:
                        pieces.append((cur, a))
                    cur = max(cur, b)
                if cur < hi_bound:
                    pieces.append((cur, hi_bound))
                for a, b in pieces:
                    segs: list[tuple[int, int, str, GapKind]] = []
                    if miss is not None and a < first:
                        cut = min(b, first)
                        segs.append((a, cut, miss, "missing_parent"))
                        a = cut
                    if a < b:
                        kind: GapKind = "header" if header else "tail" if b == hi_bound else "hole"
                        segs.append((a, b, lvl.name, kind))
                    for s, e, owner, kind in segs:
                        align = align_at(e, lvl) if kind in ("hole", "tail") else 0
                        pad = align > 0 and s + (-s) % align >= e      # rounding the start up to the alignment reaches the end
                        soft = max(0, e - max(s, claimed_from))
                        out.append(Gap(s, e, owner, kind, pad, soft))
            lo_bound = hi_bound
        return tuple(out)

    def _observe(self) -> tuple[dict[str, int | None], dict[str, int]]:
        """One pass over every own member: build and return the size and alignment tables together.

        ``TOptional`` members also fill the table :meth:`observed_size_of` reads, keyed by the full type; no other
        name adds work (one name comparison per member).
        """
        sizes: dict[str, int | None] = {}
        aligns: dict[str, int] = {}
        optionals: dict[TypeRef, int | None] = {}
        for ns in (self.classes, self.structs):
            for struct in ns.values():
                for member in struct.own_members.values():
                    ref = member.type
                    if ref.is_pointer or member.bit_offset is not None:
                        continue
                    name = ref.name
                    aligns[name] = gcd(aligns.get(name, 0), member.offset)
                    if member.array_dim == 1:
                        if sizes.setdefault(name, member.size) != member.size:
                            sizes[name] = None
                        if name == "TOptional" and optionals.setdefault(ref, member.size) != member.size:
                            optionals[ref] = None
        self._observed_alignments = aligns
        self._observed_optionals = optionals
        self._observed_sizes = sizes            # last: another thread takes it being set to mean all three are
        return sizes, aligns

    def _member_type_index(self) -> tuple[dict[str, TypeRef], dict[str, TypeKind]]:
        """``(compact text -> TypeRef, type name -> kind)`` over every own member's type and its template arguments.

        The first occurrence in dump order wins. What typed raw segments (:func:`dumper7_pyparser.chains.chain`) take
        their refs and kind letters from. Built on first use, never changed afterwards.
        """
        index = self._member_types
        if index is None:
            refs: dict[str, TypeRef] = {}
            kinds: dict[str, TypeKind] = {}
            seen: set[TypeRef] = set()
            stack = [m.type for ns in (self.classes, self.structs) for s in ns.values() for m in s.own_members.values()]
            stack.reverse()
            while stack:
                ref = stack.pop()
                if ref in seen:
                    continue
                seen.add(ref)
                refs.setdefault(compact_text(ref), ref)
                kinds.setdefault(ref.name, ref.kind)
                stack.extend(reversed(ref.sub_types))
            index = self._member_types = (refs, kinds)
        return index

    def observed_size_of(self, ref: TypeRef) -> int | None:
        """Byte size the dump's members give this exact type, or ``None``.

        ``TOptional<T>`` is observed per full type (name, arguments, kind, ...): its size depends on ``T``, so the
        name-keyed :meth:`observed_size` would mix them all. The members counted are the plain ones (no pointers,
        bitfields or fixed arrays); ``None`` for a ``TOptional<T>`` never seen as such a member or seen with two
        sizes. Any other type is observed by name: ``observed_size(ref.name)``. The tables are built on the first
        call of any ``observed_*`` method.
        """
        if ref.name == "TOptional":
            if self._observed_sizes is None:
                self._observe()
            return self._observed_optionals.get(ref)
        return self.observed_size(ref.name)

    def observed_size(self, name: str) -> int | None:
        """Byte size the dump's members give the type ``name``, or ``None``.

        For types the dump names but never defines (``FName``, ``FText``,
        ``TSubclassOf``, ``TWeakObjectPtr``, ...): the size shared by every plain
        member of that type (no pointers, bitfields or fixed arrays). ``None`` when no
        such member exists or they disagree. Both observed tables are built on the first
        call of either method.
        """
        sizes = self._observed_sizes
        if sizes is None:
            sizes = self._observe()[0]
        return sizes.get(name)

    def observed_alignment(self, name: str) -> int | None:
        """Alignment the dump's members suggest for the type ``name``, or ``None``.

        The dump records offsets but no alignments. Every member of a type sits at a
        multiple of that type's alignment, so the largest power of two dividing all the
        offsets of the plain members of ``name`` (no pointers or bitfields; fixed arrays
        count, their first element is aligned too) is the alignment, provided the type
        occurs often enough that one of them is not over-aligned by chance. Capped at 8,
        ``None`` when no such member exists or every one sits at offset 0. Both observed
        tables are built on the first call of either method.
        """
        aligns = self._observed_alignments
        if aligns is None:
            aligns = self._observe()[1]
        g = aligns.get(name, 0)
        if g == 0:
            return None
        return min(g & -g, 8)

    def resolve(self, query: str) -> Member | Function:
        """Resolve ``"Owner::Name"`` to a member (via inheritance) or function."""
        owner_name, sep, name = query.rpartition("::")
        if not sep or not owner_name or not name:
            raise KeyError(f"expected 'Owner::Name', got {query!r}")
        owner = self.find_struct(owner_name)
        if owner is None:
            raise KeyError(f"class/struct {owner_name!r} not found")
        found = owner.find_member(name)
        if found is not None:
            return found[0]
        found_func = owner.find_function(name)
        if found_func is not None:
            return found_func[0]
        raise KeyError(f"{owner.name} has no member or function {name!r}")

    def __repr__(self) -> str:
        parts = ", ".join(f"{k}={len(getattr(self, k))}" for k in _KINDS)
        src = f" from {self.source}" if self.source else ""
        return f"<Dump{src}: {parts}>"


def _parse_kind(kind: str, data: list[Any]) -> Any:
    if kind == "classes":
        return _parse.parse_structs(data, TypeKind.CLASS, label="classes")
    if kind == "structs":
        return _parse.parse_structs(data, TypeKind.STRUCT, label="structs")
    if kind == "enums":
        return _parse.parse_enums(data)
    if kind == "functions":
        return _parse.parse_functions(data)
    if kind == "offsets":
        return _parse.parse_offsets(data)
    raise ValueError(kind)


def load_dump(directory: str | Path, *, strict: bool = False) -> Dump:
    """Load a Dumper-7 ``Dumpspace`` folder.

    Each ``*Info.json`` (or ``.json.gz``) that exists is parsed. Missing files
    yield empty namespaces unless ``strict=True``, which raises
    :class:`FileNotFoundError` naming the first missing file.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    paths: dict[str, Path | None] = {}
    for kind in _KINDS:
        path = _io.locate(directory, kind)
        if path is None and strict:
            raise FileNotFoundError(directory / _io.FILE_NAMES[kind])
        paths[kind] = path
    return Dump.from_files(source=directory, strict=False, **paths)      # a missing file was refused above when strict
