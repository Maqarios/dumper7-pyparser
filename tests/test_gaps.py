"""``Dump.gaps``: the unreflected byte ranges of a struct."""

import pytest

from dumper7_pyparser import Dump, Member, TypeKind, TypeRef
from dumper7_pyparser._namespace import Namespace
from dumper7_pyparser.models import Gap, Struct

I32 = TypeRef("int32")
I64 = TypeRef("int64")
U8 = TypeRef("uint8")
BOOL = TypeRef("bool")


def mem(owner: str, name: str, offset: int, size: int = 4, type: TypeRef = I32, bit: int | None = None) -> Member:
    return Member(name, owner, type, offset, size, bit_offset=bit)


def st(name: str, size: int, parents=(), members=(), kind=TypeKind.CLASS) -> Struct:
    return Struct(name, kind, size, tuple(parents), Namespace({m.name: m for m in members}, label=name))


def build(*structs: Struct) -> Dump:
    return Dump(
        classes=Namespace({s.name: s for s in structs if s.is_class}, label="classes"),
        structs=Namespace({s.name: s for s in structs if not s.is_class}, label="structs"),
    )


def tup(dump: Dump, struct: Struct, **kw):
    return [(g.start, g.end, g.owner, g.kind, g.padding, g.soft) for g in dump.gaps(struct, **kw)]


def check_partition(dump: Dump, struct: Struct) -> None:
    gaps = dump.gaps(struct)
    covered = set()
    chain = [*reversed(list(struct.ancestors())), struct]
    for lvl in chain:
        for m in lvl.own_members.values():
            covered.update(range(m.offset, m.offset + (1 if m.bit_offset is not None else m.size)))
    covered = {b for b in covered if 0 <= b < struct.size}
    seen: set[int] = set()
    last_end = 0
    for g in gaps:
        assert g.start < g.end and g.start >= last_end and g.end <= struct.size
        last_end = g.end
        span = set(range(g.start, g.end))
        assert not span & covered
        seen |= span
    assert seen | covered == set(range(struct.size))
    assert not seen & covered


def test_gap_model():
    g = Gap(4, 12, "A", "hole", False)
    assert g.size == 8 and g.soft == 0
    with pytest.raises(AttributeError):
        g.start = 1  # type: ignore[misc]


def test_hole_and_padding_before_aligned_member():
    a = st("A", 0x10, (), [mem("A", "x", 0), mem("A", "y", 8, 8, I64)], TypeKind.STRUCT)
    d = build(a)
    assert tup(d, a) == [(4, 8, "A", "hole", True, 0)]


def test_real_hole_is_not_padding():
    a = st("A", 0x10, (), [mem("A", "x", 0), mem("A", "y", 0xC)], TypeKind.STRUCT)
    d = build(a)
    assert tup(d, a) == [(4, 0xC, "A", "hole", False, 0)]


def test_tail_padding_and_real_tail():
    a = st("A", 0x10, (), [mem("A", "x", 0, 8, I64), mem("A", "y", 8)], TypeKind.STRUCT)
    b = st("B", 0x18, (), [mem("B", "x", 0, 8, I64), mem("B", "y", 8)], TypeKind.STRUCT)
    d = build(a, b)
    assert tup(d, a) == [(0xC, 0x10, "A", "tail", True, 0)]
    assert tup(d, b) == [(0xC, 0x18, "B", "tail", False, 0)]


def test_bitfields_share_a_byte():
    a = st("A", 8, (), [mem("A", "b0", 0, 1, BOOL, 0), mem("A", "b1", 0, 1, BOOL, 1), mem("A", "n", 4)], TypeKind.STRUCT)
    d = build(a)
    assert tup(d, a) == [(1, 4, "A", "hole", True, 0)]
    check_partition(d, a)


def test_size_zero_member_covers_nothing():
    a = st("A", 8, (), [mem("A", "z", 4, 0), mem("A", "n", 0)], TypeKind.STRUCT)
    d = build(a)
    assert tup(d, a) == [(4, 8, "A", "tail", False, 0)]    # the struct aligns to 4


def test_no_members_script_struct_has_no_header():
    a = st("A", 0x10, (), [], TypeKind.STRUCT)
    d = build(a)
    assert tup(d, a) == [(0, 0x10, "A", "tail", False, 0)]    # empty struct: alignment 8 from its size, 0 -> 0x10 is not alignment


def test_header_of_class_root_without_members():
    root = st("UObject", 0x28)
    child = st("UChild", 0x30, ["UObject"], [mem("UChild", "v", 0x28)])
    d = build(root, child)
    assert tup(d, root) == [(0, 0x28, "UObject", "header", False, 0)]
    assert tup(d, child) == [(0, 0x28, "UObject", "header", False, 0), (0x2C, 0x30, "UChild", "tail", False, 0)]


def test_root_with_members_has_ordinary_gaps():
    root = st("UObject", 0x20, (), [mem("UObject", "v", 0x10)])
    d = build(root)
    assert tup(d, root) == [(0, 0x10, "UObject", "hole", False, 0), (0x14, 0x20, "UObject", "tail", False, 0)]


def test_child_member_inside_parent_tail_and_soft():
    root = st("UObject", 0x10, (), [mem("UObject", "v", 0)])
    mid = st("UMid", 0x18, ["UObject"], [])
    leaf = st("ULeaf", 0x20, ["UMid", "UObject"], [mem("ULeaf", "w", 0xC)])
    d = build(root, mid, leaf)
    # root claims 4 trailing bytes of its tail [4, 0x10) via leaf's member at 0xC (through member-less mid)
    assert tup(d, root) == [(4, 0x10, "UObject", "tail", False, 4)]
    assert tup(d, mid) == [(4, 0x10, "UObject", "tail", False, 4), (0x10, 0x18, "UMid", "tail", False, 8)]
    for s in (root, mid, leaf):
        check_partition(d, s)
    assert [g[:3] for g in tup(d, leaf)] == [(4, 0xC, "UObject"), (0x10, 0x18, "UMid"), (0x18, 0x20, "ULeaf")]


def test_soft_on_a_last_gap_split_at_a_level_boundary():
    # the parent (0x10) is smaller than its member-less child (0x20); a grandchild's member starts at 0xC, inside the
    # parent-owned gap [4, 0x10): both gaps of the child carry soft, the earlier one for the bytes from 0xC on
    root = st("UObject", 0x10, (), [mem("UObject", "v", 0)])
    mid = st("UMid", 0x20, ["UObject"], [])
    leaf = st("ULeaf", 0x30, ["UMid", "UObject"], [mem("ULeaf", "w", 0xC), mem("ULeaf", "x", 0x28)])
    d = build(root, mid, leaf)
    assert tup(d, mid) == [(4, 0x10, "UObject", "tail", False, 4), (0x10, 0x20, "UMid", "tail", False, 0x10)]
    assert tup(d, root) == [(4, 0x10, "UObject", "tail", False, 4)]
    assert [g.soft for g in d.gaps(leaf)] == [0, 0, 0, 0]
    for s in (root, mid, leaf):
        check_partition(d, s)


def test_soft_never_exceeds_the_gap_and_a_claim_inside_a_gap_starts_late():
    a = st("A", 0x20, (), [mem("A", "v", 0), mem("A", "w", 0x10)], TypeKind.STRUCT)
    b = st("B", 0x30, ["A"], [mem("B", "z", 0x1C)], TypeKind.STRUCT)
    d = build(a, b)
    assert [(g.start, g.end, g.soft) for g in d.gaps(a)] == [(4, 0x10, 0), (0x14, 0x20, 4)]


def test_size_zero_members_claim_nothing():
    a = st("A", 0x20, (), [mem("A", "v", 0)], TypeKind.STRUCT)
    only_zero = st("B", 0x30, ["A"], [mem("B", "z", 8, 0)], TypeKind.STRUCT)
    d = build(a, only_zero)
    assert [g.soft for g in d.gaps(a)] == [0]
    mixed = st("C", 0x30, ["A"], [mem("C", "z", 8, 0), mem("C", "n", 0x18)], TypeKind.STRUCT)
    d = build(a, mixed)
    assert [(g.start, g.end, g.soft) for g in d.gaps(a)] == [(4, 0x20, 8)]      # from 0x18, not from the empty member at 8


def test_gap_str_shows_soft_when_non_zero():
    assert str(Gap(4, 0x10, "A", "tail", False, 8)) == "tail A 0x4..0x10 (size 0xC) soft 0x8"
    assert str(Gap(4, 8, "A", "hole", True)) == "hole A 0x4..0x8 (size 0x4) padding"
    assert str(Gap(4, 8, "A", "hole", True, 4)) == "hole A 0x4..0x8 (size 0x4) padding soft 0x4"


def test_members_running_past_the_size_or_below_zero_are_clipped():
    a = st("A", 8, (), [mem("A", "x", 0), mem("A", "y", 6, 8, I64)], TypeKind.STRUCT)
    b = st("B", 8, (), [mem("B", "x", -4, 8, I64), mem("B", "y", 6, 4)], TypeKind.STRUCT)
    d = build(a, b)
    assert tup(d, a) == [(4, 6, "A", "hole", True, 0)]      # the 8-byte member starting at 6 would align to 8
    assert tup(d, b) == [(4, 6, "B", "hole", False, 0)]
    check_partition(d, a)
    check_partition(d, b)


def test_missing_parent_takes_precedence_over_header():
    leaf = st("ULeaf", 0x20, ["UGone"], [])
    d = build(leaf)
    assert tup(d, leaf) == [(0, 0x20, "UGone", "missing_parent", False, 0)]


def test_soft_is_capped_by_gap_size():
    a = st("A", 8, (), [mem("A", "v", 0)], TypeKind.STRUCT)
    b = st("B", 0xC, ["A"], [mem("B", "w", 0)], TypeKind.STRUCT)
    d = build(a, b)
    assert tup(d, a) == [(4, 8, "A", "tail", False, 4)]


def test_missing_parent():
    child = st("UChild", 0x30, ["UGone"], [mem("UChild", "v", 0x20)])
    d = build(child)
    assert tup(d, child) == [(0, 0x20, "UGone", "missing_parent", False, 0), (0x24, 0x30, "UChild", "tail", False, 0)]


def test_missing_parent_without_own_members_and_in_the_middle():
    root = st("URoot", 0x10, (), [mem("URoot", "r", 0)])
    leaf = st("ULeaf", 0x20, ["UGone", "URoot"], [])
    d = build(root, leaf)
    assert tup(d, leaf) == [
        (4, 0x10, "URoot", "tail", False, 0),
        (0x10, 0x20, "UGone", "missing_parent", False, 0),
    ]
    check_partition(d, leaf)


def test_shadowed_parent_member_still_counts():
    root = st("UObject", 8, (), [mem("UObject", "v", 0)])
    child = st("UChild", 0x10, ["UObject"], [mem("UChild", "v", 8)])
    d = build(root, child)
    assert next(iter(child.members.values())).owner == "UChild"
    assert tup(d, child) == [(4, 8, "UObject", "tail", False, 0), (0xC, 0x10, "UChild", "tail", False, 0)]
    check_partition(d, child)


def test_level_smaller_than_parent_is_clamped():
    root = st("UObject", 0x28)
    iface = st("IFace", 0, ["UObject"], [])
    leaf = st("ULeaf", 0x30, ["IFace", "UObject"], [mem("ULeaf", "v", 0x28)])
    d = build(root, iface, leaf)
    assert d.gaps(iface) == ()
    assert tup(d, leaf) == [(0, 0x28, "UObject", "header", False, 0), (0x2C, 0x30, "ULeaf", "tail", False, 0)]
    check_partition(d, leaf)


def test_empty_struct():
    a = st("A", 0, (), [], TypeKind.STRUCT)
    d = build(a)
    assert d.gaps(a) == ()


def test_alignment_fallback_for_unknown_type():
    unknown = TypeRef("FMystery")
    a = st("A", 0x20, (), [mem("A", "x", 0), mem("A", "y", 0x10, 8, unknown)], TypeKind.STRUCT)
    d = build(a)
    # alignment unknown -> largest power of two dividing 0x10, capped at 8; gap starts at 4 -> 8 < 0x10: not padding
    assert tup(d, a)[0] == (4, 0x10, "A", "hole", False, 0)
    b = st("B", 0x20, (), [mem("B", "x", 0), mem("B", "y", 8, 8, unknown)], TypeKind.STRUCT)
    d = build(b)
    assert tup(d, b)[0] == (4, 8, "B", "hole", True, 0)


def test_cached_and_pointer_size():
    a = st("A", 0x10, (), [mem("A", "x", 0), mem("A", "p", 8, 8, TypeRef("AActor", TypeKind.CLASS, "*"))], TypeKind.STRUCT)
    d = build(a)
    first = d.gaps(a)
    assert d.gaps(a) is first
    assert tup(d, a) == [(4, 8, "A", "hole", True, 0)]
    assert tup(d, a, pointer_size=4) == [(4, 8, "A", "hole", False, 0)]     # a 4-byte pointer needs no gap
    assert d.gaps(a, 4) is d.gaps(a, 4) and d.gaps(a, 4) is not d.gaps(a, 8)


def test_cache_reset_on_relink():
    a = st("A", 8, (), [], TypeKind.STRUCT)
    d = build(a)
    first = d.gaps(a)
    d._link()
    assert d.gaps(a) is not first and d.gaps(a) == first


def test_partition_over_fixture(dump: Dump):
    for ns in (dump.classes, dump.structs):
        for s in ns.values():
            check_partition(dump, s)
