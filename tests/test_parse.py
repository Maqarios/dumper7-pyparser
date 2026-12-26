import pytest

from dumper7_pyparser import (
    PROPERTY_NET,
    PROPERTY_REP_NOTIFY,
    PROPERTY_REP_SKIP,
    Dump,
    DumpFormatError,
    Member,
    TypeKind,
    TypeRef,
)
from dumper7_pyparser.types import HANDLE_FAMILIES, PLAIN_DEREF_FAMILIES
from dumper7_pyparser._parse import parse_enums, parse_functions, parse_member, parse_offsets, parse_structs


# -- TypeRef ---------------------------------------------------------------------


def test_typeref_from_raw_and_str():
    raw = ["TMap", "C", "", [["FName", "S", "", []], ["AActor", "C", "*", []]]]
    ref = TypeRef.from_raw(raw)
    assert ref.name == "TMap" and ref.kind is TypeKind.CLASS and not ref.is_pointer and ref.is_template
    assert [s.name for s in ref.sub_types] == ["FName", "AActor"]
    assert ref.sub_types[1].is_pointer
    assert str(ref) == "TMap<FName, AActor*>"
    assert ref.to_raw() == raw


def test_typeref_reference_and_short_arrays():
    assert str(TypeRef.from_raw(["FVector", "S", "", []], is_reference=True)) == "FVector&"
    assert str(TypeRef.from_raw(["UClass", "C", "*"])) == "UClass*"
    assert TypeRef.from_raw(["int32"]).kind is TypeKind.DEFAULT


def test_is_pair_table():
    k, v = TypeRef("FName", TypeKind.STRUCT), TypeRef("AActor", TypeKind.CLASS, "*")
    assert TypeRef("TPair", TypeKind.STRUCT, "", (k, v)).is_pair
    assert not TypeRef("TPair", TypeKind.STRUCT, "*", (k, v)).is_pair
    assert not TypeRef("TPair", TypeKind.STRUCT, "", (k,)).is_pair
    assert not TypeRef("TPair", TypeKind.STRUCT).is_pair
    assert TypeRef("TPair", TypeKind.STRUCT, "", (k, v, k)).is_pair
    assert TypeRef("TPair", TypeKind.CLASS, "", (k, v)).is_pair
    assert not TypeRef("TMap", TypeKind.CLASS, "", (k, v)).is_pair
    assert not TypeRef("FVector", TypeKind.STRUCT).is_pair


@pytest.mark.parametrize("name, family", [
    ("TArray", "array"), ("TSet", "set"), ("TMap", "map"), ("TPair", "pair"), ("TSubclassOf", "class_ref"),
    ("TScriptInterface", "interface"), ("TWeakObjectPtr", "weak"), ("TSoftObjectPtr", "soft"),
    ("TSoftClassPtr", "soft_class"), ("TLazyObjectPtr", "lazy"), ("TOptional", "optional"),
    ("FOptionalProperty_", "optional_untyped"), ("TFieldPath", "field_path"), ("FDelegateProperty_", "delegate"),
    ("FMulticastInlineDelegateProperty_", "multicast_delegate"), ("FMulticastSparseDelegateProperty_", "sparse_delegate"),
    ("FName", "name"), ("FString", "string"), ("FUtf8StrProperty_", "utf8_string"), ("FAnsiStrProperty_", "ansi_string"),
    ("FText", "text"), ("float", ""), ("AActor", ""), ("FVector", ""), ("", ""),
])
def test_family_names_what_a_type_name_means(name, family):
    assert TypeRef(name).family == family


def test_family_ignores_kind_pointer_ness_and_arguments():
    arg = TypeRef("AActor", "C", "*")
    for kind in ("C", "D", "S"):
        assert TypeRef("TWeakObjectPtr", kind, "", (arg,)).family == "weak"
    assert TypeRef("TWeakObjectPtr", "D", "*").family == "weak"        # a name test: check is_pointer separately
    assert TypeRef("TSubclassOf", "C", "", (arg,)).family == "class_ref"


def test_family_is_not_stored_and_costs_no_field():
    assert "family" not in TypeRef.__slots__
    assert "family" not in TypeRef("TArray").to_raw()
    assert isinstance(TypeRef.family, property)


def test_family_groups():
    assert HANDLE_FAMILIES == {"weak", "soft", "soft_class", "lazy"}
    assert PLAIN_DEREF_FAMILIES == {"class_ref", "interface"}
    assert not HANDLE_FAMILIES & PLAIN_DEREF_FAMILIES
    import dumper7_pyparser
    assert dumper7_pyparser.HANDLE_FAMILIES is HANDLE_FAMILIES and dumper7_pyparser.PLAIN_DEREF_FAMILIES is PLAIN_DEREF_FAMILIES


def test_typeref_pair_builds_the_tmap_slot_type():
    k, v = TypeRef("FName", TypeKind.STRUCT), TypeRef("AActor", TypeKind.CLASS, "*")
    pair = TypeRef.pair(k, v)
    assert pair == TypeRef("TPair", TypeKind.STRUCT, "", (k, v))
    assert pair.is_pair and pair.sub_types == (k, v)
    assert str(pair) == "TPair<FName, AActor*>"


def test_unqualified_takes_the_part_after_the_last_separator():
    import dumper7_pyparser

    assert dumper7_pyparser.unqualified("Pkg::X") == "X"
    assert dumper7_pyparser.unqualified("A::B::C") == "C"
    assert dumper7_pyparser.unqualified("X") == "X"
    assert dumper7_pyparser.unqualified("") == ""
    assert "unqualified" in dumper7_pyparser.__all__
    from dumper7_pyparser.types import unqualified

    assert unqualified("A::B::C") == "C"


def test_typeref_accepts_bare_kind_letter():
    assert TypeRef("AActor", "C", "*") == TypeRef("AActor", TypeKind.CLASS, "*")
    assert TypeRef("X", "S", "", [TypeRef("int32")]).sub_types == (TypeRef("int32"),)
    with pytest.raises(DumpFormatError):
        TypeRef("X", "Q")


def test_typeref_errors():
    with pytest.raises(DumpFormatError):
        TypeRef.from_raw("int")
    with pytest.raises(DumpFormatError):
        TypeRef.from_raw(["X", "Q", "", []])
    with pytest.raises(DumpFormatError):
        TypeRef.from_raw(["X", "D", "", "bad"])


# -- structs -------------------------------------------------------------------------


def test_struct_fields(dump: Dump):
    world = dump.classes.UWorld
    assert world.kind is TypeKind.CLASS and world.is_class
    assert world.size == 2048
    assert world.parents == ("UObject",)
    assert list(world.own_members)[:2] == ["PersistentLevel", "Levels"]
    assert not dump.structs.FVector.is_class


def test_member_fields(dump: Dump):
    m = dump.classes.UWorld.PersistentLevel
    assert (m.name, m.owner, m.offset, m.size, m.array_dim, m.bit_offset) == ("PersistentLevel", "UWorld", 48, 8, 1, None)
    assert m.type == TypeRef("ULevel", TypeKind.CLASS, "*")
    assert not m.is_bitfield
    assert int(m) == 48 and hex(m) == "0x30"


def test_bitfield_and_array_members(dump: Dump):
    bit = dump.classes.AActor.bHidden
    assert bit.is_bitfield and bit.bit_offset == 1 and bit.offset == 88
    arr = dump.classes.UWorld.ViewLocationsRenderedLastFrame
    assert arr.array_dim == 4 and arr.size == 48 and arr.element_size == 12
    assert "[4]" in str(arr) and "bit 1" in str(bit)


def test_nested_template_types(dump: Dump):
    assert str(dump.classes.UWorld.ActorMap.type) == "TMap<FName, AActor*>"
    assert str(dump.classes.UWorld.GameStateClass.type) == "TSubclassOf<AGameStateBase*>"
    assert str(dump.classes.UWorld.WorldType.type) == "EWorldType"
    assert dump.classes.UWorld.WorldType.type.kind is TypeKind.ENUM


def test_struct_parse_tolerates_variants():
    ns = parse_structs(
        [{"A": [{"__InheritInfo": []}, {"__MDKClassSize": [0, 16]}, {"__Unknown": 1}, {"X": [["int32", "D", "", []], 0, 4]}]}],
        TypeKind.STRUCT,
        label="t",
    )
    assert ns.A.size == 16
    assert ns.A.X.array_dim == 1 and ns.A.X.bit_offset is None
    neg = parse_structs([{"B": [{"Y": [["int32", "D", "", []], 0, 4, 1, -1]}]}], TypeKind.STRUCT, label="t")
    assert neg.B.Y.bit_offset is None


@pytest.mark.parametrize(
    "entry",
    [
        [{"A": "not a list"}],
        [{"A": [{"X": [["int32", "D", "", []], 0]}]}],
        [{"A": [{"X": [["int32", "D", "", []], "0", 4]}]}],
        [{"A": [{"__InheritInfo": "UObject"}]}],
        ["not an object"],
    ],
)
def test_struct_parse_errors(entry):
    with pytest.raises(DumpFormatError):
        parse_structs(entry, TypeKind.CLASS, label="t")


# -- enums -------------------------------------------------------------------------


def test_enum_fields(dump: Dump):
    e = dump.enums.EWorldType
    assert e.underlying_type == "uint8"
    assert e.Game == 1 and e["PIE"] == 3
    assert e.name_of(7) == "Inactive" and e.name_of(99) is None
    assert list(e)[:2] == [("None", 0), ("Game", 1)]
    assert len(e) == 9 and "Editor" in e
    assert dump.enums.EBig.B == 65536 and dump.enums.EBig.underlying_type == "uint32"
    with pytest.raises(AttributeError):
        e.Missing


def test_enum_parse_variants_and_errors():
    bare = parse_enums([{"E": [{"A": 1}]}])
    assert bare.E.A == 1 and bare.E.underlying_type == ""
    with pytest.raises(DumpFormatError):
        parse_enums([{"E": [[{"A": "x"}], "uint8"]}])
    with pytest.raises(DumpFormatError):
        parse_enums([{"E": 5}])


# -- functions ---------------------------------------------------------------------


def test_function_fields(dump: Dump):
    f = dump.functions.AActor.K2_SetActorLocation
    assert f.owner == "AActor" and f.offset == 123456 and int(f) == 123456
    assert str(f.return_type) == "bool"
    assert [p.name for p in f.params] == ["NewLocation", "bSweep", "SweepHitResult", "bTeleport"]
    assert f.params[0].is_reference and not f.params[1].is_reference
    assert str(f.params[2].type) == "Engine::FHitResult&"
    assert f.flags == ("Final", "Native", "Public", "BlueprintCallable")
    assert f.has_flag("Native") and not f.has_flag("Const")
    assert f.signature == "bool K2_SetActorLocation(FVector& NewLocation, bool bSweep, Engine::FHitResult& SweepHitResult, bool bTeleport)"
    assert dump.functions.AActor.K2_DestroyActor.signature == "void K2_DestroyActor()"
    assert str(dump.functions.UWorld.GetLevels.return_type) == "TArray<ULevel*>"


def test_function_parse_direct_shape_and_errors():
    ns = parse_functions([{"A": {"F": [["void", "D", "", []], [], 1, "Native"]}}])
    assert ns.A.F.flags == ("Native",)
    with pytest.raises(DumpFormatError):
        parse_functions([{"A": [{"F": [["void", "D", "", []], []]}]}])
    with pytest.raises(DumpFormatError):
        parse_functions([{"A": [{"F": [["void", "D", "", []], [["int", "D", "", []]], 1, ""]}]}])
    with pytest.raises(DumpFormatError):
        parse_functions([{"A": 3}])


# -- offsets -----------------------------------------------------------------------


def test_offsets(dump: Dump):
    assert dump.offsets.OFFSET_GWORLD == 1011
    assert dump.offsets.Dumper == 7
    assert dump.offsets["INDEX_PROCESSEVENT"] == 67
    assert next(iter(dump.offsets)) == "Dumper"


def test_offsets_object_shape_and_errors():
    assert parse_offsets([{"A": 1}, ["B", 2]]) == {"A": 1, "B": 2}
    with pytest.raises(DumpFormatError):
        parse_offsets([["A"]])
    with pytest.raises(DumpFormatError):
        parse_offsets([["A", "x"]])
    with pytest.raises(DumpFormatError):
        parse_offsets([5])


@pytest.mark.parametrize("old, new, family", [
    ("UDelegateProperty_", "FDelegateProperty_", "delegate"),
    ("UMulticastDelegateProperty_", "FMulticastInlineDelegateProperty_", "multicast_delegate"),
])
def test_old_ue4_delegate_names_parse_as_the_f_names(old, new, family):
    ref = TypeRef.from_raw([old, "D", "", []])
    assert ref == TypeRef(new) and ref.name == new and ref.family == family
    inside = TypeRef.from_raw(["TArray", "C", "", [[old, "D", "", []]]])
    assert inside.sub_types[0].name == new


def test_other_names_are_not_aliased():
    for name in ("UObject", "UDelegateProperty", "UMulticastDelegateProperty_X", "FMulticastSparseDelegateProperty_"):
        assert TypeRef.from_raw([name, "C", "*", []]).name == name


# -- property flags --------------------------------------------------------------

_INT = ["int32", "D", "", []]


def _member(*tail: object) -> Member:
    return parse_member("S", "M", [_INT, 8, 4, *tail])


@pytest.mark.parametrize(("tail", "bit_offset", "flags"), [
    ((), None, None),
    ((1,), None, None),
    ((1, 3), 3, None),
    ((1, -1), None, None),
    ((1, -1, 0), None, 0),
    ((1, 3, 0x20), 3, 0x20),
    ((2, -1, 0x1_0000_0020), None, 0x1_0000_0020),
    ((1, -1, (1 << 64) - 1), None, (1 << 64) - 1),
])
def test_member_tuple_of_four_five_and_six_elements(tail, bit_offset, flags):
    m = _member(*tail)
    assert (m.array_dim, m.bit_offset, m.property_flags) == (tail[0] if tail else 1, bit_offset, flags)


@pytest.mark.parametrize("bad", [-1, 1 << 64, "0x20", 1.5, True, None, ["Net"]])
def test_property_flags_must_be_an_unsigned_64_bit_integer(bad):
    with pytest.raises(DumpFormatError, match=r"S\.M propertyFlags"):
        _member(1, -1, bad)


def test_member_shape_error_names_property_flags():
    with pytest.raises(DumpFormatError, match=r"propertyFlags\?"):
        parse_member("S", "M", [_INT, 8])


@pytest.mark.parametrize(("flags", "replicated", "notify", "skip"), [
    (None, None, None, None),
    (0, False, False, False),
    (PROPERTY_NET, True, False, False),
    (PROPERTY_NET | PROPERTY_REP_NOTIFY, True, True, False),
    (PROPERTY_REP_NOTIFY, False, False, False),
    (PROPERTY_REP_SKIP, False, False, True),
    (PROPERTY_NET | PROPERTY_REP_SKIP | PROPERTY_REP_NOTIFY, False, False, True),
    ((1 << 56) | PROPERTY_NET, True, False, False),
    (1 << 56, False, False, False),
])
def test_replication_properties(flags, replicated, notify, skip):
    m = Member("M", "S", TypeRef("int32"), 0, 4, property_flags=flags)
    assert (m.is_replicated, m.rep_notify, m.rep_skip) == (replicated, notify, skip)


def test_property_flag_bits():
    assert (PROPERTY_NET, PROPERTY_REP_SKIP, PROPERTY_REP_NOTIFY) == (0x20, 0x8000_0000, 0x1_0000_0000)
