import shutil

import pytest

from dumper7_pyparser import Dump, load_dump
from dumper7_pyparser.__main__ import main
from dumper7_pyparser.chains import (
    RAW_TYPES, Chain, ChainError, alignment, chain, element_size, find_paths, pair_layout, pair_struct, parse_path,
    raw_parts, raw_segment, set_element_layout,
)
from dumper7_pyparser.types import TypeKind, TypeRef

GWORLD = 1011  # fixture OFFSET_GWORLD


# -- parse_path --------------------------------------------------------------------


def test_parse_path():
    assert parse_path("UWorld.Levels[3].Actors") == [("UWorld", None, None), ("Levels", 3, None), ("Actors", None, None)]
    assert parse_path("Engine::FHitResult.Location") == [("Engine::FHitResult", None, None), ("Location", None, None)]
    assert parse_path("ULevel.Actors[0](APawn).Controller(Engine::AC)") == [
        ("ULevel", None, None), ("Actors", 0, "APawn"), ("Controller", None, "Engine::AC")]
    for bad in ("", "UWorld.", "UWorld.Levels[x]", "UWorld.Levels[]", "1abc", "A..B", "A.B()", "A.B(1)", "A.B(C)[0]", "A.B(C)(D)"):
        with pytest.raises(ChainError):
            parse_path(bad)


# -- walking -------------------------------------------------------------------------


def test_pointer_member_then_member(dump: Dump):
    c = chain(dump, "UWorld.PersistentLevel.Actors")
    assert isinstance(c, Chain)
    assert c.base == "object" and c.root is dump.classes.UWorld and c.path == "UWorld.PersistentLevel.Actors"
    assert [h.offset for h in c.hops] == [0x30, 0x98]
    assert [h.deref for h in c.hops] == [True, False]
    assert c.offsets == [0x30, 0x98]
    assert str(c.result_type) == "TArray<AActor*>" and not c.result_is_pointer
    assert c.hops[0].member is dump.classes.UWorld.PersistentLevel


def test_chain_ending_on_pointer(dump: Dump):
    c = chain(dump, "UWorld.PersistentLevel")
    assert c.offsets == [0x30] and c.result_is_pointer


def test_tarray_index(dump: Dump):
    c = chain(dump, "UWorld.Levels[1].Actors")
    assert [(h.label, h.offset, h.deref) for h in c.hops] == [("Levels", 0x190, True), ("[1]", 8, True), ("Actors", 0x98, False)]
    assert c.hops[0].note == "read Data pointer"
    assert c.hops[1].index == 1 and c.hops[1].stride == 8 and str(c.hops[1].type) == "ULevel*"
    assert c.offsets == [0x190, 0x8, 0x98]
    assert chain(dump, "UWorld.Levels[1].Actors", pointer_size=4).offsets == [0x190, 0x4, 0x98]


def test_embedded_struct_hops_merge(dump: Dump):
    c = chain(dump, "AActor.PrimaryActorTick.TickInterval")
    assert [h.offset for h in c.hops] == [0x28, 0xC]
    assert c.offsets == [0x34]
    assert c.hops[1].member.owner == "FTickFunction"  # inherited struct member


def test_fixed_array_index(dump: Dump):
    c = chain(dump, "UWorld.ViewLocationsRenderedLastFrame[2].Z")
    assert c.hops[0].label == "ViewLocationsRenderedLastFrame[2]"
    assert c.hops[0].offset == 0x208 + 2 * 12 and c.hops[0].stride == 12
    assert c.offsets == [0x208 + 24 + 8]
    with pytest.raises(ChainError, match="out of range"):
        chain(dump, "UWorld.ViewLocationsRenderedLastFrame[4].Z")


def test_inherited_member_and_owner_forms(dump: Dump):
    assert chain(dump, "APawn.RootComponent").offsets == [0x190]
    assert chain(dump, "APawn::RootComponent").offsets == [0x190]
    assert chain(dump, "APawn::Controller").path == "APawn.Controller"
    c = chain(dump, "Engine::FHitResult.Location.X")
    assert c.offsets == [0x10] and c.root_name == "Engine::FHitResult"
    assert chain(dump, "Engine::FHitResult::Location").offsets == [0x10]


@pytest.mark.parametrize(
    "path, match",
    [
        ("Nope.X", "unknown root"),
        ("UWorld.Nope", "has no member 'Nope'"),
        ("APawn.Nope", "searched APawn, AActor, UObject"),
        ("UWorld.Levels.Actors", "add an index"),
        ("UWorld.PersistentLevel[0]", "not an indexable array"),
        ("UWorld.ActorMap.Key", "add a slot index"),
        ("UWorld.ActorMap[0].Nope", "has no member 'Nope'"),
        ("UWorld.ActorMap[0](APawn)", "nothing to cast"),
        ("FVector.X.Y", "not a class or struct"),
        ("APawn.RootComponent.Nope", "not defined in the dump"),
        ("UWorld[0].Levels", "cannot be indexed"),
        ("GWorld[0].Levels", "cannot be indexed"),
        ("UWorld", "no member"),
    ],
)
def test_chain_errors(dump: Dump, path, match):
    with pytest.raises(ChainError, match=match):
        chain(dump, path)


def test_cast_retypes_a_pointer_to_a_subclass(dump: Dump):
    """``Actors[0](APawn)``: the element is declared AActor*, the caller knows it is a pawn."""
    c = chain(dump, "ULevel.Actors[0](APawn).Controller")
    assert c.path == "ULevel.Actors[0](APawn).Controller"
    assert [h.label for h in c.hops] == ["Actors", "[0]", "Controller"]
    element = c.hops[1]
    assert element.cast is dump.classes.APawn and element.type == TypeRef("APawn", "C", "*") and element.deref
    assert element.member is None and element.index == 0 and "deref as APawn (declared AActor*)" in element.describe()
    assert c.hops[0].cast is None and c.hops[2].cast is None
    plain = chain(dump, "ULevel.Actors[0]")
    assert c.offsets == [*plain.offsets, dump.classes.APawn.members.Controller.offset]
    # a chain may end on the cast pointer itself; a cast to the declared class is a no-op
    end = chain(dump, "ULevel.Actors[0](APawn)")
    assert end.result_is_pointer and end.result_type.name == "APawn" and end.offsets == plain.offsets
    same = chain(dump, "UWorld.PersistentLevel(ULevel).Actors")
    assert same.offsets == chain(dump, "UWorld.PersistentLevel.Actors").offsets and same.hops[0].cast is dump.classes.ULevel
    # a member pointer, cast
    assert chain(dump, "ULevel.OwningWorld(UWorld).PersistentLevel").result_type.name == "ULevel"


@pytest.mark.parametrize(
    "path, match",
    [
        ("ULevel.Actors[0](UWorld).Levels", "does not derive from AActor"),
        ("ULevel.Actors[0](ANope).Controller", "not defined in the dump"),
        ("AActor.Tags[0](APawn)", "nothing to cast"),
        ("UWorld.OwningGameInstance(UWorld)", "nothing to cast"),      # declared type not in the dump
        ("ULevel.Actors(APawn)", "nothing to cast"),                   # the array, not an element
        ("APawn(AActor).Tags", "root APawn cannot be cast"),
        ("GWorld(UWorld).Levels", "root GWorld cannot be cast"),
    ],
)
def test_cast_errors(dump: Dump, path, match):
    with pytest.raises(ChainError, match=match):
        chain(dump, path)


def test_element_size(dump: Dump):
    assert element_size(dump, TypeRef("AActor", "C", "*")) == 8
    assert element_size(dump, TypeRef("AActor", "C", "*"), pointer_size=4) == 4
    assert element_size(dump, TypeRef("FVector", "S")) == 12
    assert element_size(dump, TypeRef("int32")) == 4
    assert element_size(dump, TypeRef("FString")) == 16
    assert element_size(dump, TypeRef("EBig", "E")) == 4            # the enum's underlying type
    assert element_size(dump, TypeRef("EWorldType", "E")) == 1


def test_element_size_of_undefined_types_comes_from_the_dump_s_members(dump: Dump):
    assert dump.observed_size("FName") == 8                         # UObject.Name
    assert element_size(dump, TypeRef("FName", "S")) == 8
    assert element_size(dump, TypeRef("TWeakObjectPtr", "D", "", [TypeRef("AActor", "C", "*")])) == 8
    assert element_size(dump, TypeRef("TSubclassOf", "C", "", [TypeRef("UObject", "C", "*")])) == 8
    c = chain(dump, "AActor.Tags[2]")
    assert c.offsets == [0x198, 0x10] and str(c.result_type) == "FName"
    assert dump.observed_size("FNoSuchType") is None
    with pytest.raises(ChainError, match="unknown element size"):
        element_size(dump, TypeRef("FNoSuchType", "S"))


def test_observed_size_refuses_types_whose_members_disagree():
    from dumper7_pyparser.models import Member, Struct
    from dumper7_pyparser._namespace import Namespace

    def struct(name: str, size: int) -> Struct:
        member = Member("Value", name, TypeRef("FOdd"), 0, size)
        return Struct(name, TypeKind.STRUCT, size, (), Namespace({"Value": member}, label=name))

    agreeing = Dump(structs=Namespace({"FA": struct("FA", 8), "FB": struct("FB", 8)}, label="structs"))
    assert agreeing.observed_size("FOdd") == 8
    mixed = Dump(structs=Namespace({"FA": struct("FA", 8), "FB": struct("FB", 12)}, label="structs"))
    assert mixed.observed_size("FOdd") is None
    with pytest.raises(ChainError, match="unknown element size"):
        element_size(mixed, TypeRef("FOdd"))


# -- sparse containers -------------------------------------------------------------------


def _model_dump(*, _sizes=None, _classes=(), _parents=None, **structs):
    """A dump built from model objects: ``name=[(member, type, offset, size[, dim]), ...]``.

    ``_sizes`` maps a name to its struct size (default: the end of its last member, 0 with no members);
    ``_parents`` maps a name to its parent names;
    names in ``_classes`` are built as classes instead of structs.
    """
    from dumper7_pyparser.models import Member, Struct
    from dumper7_pyparser._namespace import Namespace

    sizes = _sizes or {}
    built, classes = {}, {}
    for name, members in structs.items():
        size = sizes.get(name, max((m[2] + m[3] for m in members), default=0))
        ns = Namespace({m[0]: Member(m[0], name, m[1], m[2], m[3], *m[4:]) for m in members}, label=name)
        if name in _classes:
            classes[name] = Struct(name, TypeKind.CLASS, size, tuple((_parents or {}).get(name, ())), ns)
        else:
            built[name] = Struct(name, TypeKind.STRUCT, size, (), ns)
    return Dump(structs=Namespace(built, label="structs"), classes=Namespace(classes, label="classes"))


def test_alignment(dump: Dump):
    assert alignment(dump, TypeRef("int32")) == 4 and alignment(dump, TypeRef("bool")) == 1
    assert alignment(dump, TypeRef("FString")) == 8                    # pointer + num + max
    assert alignment(dump, TypeRef("AActor", "C", "*")) == 8
    assert alignment(dump, TypeRef("AActor", "C", "*"), pointer_size=4) == 4
    assert alignment(dump, TypeRef("EWorldType", "E")) == 1 and alignment(dump, TypeRef("EBig", "E")) == 4
    assert alignment(dump, TypeRef("FVector", "S")) == 4               # three floats
    assert alignment(dump, TypeRef("Engine::FHitResult", "S")) == 8    # holds a TWeakObjectPtr seen at 104
    assert alignment(dump, TypeRef("FTickFunction", "S")) == 4
    assert alignment(dump, TypeRef("FName", "S")) == 8                 # UObject.Name sits at 24
    with pytest.raises(ChainError, match="unknown alignment"):
        alignment(dump, TypeRef("FNoSuchType", "S"))


def test_observed_alignment_is_the_gcd_of_offsets():
    odd = TypeRef("FOdd")
    d = _model_dump(FA=[("A", odd, 8, 8)], FB=[("B", odd, 12, 8)])
    assert d.observed_alignment("FOdd") == 4 and alignment(d, odd) == 4
    d = _model_dump(FA=[("A", odd, 16, 8)], FB=[("B", odd, 32, 8)])
    assert d.observed_alignment("FOdd") == 8                           # capped at 8
    d = _model_dump(FA=[("A", odd, 0, 8)])
    assert d.observed_alignment("FOdd") is None and alignment(d, odd) == 8   # falls back to the size
    d = _model_dump(FA=[("A", odd, 0, 12)])
    assert alignment(d, odd) == 4                                      # largest power of two dividing 12
    d = _model_dump(FA=[("A", odd, 4, 16, 2)], FB=[("B", odd, 16, 8)])
    assert d.observed_alignment("FOdd") == 4                           # a fixed array counts
    d = _model_dump(FA=[("A", TypeRef("FOdd", "S", "*"), 4, 8)])
    assert d.observed_alignment("FOdd") is None                        # pointers do not
    assert d.observed_alignment("FNoSuchType") is None


def test_simd_types_and_their_containers_are_16_aligned():
    f = TypeRef("float")
    quat = [("X", f, 0, 4), ("Y", f, 4, 4), ("Z", f, 8, 4), ("W", f, 12, 4)]
    d = _model_dump(FQuat=quat, FHolder=[("Q", TypeRef("FQuat", "S"), 0, 16), ("F", f, 16, 4)], FPlain=quat)
    assert alignment(d, TypeRef("FQuat", "S")) == 16
    assert alignment(d, TypeRef("FHolder", "S")) == 16
    assert alignment(d, TypeRef("FPlain", "S")) == 4
    assert alignment(d, TypeRef("FTransform3d", "S")) == 16            # table entry, even undefined


def test_set_element_layout(dump: Dump):
    assert set_element_layout(dump, TypeRef("int32")) == (4, 4, 12)
    assert set_element_layout(dump, TypeRef("uint8")) == (1, 1, 12)
    assert set_element_layout(dump, TypeRef("AActor", "C", "*")) == (8, 8, 16)
    assert set_element_layout(dump, TypeRef("AActor", "C", "*"), pointer_size=4) == (4, 4, 12)
    assert set_element_layout(dump, TypeRef("FVector", "S")) == (12, 4, 20)
    assert set_element_layout(dump, TypeRef("FName", "S")) == (8, 8, 16)
    assert set_element_layout(dump, TypeRef("Engine::FHitResult", "S")) == (136, 8, 144)
    with pytest.raises(ChainError):
        set_element_layout(dump, TypeRef("FNoSuchType", "S"))


def test_pair_struct(dump: Dump):
    key, value = TypeRef("FName", "S"), TypeRef("AActor", "C", "*")
    pair = pair_struct(dump, key, value)
    assert pair.name == "TPair<FName, AActor*>" and pair.kind is TypeKind.STRUCT and pair.size == 16
    assert [(m.name, m.offset, m.size, m.owner) for m in pair.members.values()] == [
        ("Key", 0, 8, pair.name), ("Value", 8, 8, pair.name)]
    assert pair_struct(dump, key, value) is pair                                        # cached
    assert dump.type_of(TypeRef("TPair", "S", "", (key, value))) is pair                # how chains find it
    assert element_size(dump, TypeRef("TPair", "S", "", (key, value))) == 16
    assert pair_layout(dump, key, value).align == 8
    # a 4-aligned FName (the engine's) next to an int32 packs tighter: 12 bytes, 20 per slot
    d = _model_dump(FA=[("Name", key, 4, 8)])
    pair = pair_struct(d, key, TypeRef("int32"))
    assert (pair.size, pair.members.Value.offset) == (12, 8)
    assert set_element_layout(d, TypeRef("TPair", "S", "", (key, TypeRef("int32")))) == (12, 4, 20)
    # and a pointer value after a 4-aligned key is pushed to 8
    pair = pair_struct(d, key, value)
    assert (pair.size, pair.members.Value.offset) == (16, 8)


def test_tmap_slot_index(dump: Dump):
    c = chain(dump, "UWorld.ActorMap[3]")
    assert [h.label for h in c.hops] == ["ActorMap", "[3]"]
    assert c.hops[0].deref and c.hops[0].note == "read Elements.Data pointer" and c.hops[0].member is dump.classes.UWorld.ActorMap
    slot = c.hops[1]
    assert slot.index == 3 and slot.stride == 24 and slot.offset == 72 and slot.member is None and not slot.deref
    assert str(slot.type) == "TPair<FName, AActor*>" and c.offsets == [0x1A0, 72]
    assert "index 3 x 24" in c.render()
    key = chain(dump, "UWorld.ActorMap[3].Key")
    assert key.offsets == [0x1A0, 72] and str(key.result_type) == "FName" and not key.result_is_pointer
    value = chain(dump, "UWorld.ActorMap[3].Value")
    assert value.offsets == [0x1A0, 80] and str(value.result_type) == "AActor*" and value.result_is_pointer
    cast = chain(dump, "UWorld.ActorMap[3].Value(APawn).Controller")
    assert cast.offsets == [0x1A0, 80, dump.classes.APawn.members.Controller.offset]
    assert cast.hops[2].cast is dump.classes.APawn and cast.path == "UWorld.ActorMap[3].Value(APawn).Controller"
    with pytest.raises(ChainError, match="has no member 'Nope'"):
        chain(dump, "UWorld.ActorMap[3].Value.Nope")
    with pytest.raises(ChainError, match="searched TPair<FName, AActor\\*>"):
        chain(dump, "UWorld.ActorMap[3].Nope")


def test_type_of_a_pair_ref_is_the_synthetic_pair_struct():
    d = _model_dump(FA=[("Name", TypeRef("int32"), 0, 4)])
    key, value = TypeRef("int32"), TypeRef("AActor", "C", "*")
    assert d.type_of(TypeRef.pair(key, value)) is d.pair_struct(key, value)


def test_set_element_layout_of_a_pair_gives_the_map_slot_stride(dump: Dump):
    key, value = dump.classes.UWorld.ActorMap.type.sub_types
    stride = chain(dump, "UWorld.ActorMap[3]").hops[1].stride
    assert set_element_layout(dump, TypeRef.pair(key, value))[2] == stride == 24


def test_tset_element_index():
    actor = TypeRef("AActor", "C", "*")
    d = _model_dump(
        FHolder=[("Ids", TypeRef("TSet", "C", "", (TypeRef("int32"),)), 0x10, 80),
                 ("Points", TypeRef("TSet", "C", "", (TypeRef("FVector", "S"),)), 0x60, 80),
                 ("Actors", TypeRef("TSet", "C", "", (actor,)), 0xB0, 80)],
        FVector=[("X", TypeRef("float"), 0, 4), ("Y", TypeRef("float"), 4, 4), ("Z", TypeRef("float"), 8, 4)],
        AActor=[("Dummy", TypeRef("int32"), 0, 4)],
    )
    c = chain(d, "FHolder.Ids[2]")
    assert c.offsets == [0x10, 24] and str(c.result_type) == "int32" and c.hops[1].stride == 12
    assert chain(d, "FHolder.Points[2].Z").offsets == [0x60, 48]       # stride 20, Z at +8
    c = chain(d, "FHolder.Actors[1]")
    assert c.offsets == [0xB0, 16] and c.result_is_pointer
    assert chain(d, "FHolder.Actors[1].Dummy").offsets == [0xB0, 16, 0]
    with pytest.raises(ChainError, match="add an index"):
        chain(d, "FHolder.Ids.X")
    with pytest.raises(ChainError, match="not a class or struct"):
        chain(d, "FHolder.Ids[0].X")


# -- global roots ----------------------------------------------------------------------


def test_gworld_root(dump: Dump):
    c = chain(dump, "GWorld.PersistentLevel.Actors[0]")
    assert c.base == "module" and c.root_name == "GWorld" and c.root is dump.classes.UWorld
    assert c.hops[0].label == "GWorld" and c.hops[0].offset == GWORLD and c.hops[0].deref
    assert str(c.hops[0].type) == "UWorld*"
    assert c.offsets == [GWORLD, 0x30, 0x98, 0x0]
    assert c.render().splitlines()[1].strip() == "[module base]"
    assert chain(dump, "OFFSET_GWORLD.PersistentLevel").offsets == [GWORLD, 0x30]
    assert chain(dump, "GWorld.PersistentLevel").path == "GWorld.PersistentLevel"


def test_other_globals(dump: Dump):
    g = chain(dump, "GObjects")
    assert g.base == "module" and g.offsets == [123] and not g.hops[0].deref and g.root is None
    assert chain(dump, "OFFSET_PROCESSEVENT").offsets == [1213]
    with pytest.raises(ChainError, match="not defined in the dump"):
        chain(dump, "GObjects.ObjObjects")
    with pytest.raises(ChainError, match="unknown root"):
        chain(dump, "INDEX_PROCESSEVENT.X")
    with pytest.raises(ChainError, match="unknown root"):
        chain(dump, "Dumper.X")


def test_missing_offsets_file(fixture_dir, tmp_path):
    for name in ("ClassesInfo.json", "StructsInfo.json"):
        shutil.copy(fixture_dir / name, tmp_path / name)
    d = load_dump(tmp_path)
    assert chain(d, "UWorld.PersistentLevel").offsets == [0x30]
    with pytest.raises(ChainError, match="OFFSET_GWORLD not present"):
        chain(d, "GWorld.PersistentLevel")


# -- rendering ------------------------------------------------------------------------


def test_render_and_str(dump: Dump):
    c = chain(dump, "UWorld.Levels[0].Actors")
    text = c.render()
    lines = text.splitlines()
    assert lines[0] == "UWorld.Levels[0].Actors"
    assert lines[1].strip() == "[UWorld instance]"
    assert "+0x190" in lines[2] and "TArray<ULevel*>" in lines[2] and "read Data pointer" in lines[2]
    assert "[0]" in lines[3] and "index 0 x 8" in lines[3] and "deref" in lines[3]
    assert lines[-1].strip() == "offsets: [0x190, 0x0, 0x98]"
    assert str(c) == "UWorld.Levels[0].Actors: 0x190 -> 0x0 -> 0x98  (TArray<AActor*>)"
    assert "\n" not in str(c)


# -- discovery ------------------------------------------------------------------------


def paths(chains):
    return [c.path for c in chains]


def test_find_paths_world_to_level(dump: Dump):
    result = find_paths(dump, "UWorld", "ULevel")
    assert paths(result) == ["UWorld.PersistentLevel", "UWorld.Levels[0]"]
    assert all(isinstance(c, Chain) and c.base == "object" for c in result)
    assert result[1].offsets == [0x190, 0x0]


def test_find_paths_from_global(dump: Dump):
    result = find_paths(dump, "GWorld", "ULevel")
    assert paths(result) == ["GWorld.PersistentLevel", "GWorld.Levels[0]"]
    assert result[0].base == "module" and result[0].offsets == [GWORLD, 0x30]


def test_find_paths_through_arrays_not_maps(dump: Dump):
    result = paths(find_paths(dump, "UWorld", "AActor"))
    assert "UWorld.PersistentLevel.Actors[0]" in result
    assert "UWorld.Levels[0].Actors[0]" in result
    assert not any("ActorMap" in p for p in result)
    assert [p.count(".") for p in result] == sorted(p.count(".") for p in result)


def test_find_paths_subclasses_and_depth(dump: Dump):
    direct = paths(find_paths(dump, "ULevel", "UObject", max_depth=1))
    # inherited members first (UObject.Outer), then own members in declaration order
    assert direct == ["ULevel.Outer", "ULevel.Actors[0]", "ULevel.OwningWorld"]
    deeper = paths(find_paths(dump, "ULevel", "UObject"))
    assert deeper[:3] == direct and "ULevel.OwningWorld.Outer" in deeper
    assert "ULevel.OwningWorld.PersistentLevel" not in deeper  # would return to the start struct
    assert paths(find_paths(dump, "ULevel", "UObject", max_depth=1, include_subclasses=False)) == ["ULevel.Outer"]
    assert paths(find_paths(dump, "UWorld", "AActor", max_depth=1)) == []
    assert paths(find_paths(dump, "UWorld", "AActor", limit=1)) == ["UWorld.PersistentLevel.Actors[0]"]
    assert paths(find_paths(dump, "APawn", "UWorld")) == []  # USceneComponent is absent: dead end


def test_find_paths_no_cycles(dump: Dump):
    # ULevel -> OwningWorld (UWorld) -> PersistentLevel (ULevel) must not recurse into itself
    result = paths(find_paths(dump, "ULevel", "ULevel", max_depth=4))
    assert result == []
    result = paths(find_paths(dump, "ULevel", "FVector", max_depth=4))
    assert "ULevel.OwningWorld.ViewLocationsRenderedLastFrame[0]" in result
    assert not any(p.count("OwningWorld") > 1 for p in result)


def test_find_paths_errors(dump: Dump):
    with pytest.raises(ChainError):
        find_paths(dump, "Nope", "ULevel")
    with pytest.raises(ChainError, match="not defined in the dump"):
        find_paths(dump, "GObjects", "ULevel")
    with pytest.raises(ChainError):
        find_paths(dump, "UWorld.Levels", "ULevel")


# -- CLI ----------------------------------------------------------------------------------


def test_cli_chain_and_paths(fixture_dir, capsys):
    assert main([str(fixture_dir), "--chain", "GWorld.Levels[0].Actors", "--paths", "UWorld", "ULevel"]) == 0
    out = capsys.readouterr().out
    assert "[module base]" in out and "offsets: [0x3F3, 0x190, 0x0, 0x98]" in out
    assert "UWorld.PersistentLevel: 0x30" in out and "UWorld.Levels[0]: 0x190 -> 0x0" in out
    assert main([str(fixture_dir), "--chain", "UWorld.Nope"]) == 1
    assert "no member" in capsys.readouterr().err
    assert main([str(fixture_dir), "--paths", "Nope", "ULevel"]) == 1


# -- characterization: the enum branches of element_size and alignment ----------------------------------------------


def _enum_dump(enum_underlying: str | None, observed_size: int | None):
    """A dump with an optional enum ``EFoo`` and an optional plain member of that type of ``observed_size`` bytes."""
    from dumper7_pyparser.models import EnumDef, Member, Struct
    from dumper7_pyparser._namespace import Namespace

    ref = TypeRef("EFoo", "E")
    members = {}
    if observed_size is not None:
        members["Value"] = Member("Value", "FHolder", ref, 4, observed_size)
    holder = Struct("FHolder", TypeKind.STRUCT, 16, (), Namespace(members, label="FHolder"))
    enums = {}
    if enum_underlying is not None:
        enums["EFoo"] = EnumDef("EFoo", enum_underlying, Namespace({"A": 0}, label="EFoo"))
    return Dump(structs=Namespace({"FHolder": holder}, label="structs"), enums=Namespace(enums, label="enums")), ref


def test_undefined_enum_sizes_from_the_observed_member_and_aligns_to_1():
    d, ref = _enum_dump(None, 4)
    assert element_size(d, ref) == 4 and alignment(d, ref) == 1


def test_enum_with_unknown_underlying_type_sizes_from_the_observed_member_and_aligns_to_1():
    d, ref = _enum_dump("", 4)
    assert element_size(d, ref) == 4 and alignment(d, ref) == 1


def test_enum_with_unknown_underlying_type_and_no_observed_size():
    d, ref = _enum_dump("", None)
    with pytest.raises(ChainError, match="unknown element size"):
        element_size(d, ref)
    assert alignment(d, ref) == 1


def test_enum_with_primitive_underlying_type_uses_it_for_size_and_alignment():
    for underlying, expected in (("uint8", 1), ("int32", 4)):
        d, ref = _enum_dump(underlying, 8)          # the observed size is ignored when the enum is usable
        assert element_size(d, ref) == expected and alignment(d, ref) == expected


# -- raw offset segments --------------------------------------------------------------------


def _raw_dump():
    """``FOpaque`` is 0x12 bytes with no members; it is the value of a map and an array element, and a class too."""
    i32, name = TypeRef("int32"), TypeRef("FName", "S")
    opaque = TypeRef("FOpaque", "S")
    return _model_dump(
        FOpaque=[], _sizes={"FOpaque": 0x12, "UOpaque": 0x20, "UBase": 0x10, "UDerived": 0x30}, _classes=("UOpaque", "AHolder", "UBase", "UDerived"),
        UOpaque=[],
        UBase=[], UDerived=[],
        _parents={"UDerived": ("UBase",)},
        AHolder=[
            ("Count", i32, 0, 4),
            ("Inline", opaque, 8, 0x12),
            ("Ptr", TypeRef("UOpaque", "C", "*"), 0x20, 8),
            ("Map", TypeRef("TMap", "S", "", (name, opaque)), 0x28, 80),
            ("Items", TypeRef("TArray", "S", "", (opaque,)), 0x78, 16),
            ("Arr", opaque, 0x90, 0x24, 2),
            ("Ptrs", TypeRef("TArray", "S", "", (TypeRef("UOpaque", "C", "*"),)), 0xB8, 16),
            ("Base", TypeRef("UBase", "C", "*"), 0xC8, 8),
            ("Tag", name, 0x88, 8),                                            # gives FName its observed size
        ],
    )


def test_raw_segment_is_canonical_and_round_trips():
    assert raw_segment(4, "float") == "@0x04:float"
    assert raw_segment(0x10, "uint8") == "@0x10:uint8"
    assert raw_segment(0x1234, "int64") == "@0x1234:int64"
    assert "float" in RAW_TYPES and len(RAW_TYPES) == 11
    for offset in (0, 4, 0x12, 0x1234):
        for type_ in RAW_TYPES:
            assert parse_path(f"A.{raw_segment(offset, type_)}") == [("A", None, None), (raw_segment(offset, type_), None, None)]
    with pytest.raises(ChainError, match="raw type"):
        raw_segment(4, "Float")
    with pytest.raises(ChainError, match="offset"):
        raw_segment(-1, "int32")


@pytest.mark.parametrize("token, canonical", [
    ("@0x4:float", "@0x04:float"), ("@0X04:int32", "@0x04:int32"), ("@4:uint8", "@0x04:uint8"),
    ("@0x0a:int64", "@0x0A:int64"), ("@16:bool", "@0x10:bool"), ("@0x100:double", "@0x100:double"),
])
def test_parse_path_canonicalises_a_raw_segment(token, canonical):
    assert parse_path(f"A.B.{token}") == [("A", None, None), ("B", None, None), (canonical, None, None)]


@pytest.mark.parametrize("token", [
    "@0x04:int32[0]", "@0x04:int32(UFoo)", "Foo::@0x04:int32", "@0x04", "@0x04:Float", "@0xZZ:int32",
    "@:int32", "@0x04:", "@-4:int32", "@0x04:int32:int32", "@ 4:int32", "@0x04:string",
])
def test_parse_path_refuses_a_malformed_raw_segment(token):
    with pytest.raises(ChainError, match="bad path element"):
        parse_path(f"A.{token}")


def test_raw_segment_on_a_struct():
    d = _raw_dump()
    c = chain(d, "AHolder.Inline.@0x04:float")
    assert c.path == "AHolder.Inline.@0x04:float" and c.offsets == [8 + 4]
    last = c.hops[-1]
    assert (last.label, last.offset, str(last.type), last.deref, last.index) == ("@0x04:float", 4, "float", False, None)
    assert last.member is not None and (last.member.name, last.member.owner) == ("@0x04:float", "FOpaque")
    assert (last.member.offset, last.member.size, str(last.member.type)) == (4, 4, "float")
    assert c.result_type == TypeRef("float") and not c.result_is_pointer
    assert chain(d, "AHolder.Inline.@4:float").path == "AHolder.Inline.@0x04:float"       # canonical path
    assert chain(d, "FOpaque.@0x10:uint16").offsets == [0x10]                              # a struct root
    assert chain(d, "AHolder.Inline.@0x00:int64").offsets == [8]


def test_raw_segment_through_a_map_slot_and_an_array_element():
    d = _raw_dump()
    c = chain(d, "AHolder.Map[3].Value.@0x04:float")
    member = d.classes.AHolder.Map
    stride = c.hops[1].stride
    value_offset = c.hops[2].offset
    assert c.offsets == [member.offset, 3 * stride + value_offset + 4]
    assert c.path == "AHolder.Map[3].Value.@0x04:float" and c.hops[-1].label == "@0x04:float"
    a = chain(d, "AHolder.Items[2].@0x08:int64")
    assert a.offsets == [0x78, 2 * a.hops[1].stride + 8] and a.hops[1].stride >= 0x12


def test_raw_segment_after_a_pointer_hop():
    d = _raw_dump()
    c = chain(d, "AHolder.Ptr.@0x18:int64")
    assert c.offsets == [0x20, 0x18] and c.hops[-1].label == "@0x18:int64"
    cast = chain(d, "AHolder.Ptr(UOpaque).@0x00:int32")
    assert cast.offsets == [0x20, 0] and cast.path == "AHolder.Ptr(UOpaque).@0x00:int32"


def test_raw_segment_on_a_class_root_and_on_a_pair_slot():
    d = _raw_dump()
    assert chain(d, "UOpaque.@0x1C:float").offsets == [0x1C]                  # reading a class's bytes is allowed
    slot = chain(d, "AHolder.Map[1].@0x00:int32")                              # the pair itself (parser reads anything in bounds)
    assert slot.offsets[0] == 0x28 and slot.hops[-1].member.owner.startswith("TPair<")


def test_raw_segment_pins():
    d = _raw_dump()
    # after a fixed-array element: the element's struct bounds apply
    a = chain(d, "AHolder.Arr[1].@0x0E:int32")
    assert a.offsets == [0x90 + 0x12 + 0x0E] and a.hops[-1].member.owner == "FOpaque"
    with pytest.raises(ChainError, match="FOpaque is 0x12 bytes"):
        chain(d, "AHolder.Arr[1].@0x0F:int32")
    # after a pointer element of a TArray
    p = chain(d, "AHolder.Ptrs[1].@0x1C:int32")
    assert p.offsets == [0xB8, 8, 0x1C]
    with pytest.raises(ChainError, match="UOpaque is 0x20 bytes"):
        chain(d, "AHolder.Ptrs[1].@0x1D:int32")
    # a cast: bounds use the cast target (UDerived 0x30), not the declared UBase (0x10)
    with pytest.raises(ChainError, match="UBase is 0x10 bytes"):
        chain(d, "AHolder.Base.@0x20:int32")
    assert chain(d, "AHolder.Base(UDerived).@0x2C:int32").offsets == [0xC8, 0x2C]
    with pytest.raises(ChainError, match="UDerived is 0x30 bytes"):
        chain(d, "AHolder.Base(UDerived).@0x2D:int32")


def test_raw_segment_on_a_global_root_is_pinned(dump: Dump):
    # GWorld is a UWorld*: the raw hop lands inside the pointed-at UWorld, after the pointer read
    c = chain(dump, "GWorld.@0x08:uint32")
    assert c.base == "module" and c.offsets == [GWORLD, 8]


def test_raw_segment_offsets_are_capped():
    for token in ("@" + "9" * 5000 + ":int32", "@0x" + "F" * 9 + ":int32", "@" + "1" * 11 + ":int32", "@4294967296:float"):
        with pytest.raises(ChainError, match="bad path element"):
            parse_path(f"A.{token}")
    assert parse_path("A.@0xFFFFFFFF:int8")[1][0] == "@0xFFFFFFFF:int8"
    assert parse_path("A.@4294967295:int8")[1][0] == "@0xFFFFFFFF:int8"
    assert raw_segment(0xFFFFFFFF, "int8") == "@0xFFFFFFFF:int8"
    with pytest.raises(ChainError, match="offset"):
        raw_segment(0x100000000, "int8")


def test_a_trailing_newline_inside_a_path_is_refused():
    for path in ("A.@4:float\n.B", "A.B\n.C", "A.B[1]\n"[:-1] + "\n.C"):
        with pytest.raises(ChainError, match="bad path element"):
            parse_path(path)
    assert parse_path("  A.B\n") == [("A", None, None), ("B", None, None)]       # the whole path is still stripped


def test_a_malformed_raw_token_says_what_is_expected():
    with pytest.raises(ChainError, match=r"hex \(0x4\) or decimal.*RAW_TYPES"):
        parse_path("A.@0x04:Float")


def test_raw_segment_render_shows_the_label():
    text = chain(_raw_dump(), "AHolder.Inline.@0x04:float").render()
    assert "@0x04:float : float" in text and "+0x4" in text and text.splitlines()[0] == "AHolder.Inline.@0x04:float"


def test_raw_segment_fits_exactly_at_the_end_of_the_struct():
    d = _raw_dump()
    assert chain(d, "AHolder.Inline.@0x0E:int32").offsets == [8 + 0x0E]        # 0x0E + 4 = 0x12
    assert chain(d, "AHolder.Inline.@0x11:uint8").offsets == [8 + 0x11]


@pytest.mark.parametrize("path, message", [
    ("AHolder.Inline.@0x0F:int32", r"FOpaque is 0x12 bytes"),                 # 0x0F + 4 > 0x12
    ("AHolder.Inline.@0x12:uint8", r"FOpaque is 0x12 bytes"),
    ("AHolder.Inline.@0x0C:int64", r"FOpaque is 0x12 bytes"),
    ("AHolder.Inline.@0x04:float.Foo", "must be the last"),
    ("AHolder.Inline.@0x04:float.@0x00:int8", "must be the last"),
    ("@0x04:int32", "cannot start with a raw segment"),
    ("@0x04:int32.Foo", "cannot start with a raw segment"),
    ("AHolder.Count.@0x00:int32", "not a class or struct"),                     # a primitive
    ("AHolder.@0x00:int32.Inline", "must be the last"),
    ("AHolder.Items.@0x00:int32", "add an index"),                              # a container
    ("AHolder.Map.@0x00:int32", "add a slot index"),
])
def test_raw_segment_errors(path, message):
    with pytest.raises(ChainError, match=message):
        chain(_raw_dump(), path)


def test_raw_segment_root_is_refused_before_the_root_is_resolved(dump: Dump):
    with pytest.raises(ChainError, match="cannot start with a raw segment"):
        chain(dump, "@0x04:int32")
    with pytest.raises(ChainError, match="bad path element"):
        chain(dump, "UWorld.@0x04:Float")
    with pytest.raises(ChainError, match="must be the last"):
        chain(dump, "UWorld.@0x04:int32.Foo")


def test_raw_segment_on_the_fixture_dump(dump: Dump):
    base = chain(dump, "UWorld.@0x08:uint32")
    assert base.offsets == [8] and base.result_type == TypeRef("uint32")
    size = dump.classes.UWorld.size
    with pytest.raises(ChainError, match=f"UWorld is 0x{size:X} bytes"):
        chain(dump, f"UWorld.@0x{size - 3:X}:int32")


@pytest.mark.parametrize("token, expected", [
    ("@0x04:float", (4, "float")), ("@4:float", (4, "float")), ("@0X0aB:uint8", (0xAB, "uint8")),
    ("@0xFFFFFFFF:int8", (0xFFFFFFFF, "int8")), ("@0x04:Float", None), ("@4:string", None), ("@0x04", None),
    ("Foo", None), ("Foo[1]", None), ("@" + "9" * 5000 + ":int32", None), ("@0x" + "F" * 9 + ":int32", None),
    ("@4294967296:float", None), ("@4294967295:float", (0xFFFFFFFF, "float")),
    ("@0x04:float\n", None), ("@0x04:float(UFoo)", None), ("", None),
])
def test_raw_parts(token, expected):
    assert raw_parts(token) == expected
