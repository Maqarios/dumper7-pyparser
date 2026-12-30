import random
import shutil
from functools import partial

import pytest

from dumper7_pyparser import Dump, load_dump
from dumper7_pyparser._namespace import Namespace
from dumper7_pyparser.models import EnumDef, Member, Struct
from dumper7_pyparser.__main__ import main
from dumper7_pyparser.chains import (
    RAW_POINTER, RAW_TYPES, Chain, ChainError, alignment, chain, element_size, find_paths, pair_layout, pair_struct, parse_path,
    raw_cast, raw_parts, raw_segment, set_element_layout,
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


def test_enum_with_primitive_underlying_type_uses_it_for_size_and_alignment_when_no_member_says_otherwise():
    for underlying, expected in (("uint8", 1), ("int32", 4)):
        d, ref = _enum_dump(underlying, None)
        assert element_size(d, ref) == expected and alignment(d, ref) == expected


@pytest.mark.parametrize("underlying, member", [("uint16", 1), ("uint8", 4), ("int32", 1)])
def test_the_size_the_members_have_beats_the_enum_underlying_type(underlying, member):
    d, ref = _enum_dump(underlying, member)
    assert element_size(d, ref) == member and alignment(d, ref) == member


def _sized_enum_dump(*member_sizes):
    """``EMode`` says uint16; ``FSeen`` has one plain member of it per entry of ``member_sizes``. ``AHolder`` has containers of it."""
    mode = TypeRef("EMode", "E")

    def template(n, *args):
        return TypeRef(n, "D", "", args)

    d = _model_dump(
        _sizes={"AHolder": 0x200},
        FSeen=[(f"M{i}", mode, 8 * i, size) for i, size in enumerate(member_sizes)],
        AHolder=[("List", template("TArray", mode), 0x00, 16), ("Set", template("TSet", mode), 0x10, 80),
                 ("Map", template("TMap", mode, mode), 0x60, 80)],
    )
    enum = EnumDef("EMode", "uint16", Namespace({"A": 0}, label="EMode"))
    return Dump(structs=d.structs, enums=Namespace({"EMode": enum}, label="enums")), mode


def test_enum_member_size_reaches_single_values_and_container_strides():
    d, mode = _sized_enum_dump(1)
    assert element_size(d, mode) == 1 and alignment(d, mode) == 1
    assert chain(d, "AHolder.@0x100:EMode", typed=True).hops[0].member.size == 1
    for typed, path in ((False, "AHolder.List[3]"), (True, "AHolder.@0x100:TArray<EMode>[3]")):
        assert chain(d, path, typed=typed).offsets[-1] == 3
    assert set_element_layout(d, mode) == (1, 1, 12) and chain(d, "AHolder.Set[2]").offsets == [0x10, 24]
    layout = pair_layout(d, mode, mode)
    assert (layout.value_offset, layout.size, layout.align) == (1, 2, 1) and chain(d, "AHolder.Map[1].Value").offsets == [0x60, 13]


@pytest.mark.parametrize("member_sizes", [(), (1, 4)])
def test_enum_without_one_member_size_falls_back_to_the_underlying_type(member_sizes):
    d, mode = _sized_enum_dump(*member_sizes)
    assert element_size(d, mode) == 2 and alignment(d, mode) == 2
    assert chain(d, "AHolder.List[3]").offsets == [0, 6]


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


# -- object-pointer-like members, handles, synthetic structs ---------------------------------------


def _ptr(name: str) -> TypeRef:
    return TypeRef(name, "C", "*")


def _tmpl(name: str, *args: TypeRef, kind: str = "D") -> TypeRef:
    return TypeRef(name, kind, "", args)


def _exotic(fname: int = 8, *, delegate: bool = True, optionals: bool = True, field_path: int | None = 32):
    """UObject / UClass / AFoo (< UObject) / ABar (< AFoo) and an ``AOwner`` holding one member of each exotic type.

    ``fname`` is the FName width (8, or PAYDAY 3's 12); sizes that depend on it follow.
    """
    f, i32, i64, boolean = TypeRef("float"), TypeRef("int32"), TypeRef("int64"), TypeRef("bool")
    name, foo = TypeRef("FName"), _ptr("AFoo")
    weak, soft = _tmpl("TWeakObjectPtr", foo), _tmpl("TSoftObjectPtr", foo)
    soft_class, lazy = _tmpl("TSoftClassPtr", _ptr("UClass")), _tmpl("TLazyObjectPtr", foo)
    class_ref = _tmpl("TSubclassOf", foo, kind="C")
    iface = _tmpl("TScriptInterface", _ptr("IFoo"))
    owner = [
        ("Weak", weak, 0x20, 8), ("Soft", soft, 0x28, 40), ("SoftClass", soft_class, 0x50, 40), ("Lazy", lazy, 0x78, 24),
        ("ClassRef", class_ref, 0x90, 8), ("Iface", iface, 0x98, 16), ("Items", _tmpl("TArray", weak, kind="C"), 0xA8, 16),
        ("SoftMap", _tmpl("TMap", name, soft, kind="C"), 0xB8, 80), ("Slots", foo, 0x108, 32, 4),
        ("WeakSlots", weak, 0x128, 32, 4), ("Classes", class_ref, 0x148, 16, 2),
        ("Multi", TypeRef("FMulticastInlineDelegateProperty_"), 0x160, 16),
        ("Tag", name, 0x170, fname),
        ("Opaque", TypeRef("FOptionalProperty_"), 0x200, 0x30), ("OpaqueArr", TypeRef("FOptionalProperty_"), 0x240, 0x20, 2),
        ("OpaqueItems", _tmpl("TArray", TypeRef("FOptionalProperty_"), kind="C"), 0x270, 16),
        ("WeakMap", _tmpl("TMap", name, weak, kind="C"), 0x280, 80),
        ("Sets", _tmpl("TSet", weak, kind="C"), 0x2D0, 80),
    ]
    if delegate:
        owner.append(("Single", TypeRef("FDelegateProperty_"), 0x320, 8 + fname))
        owner.append(("DelegateMap", _tmpl("TMap", name, TypeRef("FMulticastInlineDelegateProperty_"), kind="C"), 0x350, 80))
    if optionals:
        opt = lambda t: _tmpl("TOptional", t)       # noqa: E731
        owner += [("OptF", opt(f), 0x3A0, 8), ("OptI64", opt(i64), 0x3A8, 16), ("OptP", opt(foo), 0x3B8, 8),
                  ("OptItems", _tmpl("TArray", opt(i32), kind="C"), 0x3C0, 16)]
    if field_path:
        owner.append(("Path", _tmpl("TFieldPath", TypeRef("FProperty", "S")), 0x3D0, field_path))
    return _model_dump(
        _classes=("UObject", "UClass", "AFoo", "ABar", "AOwner"),
        _parents={"UClass": ("UObject",), "AFoo": ("UObject",), "ABar": ("AFoo",), "AOwner": ("UObject",)},
        _sizes={"UObject": 0x20, "UClass": 0x40, "AFoo": 0x40, "ABar": 0x50, "AOwner": 0x400},
        UObject=[("Name", name, 8, fname)],
        UClass=[("ClassDefaultObject", _ptr("UObject"), 0x30, 8)],
        AFoo=[("Health", f, 0x20, 4), ("Flag", boolean, 0x24, 1), ("Buddy", weak, 0x28, 8)],
        ABar=[("Armor", f, 0x40, 4)],
        AOwner=owner,
    )


# -- the default is unchanged ------------------------------------------------------------------------


@pytest.mark.parametrize("path, match", [
    ("AOwner.Weak.Health", "not a class or struct"),
    ("AOwner.Soft.Health", "not a class or struct"),
    ("AOwner.SoftClass.ClassDefaultObject", "not a class or struct"),
    ("AOwner.Lazy.Health", "not a class or struct"),
    ("AOwner.Items[3].Health", "not a class or struct"),
    ("AOwner.WeakSlots[1].Health", "not a class or struct"),
    ("AOwner.SoftMap[2].Value.Health", "not a class or struct"),
    ("AOwner.Weak(ABar).Armor", "nothing to cast"),
    ("AOwner.Items[3](ABar)", "nothing to cast"),
])
def test_handle_hops_are_refused_by_default(path, match):
    d = _exotic()
    with pytest.raises(ChainError, match=match):
        chain(d, path)
    with pytest.raises(ChainError, match=match):
        chain(d, path, handles=False)


def test_default_chain_ending_on_a_handle_member_is_unchanged():
    d = _exotic()
    for path in ("AOwner.Weak", "AOwner.Soft", "AOwner.Lazy", "AOwner.Items[3]", "AOwner.WeakSlots[1]", "AOwner.SoftMap[2].Value"):
        c = chain(d, path)
        assert not c.result_is_pointer and c.handles == () and all(h.via is None for h in c.hops)
    assert chain(d, "AOwner.Items[3]").offsets == [0xA8, 24]
    assert chain(d, "AOwner.Weak").hops[0].deref is False


# -- handles=True --------------------------------------------------------------------------------------


def test_weak_member_hop_with_handles():
    d = _exotic()
    c = chain(d, "AOwner.Weak.Health", handles=True)
    assert c.path == "AOwner.Weak.Health"
    assert [(h.label, h.offset, h.deref, h.via) for h in c.hops] == [("Weak", 0x20, True, "weak"), ("Health", 0x20, False, None)]
    assert c.offsets == [0x20, 0x20] and c.handles == (0,)
    assert c.hops[0].member is d.classes.AOwner.members["Weak"] and str(c.hops[0].type) == "TWeakObjectPtr<AFoo*>"
    assert "deref" in c.hops[0].describe() and "weak" in c.hops[0].describe()
    assert c.result_type == TypeRef("float") and not c.result_is_pointer


def test_chain_may_end_on_a_handle_member():
    d = _exotic()
    c = chain(d, "AOwner.Weak", handles=True)
    assert c.offsets == [0x20] and c.handles == (0,) and c.result_is_pointer and c.hops[0].via == "weak"


def test_weak_element_of_a_tarray_with_handles():
    d = _exotic()
    c = chain(d, "AOwner.Items[3]", handles=True)
    assert [(h.label, h.offset, h.deref, h.via, h.stride, h.index) for h in c.hops] == [
        ("Items", 0xA8, True, None, None, None), ("[3]", 24, True, "weak", 8, 3)]
    assert c.offsets == [0xA8, 24] and c.handles == (1,) and c.result_is_pointer
    deeper = chain(d, "AOwner.Items[3].Health", handles=True)
    assert deeper.offsets == [0xA8, 24, 0x20] and deeper.handles == (1,)
    assert chain(d, "AOwner.Items[3](ABar).Armor", handles=True).offsets == [0xA8, 24, 0x40]
    assert chain(d, "AOwner.Items[1].Health", handles=True).offsets == [0xA8, 8, 0x20]       # a handle is 8 bytes whatever pointer_size says


def test_handle_in_a_map_value_is_a_member_hop():
    d = _exotic()
    c = chain(d, "AOwner.SoftMap[2].Value.Health", handles=True)
    stride = c.hops[1].stride
    value = c.hops[2]
    assert (value.label, value.deref, value.via) == ("Value", True, "soft")
    assert c.offsets == [0xB8, 2 * stride + value.offset, 0x20] and c.handles == (1,)
    assert chain(d, "AOwner.WeakMap[0].Value.Health", handles=True).handles == (1,)
    end = chain(d, "AOwner.SoftMap[2].Value", handles=True)
    assert end.handles == (1,) and end.result_is_pointer


def test_handle_elements_of_tset_fixed_arrays_and_other_families():
    d = _exotic()
    c = chain(d, "AOwner.Sets[1].Health", handles=True)
    assert c.handles == (1,) and c.hops[1].via == "weak"
    c = chain(d, "AOwner.WeakSlots[2].Health", handles=True)
    assert c.offsets == [0x128 + 16, 0x20] and c.handles == (0,) and c.hops[0].stride == 8
    with pytest.raises(ChainError, match="out of range"):
        chain(d, "AOwner.WeakSlots[4].Health", handles=True)
    lazy = chain(d, "AOwner.Lazy.Health", handles=True)
    assert lazy.hops[0].via == "lazy" and lazy.offsets == [0x78, 0x20]
    soft = chain(d, "AOwner.Soft.Health", handles=True)
    assert soft.hops[0].via == "soft" and soft.offsets == [0x28, 0x20]


def test_soft_class_hop_is_typed_uclass_not_its_argument():
    d = _exotic()
    c = chain(d, "AOwner.SoftClass.ClassDefaultObject", handles=True)
    assert c.hops[0].via == "soft_class" and c.offsets == [0x50, 0x30] and c.handles == (0,)
    assert str(c.result_type) == "UObject*" and c.result_is_pointer
    with pytest.raises(ChainError, match="has no member 'Health'"):
        chain(d, "AOwner.SoftClass.Health", handles=True)


def test_a_cast_on_a_handle_hop_is_validated_against_the_template_class():
    d = _exotic()
    c = chain(d, "AOwner.Weak(ABar).Armor", handles=True)
    assert c.offsets == [0x20, 0x40] and c.handles == (0,)
    hop = c.hops[0]
    assert hop.cast is d.classes.ABar and hop.via == "weak" and hop.deref and "ABar" in hop.describe()
    assert c.path == "AOwner.Weak(ABar).Armor"
    assert chain(d, "AOwner.Weak(AFoo).Health", handles=True).hops[0].cast is d.classes.AFoo     # the declared class itself
    with pytest.raises(ChainError, match="does not derive from AFoo"):
        chain(d, "AOwner.Weak(UClass).ClassDefaultObject", handles=True)
    with pytest.raises(ChainError, match="not defined in the dump"):
        chain(d, "AOwner.Weak(ANope).Health", handles=True)
    with pytest.raises(ChainError, match="has no member 'Armor'"):
        chain(d, "AOwner.Weak.Armor", handles=True)                                             # AFoo lacks it without the cast
    with pytest.raises(ChainError, match="nothing to cast"):
        chain(d, "AOwner.SoftMap[1](ABar)", handles=True)                                        # a pair slot is no handle


def test_via_is_none_on_every_plain_hop_and_handles_is_empty():
    d = _exotic()
    c = chain(d, "AOwner.Items[3]")
    assert all(h.via is None for h in c.hops) and c.handles == ()
    c = chain(d, "AOwner.Slots[2].Health")
    assert all(h.via is None for h in c.hops) and c.handles == ()


def test_handles_property_lists_every_handle_read_in_order():
    d = _exotic()
    c = chain(d, "AOwner.Items[3].Health", handles=True)
    assert c.offsets == [0xA8, 24, 0x20] and c.handles == (1,)
    two = chain(d, "AOwner.WeakMap[0].Value.Health", handles=True)
    assert len(two.offsets) == 3 and two.handles == (1,)
    chained = chain(d, "AOwner.Weak.Buddy.Health", handles=True)                              # handle after handle
    assert chained.offsets == [0x20, 0x28, 0x20] and chained.handles == (0, 1)
    after_plain = chain(d, "AOwner.Slots[1].Buddy.Health", handles=True)                      # an address read, then a handle
    assert after_plain.offsets == [0x108 + 8, 0x28, 0x20] and after_plain.handles == (1,)
    assert chain(d, "AOwner.Weak.Buddy", handles=True).handles == (0, 1)                      # ending on a handle: its read is last


# -- TSubclassOf / TScriptInterface: plain derefs, no opt-in ----------------------------------------------


def test_class_ref_is_a_plain_deref_typed_uclass():
    d = _exotic()
    c = chain(d, "AOwner.ClassRef.ClassDefaultObject")
    assert c.offsets == [0x90, 0x30] and c.handles == ()
    hop = c.hops[0]
    assert (hop.deref, hop.via, hop.cast) == (True, None, None) and str(hop.type) == "TSubclassOf<AFoo*>"
    assert c.result_is_pointer and str(c.result_type) == "UObject*"
    with pytest.raises(ChainError, match="has no member 'Health'"):                                # the pointee is a UClass, not an AFoo
        chain(d, "AOwner.ClassRef.Health")
    assert chain(d, "AOwner.ClassRef.Name").offsets == [0x90, 8]                                  # inherited from UObject
    assert chain(d, "AOwner.ClassRef").result_is_pointer


def test_class_ref_cast_is_validated_against_uclass():
    d = _exotic()
    assert chain(d, "AOwner.ClassRef(UClass).ClassDefaultObject").hops[0].cast is d.classes.UClass
    with pytest.raises(ChainError, match="does not derive from UClass"):
        chain(d, "AOwner.ClassRef(AFoo).Health")
    with pytest.raises(ChainError, match="does not derive from UClass"):
        chain(d, "AOwner.ClassRef(ABar).Armor")


def test_class_ref_elements_of_fixed_arrays_and_missing_uclass():
    d = _exotic()
    c = chain(d, "AOwner.Classes[1].ClassDefaultObject")
    assert c.offsets == [0x148 + 8, 0x30] and c.hops[0].stride == 8
    bare = _model_dump(_classes=("AOwner",), AOwner=[("ClassRef", _tmpl("TSubclassOf", _ptr("AFoo"), kind="C"), 0, 8)])
    with pytest.raises(ChainError, match="not defined in the dump"):
        chain(bare, "AOwner.ClassRef.Anything")


def test_interface_is_a_plain_deref_typed_uobject():
    d = _exotic()
    c = chain(d, "AOwner.Iface.Name")
    assert c.offsets == [0x98, 8] and c.handles == () and c.hops[0].deref and c.hops[0].via is None
    with pytest.raises(ChainError, match="has no member 'Health'"):
        chain(d, "AOwner.Iface.Health")
    cast = chain(d, "AOwner.Iface(AFoo).Health")                                                   # a UObject subclass
    assert cast.offsets == [0x98, 0x20] and cast.hops[0].cast is d.classes.AFoo
    assert chain(d, "AOwner.Iface(UObject).Name").offsets == [0x98, 8]
    with pytest.raises(ChainError, match="not defined in the dump"):
        chain(d, "AOwner.Iface(IFoo).Name")                                                        # the interface is in no parent chain


def test_class_ref_and_interface_need_no_handles_flag():
    d = _exotic()
    assert chain(d, "AOwner.ClassRef.Name", handles=True).offsets == chain(d, "AOwner.ClassRef.Name").offsets


# -- fixed arrays of object pointers -------------------------------------------------------------------


def test_fixed_array_of_object_pointers_is_indexed_then_dereferenced():
    d = _exotic()
    c = chain(d, "AOwner.Slots[2].Health")
    assert [(h.label, h.offset, h.deref, h.stride, h.index) for h in c.hops] == [
        ("Slots[2]", 0x108 + 16, True, 8, 2), ("Health", 0x20, False, None, None)]
    assert c.offsets == [0x118, 0x20]
    assert chain(d, "AOwner.Slots[3]").result_is_pointer
    assert chain(d, "AOwner.Slots[2](ABar).Armor").offsets == [0x118, 0x40]
    assert chain(d, "AOwner.Slots[2].Health", pointer_size=4).offsets == [0x118, 0x20]     # the member's own element size decides
    with pytest.raises(ChainError, match="out of range"):
        chain(d, "AOwner.Slots[4].Health")


# -- multicast delegates ---------------------------------------------------------------------------------


@pytest.mark.parametrize("fname", [8, 12])
def test_multicast_delegate_indexes_like_a_tarray_of_delegates(fname):
    d = _exotic(fname)
    stride = 8 + fname
    c = chain(d, "AOwner.Multi[2].FunctionName")
    assert [(h.label, h.offset, h.deref, h.stride) for h in c.hops] == [
        ("Multi", 0x160, True, None), ("[2]", 2 * stride, False, stride), ("FunctionName", 8, False, None)]
    assert c.hops[0].note == "read Data pointer" and c.offsets == [0x160, 2 * stride + 8]
    assert str(c.result_type) == "FName"
    obj = chain(d, "AOwner.Multi[0].Object")
    assert obj.offsets == [0x160, 0] and str(obj.result_type) == "TWeakObjectPtr<UObject*>"
    assert chain(d, "AOwner.Multi[1]").hops[-1].type.name == "FDelegateProperty_"
    with pytest.raises(ChainError, match=r"add an index"):
        chain(d, "AOwner.Multi.FunctionName")


def test_multicast_delegate_as_a_map_value():
    d = _exotic()
    c = chain(d, "AOwner.DelegateMap[1].Value[2].FunctionName")
    assert c.offsets[0] == 0x350 and len(c.offsets) == 3 and c.offsets[2] == 2 * 16 + 8 and str(c.result_type) == "FName"


def test_a_weak_object_in_a_delegate_is_a_handle_hop_with_handles():
    d = _exotic()
    c = chain(d, "AOwner.Multi[1].Object.Name", handles=True)
    assert c.hops[-2].via == "weak" and c.handles == (1,) and c.offsets == [0x160, 16, 8]
    with pytest.raises(ChainError, match="not a class or struct"):
        chain(d, "AOwner.Multi[1].Object.Name")


def test_a_multicast_delegate_without_the_delegate_struct_is_unsizable():
    no_fname = _model_dump(_classes=("AOwner",), AOwner=[("Multi", TypeRef("FMulticastInlineDelegateProperty_"), 0, 16)])
    with pytest.raises(ChainError, match="unknown element size"):
        chain(no_fname, "AOwner.Multi[1].FunctionName")


# -- synthetic structs ----------------------------------------------------------------------------------


@pytest.mark.parametrize("fname", [8, 12])
def test_delegate_struct(fname):
    d = _exotic(fname)
    member = d.classes.AOwner.members["Single"]
    s = d.type_of(member.type)
    assert isinstance(s, Struct) and s.size == member.size == 8 + fname and s.kind is TypeKind.STRUCT
    assert [(m.name, m.offset, m.size, str(m.type), m.owner) for m in s.members.values()] == [
        ("Object", 0, 8, "TWeakObjectPtr<UObject*>", "FDelegateProperty_"),
        ("FunctionName", 8, fname, "FName", "FDelegateProperty_")]
    assert d.type_of(member.type) is s and s._dump is d                                        # cached; the dump is linked
    c = chain(d, "AOwner.Single.FunctionName")
    assert c.offsets == [0x320 + 8] and str(c.result_type) == "FName"
    assert element_size(d, member.type) == 8 + fname


def test_delegate_struct_is_not_served_when_the_observed_size_disagrees():
    d = _exotic(8)
    wrong = _model_dump(AOwner=[("Single", TypeRef("FDelegateProperty_"), 0, 24), ("Tag", TypeRef("FName"), 0x20, 8)], _classes=("AOwner",))
    assert wrong.type_of(TypeRef("FDelegateProperty_")) is None
    noname = _model_dump(AOwner=[("Single", TypeRef("FDelegateProperty_"), 0, 16)], _classes=("AOwner",))
    assert noname.type_of(TypeRef("FDelegateProperty_")) is None                               # FName never observed
    assert d.type_of(TypeRef("FDelegateProperty_")) is not None


def test_delegate_struct_served_from_the_fname_size_when_no_plain_member_exists():
    only_multi = _model_dump(_classes=("AOwner",), AOwner=[
        ("Multi", TypeRef("FMulticastInlineDelegateProperty_"), 0, 16), ("Tag", TypeRef("FName"), 0x10, 12)])
    s = only_multi.type_of(TypeRef("FDelegateProperty_"))
    assert s is not None and s.size == 20 and s.members["FunctionName"].size == 12
    assert chain(only_multi, "AOwner.Multi[1].FunctionName").offsets == [0, 20 + 8]
    # two plain members that disagree: refused, not guessed
    odd = _model_dump(_classes=("AOwner",), AOwner=[
        ("A", TypeRef("FDelegateProperty_"), 0, 16), ("B", TypeRef("FDelegateProperty_"), 0x20, 20), ("Tag", TypeRef("FName"), 0x40, 8)])
    assert odd.type_of(TypeRef("FDelegateProperty_")) is None


def test_field_path_struct():
    d = _exotic()
    member = d.classes.AOwner.members["Path"]
    s = d.type_of(member.type)
    assert isinstance(s, Struct) and s.size == 32
    assert [(m.name, m.offset, m.size, str(m.type)) for m in s.members.values()] == [
        ("ResolvedOwner", 8, 8, "TWeakObjectPtr<UStruct*>"), ("Path", 16, 16, "TArray<FName>")]
    assert d.type_of(member.type) is s
    assert chain(d, "AOwner.Path.Path[1]").offsets == [0x3D0 + 16, 8] and str(chain(d, "AOwner.Path.Path[1]").result_type) == "FName"
    assert chain(d, "AOwner.Path.ResolvedOwner").offsets == [0x3D0 + 8]
    assert element_size(d, member.type) == 32
    assert _exotic(field_path=24).type_of(member.type) is None                                 # not the 32-byte shape
    assert _exotic(field_path=None).type_of(TypeRef("TFieldPath")) is None


@pytest.mark.parametrize("ref", [
    TypeRef("FDelegateProperty_", "D", "*"), TypeRef("TFieldPath", "D", "*"),
    TypeRef("TOptional", "D", "*", (TypeRef("float"),)), TypeRef("TOptional", "D", "*", (TypeRef("float"),), True),
])
def test_pointer_typed_refs_never_get_a_synthetic_struct(ref):
    assert _exotic().type_of(ref) is None


def test_optional_with_a_set_flag():
    d = _exotic()
    ref = d.classes.AOwner.members["OptF"].type
    s = d.type_of(ref)
    assert isinstance(s, Struct) and s.size == 8 and s.kind is TypeKind.STRUCT
    assert [(m.name, m.offset, m.size, str(m.type)) for m in s.members.values()] == [("Value", 0, 4, "float"), ("bIsSet", 4, 1, "bool")]
    assert d.type_of(ref) is s
    big = d.type_of(d.classes.AOwner.members["OptI64"].type)
    assert big.size == 16 and [(m.name, m.offset) for m in big.members.values()] == [("Value", 0), ("bIsSet", 8)]
    c = chain(d, "AOwner.OptF.bIsSet")
    assert c.offsets == [0x3A0 + 4] and c.result_type == TypeRef("bool")
    assert chain(d, "AOwner.OptI64.Value").offsets == [0x3A8]
    assert element_size(d, ref) == 8 and element_size(d, d.classes.AOwner.members["OptI64"].type) == 16


def test_optional_with_an_intrusive_unset_state_has_only_a_value():
    d = _exotic()
    ref = d.classes.AOwner.members["OptP"].type
    s = d.type_of(ref)
    assert s.size == 8 and list(s.members) == ["Value"] and s.members["Value"].size == 8 and s.members["Value"].type.is_pointer
    c = chain(d, "AOwner.OptP.Value.Health")
    assert c.offsets == [0x3B8, 0x20]
    with pytest.raises(ChainError, match="has no member 'bIsSet'"):
        chain(d, "AOwner.OptP.bIsSet")


def test_unobserved_optional_stays_unsizable():
    d = _exotic()
    ref = TypeRef("TOptional", "D", "", (TypeRef("int32"),))                                     # only seen as a TArray element
    assert d.observed_size_of(ref) is None and d.type_of(ref) is None
    with pytest.raises(ChainError, match="unknown element size"):
        element_size(d, ref)
    with pytest.raises(ChainError):
        chain(d, "AOwner.OptItems[1]")
    with pytest.raises(ChainError, match="unknown element size"):
        chain(d, "AOwner.OptItems[1].Value")
    # the name-keyed size is no substitute: TOptional<float> (8) does not size TOptional<int32>
    assert d.observed_size("TOptional") is None


def test_optional_alignment_is_the_alignment_of_its_value():
    d = _exotic()
    assert alignment(d, d.classes.AOwner.members["OptF"].type) == 4
    assert alignment(d, d.classes.AOwner.members["OptI64"].type) == 8
    assert alignment(d, d.classes.AOwner.members["OptP"].type) == 8
    assert alignment(d, TypeRef("TOptional", "D", "", (TypeRef("uint8"),))) == 1                 # never observed: still just T's


def test_optional_cache_identity_holds_across_equal_refs():
    d = _exotic()
    a = TypeRef("TOptional", "D", "", (TypeRef("float"),))
    b = TypeRef("TOptional", "D", "", (TypeRef("float"),))
    assert a is not b and d.type_of(a) is d.type_of(b) and d.type_of(a) is not None


def test_synthetic_check_costs_other_refs_one_set_test():
    from dumper7_pyparser.types import SYNTHETIC_TYPES

    assert SYNTHETIC_TYPES == {"TPair", "TOptional", "FDelegateProperty_", "TFieldPath"}
    d = _exotic()
    assert d.type_of(TypeRef("AFoo", "C")) is d.classes.AFoo and d.type_of(TypeRef("float")) is None


def test_dump_without_optionals_serves_none():
    d = _exotic(optionals=False)
    assert d.type_of(TypeRef("TOptional", "D", "", (TypeRef("float"),))) is None


# -- raw pointer segments ---------------------------------------------------------------------


def _ptr_dump():
    i32 = TypeRef("int32")
    return _model_dump(
        _sizes={"UFoo": 0x40, "UItem": 0x20, "AHolder": 0x800, "FStr": 0x10, "FOpaque": 0x12},
        _classes=("UFoo", "UItem", "AHolder"),
        UFoo=[("Member", i32, 0x08, 4), ("Items", TypeRef("UItem", "C", "*"), 0x10, 8)],
        UItem=[("Count", i32, 0x04, 4)],
        FStr=[("X", i32, 0, 4)],
        FOpaque=[],
        AHolder=[("Count", i32, 0, 4), ("Inline", TypeRef("FOpaque", "S"), 8, 0x12)],
    )


VOID_PTR = TypeRef("void", TypeKind.DEFAULT, "*")


def test_raw_pointer_constants_and_builders():
    assert RAW_POINTER == "ptr" and "ptr" not in RAW_TYPES and len(RAW_TYPES) == 11
    assert raw_segment(0x7A0, "ptr") == "@0x7A0:ptr"
    assert raw_segment(0x7A0, "ptr", "UFoo") == "@0x7A0:ptr(UFoo)"
    assert raw_segment(4, "ptr") == "@0x04:ptr"
    with pytest.raises(ChainError, match="takes no cast"):
        raw_segment(4, "float", "UFoo")
    with pytest.raises(ChainError, match="bad cast"):
        raw_segment(4, "ptr", "not a name")


def test_raw_parts_and_cast_for_pointers():
    assert raw_parts("@0x7A0:ptr") == (0x7A0, "ptr") and raw_parts("@0x7A0:ptr(UFoo)") == (0x7A0, "ptr")
    assert raw_parts("@1952:ptr(Engine::UFoo)") == (0x7A0, "ptr")
    assert raw_parts("@0x04:float(UFoo)") is None and raw_parts("@0x04:ptr()") is None and raw_parts("@0x04:ptr(1)") is None
    assert raw_cast("@0x7A0:ptr(UFoo)") == "UFoo" and raw_cast("@0x7A0:ptr") is None
    assert raw_cast("@0x04:float") is None and raw_cast("Foo") is None and raw_cast("@0x04:float(UFoo)") is None


@pytest.mark.parametrize("token, name, cast", [
    ("@0x7A0:ptr", "@0x7A0:ptr", None), ("@0x7A0:ptr(UFoo)", "@0x7A0:ptr", "UFoo"), ("@0x7a0:ptr(UFoo)", "@0x7A0:ptr", "UFoo"),
    ("@1952:ptr", "@0x7A0:ptr", None), ("@0X4:ptr(Pkg::UFoo)", "@0x04:ptr", "Pkg::UFoo"),
])
def test_parse_path_pointer_segments_round_trip(token, name, cast):
    parsed = parse_path(f"C.{token}.Member")
    assert parsed == [("C", None, None), (name, None, cast), ("Member", None, None)]
    again = ".".join(n + (f"({c})" if c else "") for n, _, c in parsed)
    assert parse_path(again) == parsed
    assert raw_segment(0, "ptr", cast).endswith(f"({cast})" if cast else ":ptr")


@pytest.mark.parametrize("token", ["@0x04:ptr[0]", "@0x04:ptr(UFoo)(UBar)", "@0x04:ptr(UFoo)[1]", "@0x04:Ptr", "@0x04:int32(UFoo)"])
def test_parse_path_refuses_a_malformed_pointer_segment(token):
    with pytest.raises(ChainError, match="bad path element"):
        parse_path(f"A.{token}")


def test_raw_pointer_ending_the_path():
    d = _ptr_dump()
    c = chain(d, "AHolder.@0x7A0:ptr")
    assert c.offsets == [0x7A0] and c.handles == () and c.result_is_pointer and c.result_type == VOID_PTR
    hop = c.hops[0]
    assert (hop.label, hop.offset, hop.type, hop.deref, hop.cast, hop.via, hop.raw) == ("@0x7A0:ptr", 0x7A0, VOID_PTR, True, None, None, "ptr")
    assert hop.index is None and hop.stride is None
    m = hop.member
    assert m is not None and (m.name, m.owner, m.type, m.offset, m.size) == ("@0x7A0:ptr", "AHolder", VOID_PTR, 0x7A0, 8)
    assert c.path == "AHolder.@0x7A0:ptr"
    assert c.render().splitlines() == [
        "AHolder.@0x7A0:ptr", "  [AHolder instance]", "  +0x7A0   @0x7A0:ptr : void*  -> deref into untyped memory", "  offsets: [0x7A0]"]
    assert chain(d, "AHolder.@0x7A0:ptr", handles=True).handles == ()


def test_raw_pointer_with_a_cast_continues_into_the_class():
    d = _ptr_dump()
    c = chain(d, "AHolder.@0x7A0:ptr(UFoo).Member")
    assert c.offsets == [0x7A0, 0x08] and c.handles == () and not c.result_is_pointer and c.result_type == TypeRef("int32")
    assert c.path == "AHolder.@0x7A0:ptr(UFoo).Member"
    hop = c.hops[0]
    foo_ptr = TypeRef("UFoo", TypeKind.CLASS, "*")
    assert (hop.label, hop.offset, hop.type, hop.deref, hop.via, hop.raw) == ("@0x7A0:ptr", 0x7A0, foo_ptr, True, None, "ptr")
    assert hop.cast is d.classes.UFoo and hop.note == "deref as UFoo (raw pointer)"
    assert hop.member is not None and (hop.member.name, hop.member.owner, hop.member.type, hop.member.size) == ("@0x7A0:ptr", "AHolder", VOID_PTR, 8)
    assert c.hops[1].raw is None and c.hops[1].member is d.classes.UFoo.Member
    assert c.render().splitlines()[2] == "  +0x7A0   @0x7A0:ptr : UFoo*  -> deref as UFoo (raw pointer)"
    end = chain(d, "AHolder.@0x7A0:ptr(UFoo)", handles=True)
    assert end.offsets == [0x7A0] and end.result_is_pointer and end.result_type == foo_ptr and end.handles == ()
    assert chain(d, "AHolder.@0x7A0:ptr(UFoo).Items.Count").offsets == [0x7A0, 0x10, 0x04]
    assert chain(d, "AHolder.@1952:ptr(UFoo).Member").path == "AHolder.@0x7A0:ptr(UFoo).Member"


def test_raw_word_inside_a_cast_object_is_bounded_by_its_size():
    d = _ptr_dump()
    c = chain(d, "AHolder.@0x7A0:ptr(UFoo).@0x30:int32")
    assert c.offsets == [0x7A0, 0x30] and c.hops[-1].raw == "int32" and c.hops[-1].member.owner == "UFoo"
    assert chain(d, "AHolder.@0x7A0:ptr(UFoo).@0x3C:int32").offsets == [0x7A0, 0x3C]
    with pytest.raises(ChainError, match="UFoo is 0x40 bytes"):
        chain(d, "AHolder.@0x7A0:ptr(UFoo).@0x3D:int32")
    with pytest.raises(ChainError, match="UFoo is 0x40 bytes"):
        chain(d, "AHolder.@0x7A0:ptr(UFoo).@0x39:ptr")


def test_raw_pointer_into_untyped_memory():
    d = _ptr_dump()
    c = chain(d, "AHolder.@0x7A0:ptr.@0x18:int32")
    assert c.offsets == [0x7A0, 0x18] and c.handles == () and c.result_type == TypeRef("int32") and not c.result_is_pointer
    assert [h.raw for h in c.hops] == ["ptr", "int32"] and c.hops[0].cast is None
    last = c.hops[-1].member
    assert (last.name, last.owner, last.offset, last.size) == ("@0x18:int32", "<untyped memory>", 0x18, 4)
    assert chain(d, "AHolder.@0x7A0:ptr.@0xFFFFFFF0:int64").offsets == [0x7A0, 0xFFFFFFF0]      # no struct bound, only the 32-bit cap
    assert chain(d, "AHolder.@0x7A0:ptr.@0x08:ptr.@0x10:float").offsets == [0x7A0, 0x08, 0x10]
    assert c.render().splitlines()[2:] == [
        "  +0x7A0   @0x7A0:ptr : void*  -> deref into untyped memory",
        "  +0x18    @0x18:int32 : int32", "  offsets: [0x7A0, 0x18]"]


def test_raw_pointer_in_native_memory_then_a_cast_member():
    d = _ptr_dump()
    c = chain(d, "AHolder.@0x7A0:ptr.@0x18:ptr(UItem).Count")
    assert c.offsets == [0x7A0, 0x18, 0x04] and c.handles == () and c.result_type == TypeRef("int32")
    assert c.hops[1].cast is d.classes.UItem and c.hops[1].type == TypeRef("UItem", TypeKind.CLASS, "*")
    assert c.hops[1].member.owner == "<untyped memory>" and c.path == "AHolder.@0x7A0:ptr.@0x18:ptr(UItem).Count"


def test_raw_pointer_after_a_pointer_member_and_an_opaque_member():
    d = _ptr_dump()
    assert chain(d, "UFoo.Items.@0x10:ptr(UFoo).Member").offsets == [0x10, 0x10, 0x08]
    assert chain(d, "AHolder.Inline.@0x0A:ptr").offsets == [8 + 0x0A]          # 0x0A + 8 = 0x12, fits exactly
    with pytest.raises(ChainError, match="FOpaque is 0x12 bytes"):
        chain(d, "AHolder.Inline.@0x0B:ptr")


def test_raw_pointer_size_follows_pointer_size():
    d = _ptr_dump()
    # 0x3C + 8 runs past UFoo (0x40) but 0x3C + 4 fits
    with pytest.raises(ChainError, match="UFoo is 0x40 bytes"):
        chain(d, "AHolder.@0x7A0:ptr(UFoo).@0x3C:ptr")
    c = chain(d, "AHolder.@0x7A0:ptr(UFoo).@0x3C:ptr", pointer_size=4)
    assert c.offsets == [0x7A0, 0x3C] and c.hops[-1].member.size == 4 and c.hops[0].member.size == 4
    assert chain(d, "AHolder.@0x7A0:ptr", pointer_size=4).hops[0].member.size == 4
    with pytest.raises(ChainError, match="AHolder is 0x800 bytes"):
        chain(d, "AHolder.@0x7FD:ptr", pointer_size=4)
    assert chain(d, "AHolder.@0x7FC:ptr", pointer_size=4).offsets == [0x7FC]


@pytest.mark.parametrize("path, message", [
    ("AHolder.@0x7A0:ptr.Member", r"untyped memory.*@offset:type.*@0x7A0:ptr\(UClass\)"),
    ("AHolder.@0x7A0:ptr.Items[0]", r"untyped memory.*@offset:type.*cast the pointer"),
    ("AHolder.@0x7A0:ptr.@0x08:ptr.Member", "untyped memory"),
    ("AHolder.@0x7A0:ptr(UNope).Member", "cannot cast .* to 'UNope': not defined in the dump"),
    ("AHolder.@0x7A0:ptr(FStr).X", "FStr: it is a struct, and only a class"),
    ("AHolder.@0x7A0:ptr(UFoo).Nope", "UFoo has no member 'Nope'"),
    ("AHolder.@0x7FA:ptr", "AHolder is 0x800 bytes"),
    ("AHolder.@0x04:float(UFoo)", "bad path element"),
    ("AHolder.@0x04:float.Foo", "must be the last"),
    ("AHolder.@0x04:int32.@0x08:ptr", "must be the last"),
    ("AHolder.@0x7A0:ptr(UFoo).@0x30:int32.Foo", "must be the last"),
])
def test_raw_pointer_errors(path, message):
    with pytest.raises(ChainError, match=message):
        chain(_ptr_dump(), path)


def test_raw_pointer_on_a_global_root_and_the_fixture_dump(dump: Dump):
    c = chain(dump, "GWorld.@0x08:ptr(UObject).Name")
    assert c.base == "module" and c.offsets[:2] == [GWORLD, 8] and c.hops[1].cast is dump.classes.UObject
    with pytest.raises(ChainError, match="not defined in the dump"):
        chain(dump, "UWorld.@0x08:ptr(UNoSuchClass)")


@pytest.mark.parametrize("path, through", [
    ("AHolder.@0x7A0:ptr", False),                                 # merely ends on a raw pointer
    ("AHolder.@0x7A0:ptr(UFoo)", False),
    ("AHolder.@0x7A0:ptr(UFoo).Member", True),
    ("AHolder.@0x7A0:ptr(UFoo).@0x30:int32", True),
    ("AHolder.@0x7A0:ptr.@0x18:int32", True),
    ("AHolder.@0x7A0:ptr.@0x18:ptr(UItem).Count", True),
    ("AHolder.@0x7A0:ptr.@0x18:ptr", True),                        # a raw pointer in the middle, another at the end
    ("AHolder.Count", False),                                      # an ordinary reflected path
    ("AHolder.Inline.@0x04:int32", False),                         # ends on a scalar raw segment
    ("UFoo.Items.Count", False),
])
def test_chain_through_raw_pointer(path, through):
    assert chain(_ptr_dump(), path).through_raw_pointer is through


def test_through_raw_pointer_is_read_only():
    c = chain(_ptr_dump(), "AHolder.@0x7A0:ptr(UFoo).Member")
    with pytest.raises((AttributeError, TypeError)):
        c.through_raw_pointer = False  # type: ignore[misc]


def test_raw_pointer_after_a_handle_hop_reads_the_pointee_object():
    d = _exotic()
    # the weak pointer's hop is a handle read (handles=True); the raw segment then lies inside the pointee (AFoo, 0x40 bytes)
    c = chain(d, "AOwner.Weak.@0x08:ptr(AFoo).Health", handles=True)
    assert c.offsets == [0x20, 0x08, 0x20] and c.handles == (0,) and c.through_raw_pointer
    assert [h.raw for h in c.hops] == [None, "ptr", None] and c.hops[1].member.owner == "AFoo"
    scalar = chain(d, "AOwner.Weak.@0x3C:int32", handles=True)
    assert scalar.offsets == [0x20, 0x3C] and scalar.handles == (0,) and not scalar.through_raw_pointer
    with pytest.raises(ChainError, match="AFoo is 0x40 bytes"):
        chain(d, "AOwner.Weak.@0x39:ptr", handles=True)
    with pytest.raises(ChainError, match="not a class or struct"):
        chain(d, "AOwner.Weak.@0x08:ptr")                         # without handles the weak pointer is a plain value


def test_raw_pointer_after_a_map_pair_slot_is_bounded_by_the_pair():
    d = _raw_dump()
    c = chain(d, "AHolder.Map[1].@0x18:ptr")
    assert c.offsets == [0x28, 40 + 0x18] and not c.through_raw_pointer and c.hops[-1].member.owner == "TPair<FName, FOpaque>"
    with pytest.raises(ChainError, match=r"TPair<FName, FOpaque> is 0x20 bytes"):
        chain(d, "AHolder.Map[1].@0x20:ptr")
    deeper = chain(d, "AHolder.Map[1].@0x08:ptr(UOpaque).@0x10:int32")
    assert deeper.offsets == [0x28, 40 + 8, 0x10] and deeper.through_raw_pointer


# -- raw segments after an undefined, non-pointer member ------------------------------------------------


def test_raw_segment_after_a_member_of_an_undefined_type():
    d = _exotic()
    c = chain(d, "AOwner.Opaque.@0x04:float")
    assert c.offsets == [0x200 + 4] and c.hops[-1].label == "@0x04:float" and c.hops[-1].member.owner == "AOwner"
    assert c.hops[-1].member.size == 4 and c.result_type == TypeRef("float")
    assert chain(d, "AOwner.Opaque.@0x2C:int32").offsets == [0x200 + 0x2C]                      # ends exactly at the member's size
    assert chain(d, "AOwner.Opaque.@0x2F:uint8").offsets == [0x200 + 0x2F]
    assert chain(d, "AOwner.Opaque.@0x00:int64").offsets == [0x200]


@pytest.mark.parametrize("path", [
    "AOwner.Opaque.@0x30:uint8", "AOwner.Opaque.@0x2D:int32", "AOwner.Opaque.@0x29:int64", "AOwner.Opaque.@0x100:int32",
])
def test_raw_segment_after_an_undefined_member_is_bounded_by_its_size(path):
    with pytest.raises(ChainError, match=r"0x30 bytes"):
        chain(_exotic(), path)


def test_raw_segment_after_an_element_of_a_fixed_array_is_bounded_per_element():
    d = _exotic()
    c = chain(d, "AOwner.OpaqueArr[1].@0x0C:int32")
    assert c.offsets == [0x240 + 0x10 + 0x0C]
    with pytest.raises(ChainError, match=r"0x10 bytes"):
        chain(d, "AOwner.OpaqueArr[1].@0x0D:int32")
    first = chain(d, "AOwner.OpaqueArr.@0x0C:int32")                                             # no index: element 0, like a defined struct
    assert first.offsets == [0x240 + 0x0C]
    with pytest.raises(ChainError, match=r"0x10 bytes"):
        chain(d, "AOwner.OpaqueArr.@0x0D:int32")
    with pytest.raises(ChainError, match=r"0x10 bytes"):
        chain(d, "AOwner.OpaqueArr.@0x1C:int32")                                                 # the old whole-array bound


def test_raw_segment_after_an_undefined_tarray_element():
    d = _exotic()
    # the element size of FOptionalProperty_ is unobserved per element, but the member's plain size is: 0x30
    c = chain(d, "AOwner.OpaqueItems[1].@0x04:float")
    assert c.offsets[0] == 0x270 and c.offsets[-1] == 0x30 + 4


@pytest.mark.parametrize("path", [
    "AOwner.Tag.@0x00:int32",                 # FName
    "AOwner.Weak.@0x00:int32",                # a handle member: still today's error
    "AOwner.Soft.@0x00:int32",
    "AOwner.Items.@0x00:int32",               # a container wants an index
    "AOwner.SoftMap.@0x00:int32",
])
def test_raw_segment_is_refused_after_types_that_have_their_own_meaning(path):
    with pytest.raises(ChainError):
        chain(_exotic(), path)


def test_raw_segment_after_an_undefined_member_keeps_the_struct_path_untouched():
    d = _exotic()
    assert chain(d, "AOwner.@0x1C:int32").offsets == [0x1C]
    assert chain(d, "AOwner.ClassRef.@0x30:uint64").offsets == [0x90, 0x30]
    with pytest.raises(ChainError, match="UClass is 0x40 bytes"):
        chain(d, "AOwner.ClassRef.@0x3D:int32")


def test_raw_segment_after_a_synthetic_struct_uses_the_struct_bounds():
    d = _exotic()
    assert chain(d, "AOwner.Single.@0x0C:int32").offsets == [0x320 + 0x0C]
    with pytest.raises(ChainError, match="FDelegateProperty_ is 0x10 bytes"):
        chain(d, "AOwner.Single.@0x0D:int32")


# -- 1-byte-character strings ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["FString", "FUtf8StrProperty_", "FAnsiStrProperty_"])
def test_string_headers_are_16_bytes_aligned_to_8(name):
    d = _model_dump()
    assert element_size(d, TypeRef(name)) == 16 and alignment(d, TypeRef(name)) == 8


def test_tmap_of_an_ansi_string_lays_out_and_strings_are_no_raw_types():
    key, value = TypeRef("FAnsiStrProperty_"), TypeRef("FName")
    d2 = _model_dump(FA=[("N", value, 0, 8)])
    assert set_element_layout(d2, TypeRef.pair(key, value)) == (24, 8, 32)
    pair = pair_struct(d2, key, value)
    assert (pair.size, pair.members.Value.offset) == (24, 16)
    assert "FAnsiStrProperty_" not in RAW_TYPES and "FUtf8StrProperty_" not in RAW_TYPES and "FString" not in RAW_TYPES
    with pytest.raises(ChainError):
        raw_segment(0, "FAnsiStrProperty_")
    assert raw_parts("@0x00:FAnsiStrProperty_") is None
    holder = _model_dump(_classes=("AH",), AH=[("S", TypeRef("FAnsiStrProperty_"), 0, 16)])
    with pytest.raises(ChainError, match="not a class or struct"):
        chain(holder, "AH.S.@0x00:int32")


# -- review follow-ups -----------------------------------------------------------------------------------


def test_optional_of_bool_and_of_an_optional():
    boolean = TypeRef("bool")
    inner = _tmpl("TOptional", boolean)
    outer = _tmpl("TOptional", inner)
    d = _model_dump(_classes=("AH",), AH=[("A", inner, 0, 2), ("B", outer, 8, 3)])
    s = d.type_of(inner)
    assert s.size == 2 and [(m.name, m.offset, m.size) for m in s.members.values()] == [("Value", 0, 1), ("bIsSet", 1, 1)]
    o = d.type_of(outer)
    assert o.size == 3 and [(m.name, m.offset, m.size) for m in o.members.values()] == [("Value", 0, 2), ("bIsSet", 2, 1)]
    assert o.members["Value"].type == inner
    c = chain(d, "AH.B.Value.bIsSet")
    assert c.offsets == [8 + 1] and c.result_type == boolean
    assert alignment(d, outer) == 1


def test_cast_then_a_handle_later_in_the_same_chain():
    d = _exotic()
    c = chain(d, "AOwner.Slots[1](ABar).Buddy.Health", handles=True)
    assert c.offsets == [0x108 + 8, 0x28, 0x20] and c.handles == (1,)
    assert c.hops[0].cast is d.classes.ABar and c.hops[0].via is None and c.hops[1].via == "weak"
    both = chain(d, "AOwner.Weak(ABar).Buddy(ABar).Armor", handles=True)
    assert both.offsets == [0x20, 0x28, 0x40] and both.handles == (0, 1)
    assert both.hops[0].cast is d.classes.ABar and both.hops[1].cast is d.classes.ABar


def test_handle_element_behind_a_set_or_map_slot_with_a_cast():
    d = _exotic()
    s = chain(d, "AOwner.Sets[1](ABar).Armor", handles=True)
    assert s.handles == (1,) and s.hops[1].cast is d.classes.ABar and s.hops[1].via == "weak" and s.offsets[-1] == 0x40
    m = chain(d, "AOwner.WeakMap[1].Value(ABar).Armor", handles=True)
    assert m.handles == (1,) and m.hops[2].cast is d.classes.ABar and m.hops[2].via == "weak" and m.offsets[-1] == 0x40
    assert chain(d, "AOwner.SoftMap[0].Value(ABar).Armor", handles=True).hops[2].via == "soft"


def test_hops_differing_only_in_via_are_not_equal():
    from dumper7_pyparser.chains import Hop

    t = _tmpl("TWeakObjectPtr", _ptr("AFoo"))
    plain, weak, soft = Hop("W", 8, t, True), Hop("W", 8, t, True, via="weak"), Hop("W", 8, t, True, via="soft")
    assert plain != weak != soft and plain != soft
    assert weak == Hop("W", 8, t, True, via="weak") and hash(weak) == hash(Hop("W", 8, t, True, via="weak"))
    assert len({plain, weak, soft}) == 3


def test_old_ue4_delegate_names_get_the_synthetic_delegate_struct():
    single, multi = (TypeRef.from_raw([n, "D", "", []]) for n in ("UDelegateProperty_", "UMulticastDelegateProperty_"))
    d = _model_dump(_classes=("AOwner",), AOwner=[("Single", single, 0, 16), ("Multi", multi, 0x10, 16), ("Tag", TypeRef("FName"), 0x20, 8)])
    s = d.type_of(single)
    assert s is not None and s.size == 16 and s.members["FunctionName"].offset == 8
    assert d.classes.AOwner.members["Multi"].type.family == "multicast_delegate"
    assert chain(d, "AOwner.Single.FunctionName").offsets == [8]
    assert chain(d, "AOwner.Multi[1].FunctionName").offsets == [0x10, 16 + 8]


# -- typed raw segments (typed=True) ----------------------------------------------------------------


def _typed_dump():
    """``AHolder`` is 0x400 unreflected bytes past its first members. ``Samples`` only give the dump's member types (sizes, kinds)."""
    i32, f32, name = TypeRef("int32"), TypeRef("float"), TypeRef("FName", "S")
    actor_ptr = TypeRef("AActor", "C", "*")

    def template(n, *args, kind="D"):
        return TypeRef(n, kind, "", args)

    d = _model_dump(
        _sizes={"UObject": 0x28, "AActor": 0x40, "APawn": 0x60, "AHolder": 0x400, "FVector": 0xC, "FMeta": 0x10, "Samples": 0x200,
                "A::FDup": 4, "B::FDup": 4, "Pkg::FOnly": 4, "UClass": 0x40},
        _classes=("UObject", "UClass", "AActor", "APawn", "AHolder", "Samples"),
        _parents={"APawn": ("AActor", "UObject"), "AActor": ("UObject",)},
        UObject=[], UClass=[],
        AActor=[("Health", i32, 0x30, 4)],
        APawn=[("Ammo", i32, 0x44, 4)],
        AHolder=[("Count", i32, 0, 4), ("Ptr", actor_ptr, 0x8, 8), ("Opaque", TypeRef("FOpaque", "S"), 0x10, 0x20)],
        FVector=[("X", f32, 0, 4), ("Y", f32, 4, 4), ("Z", f32, 8, 4)],
        FMeta=[("Target", actor_ptr, 0, 8), ("Id", i32, 8, 4)],
        Samples=[
            ("Name", name, 0x00, 8),
            ("Arr", template("TArray", actor_ptr, kind="S"), 0x10, 16),
            ("Weak", template("TWeakObjectPtr", actor_ptr), 0x20, 8),
            ("Text", TypeRef("FText"), 0x30, 0x18),
            ("Soft", template("TSoftObjectPtr", actor_ptr), 0x50, 0x28),
            ("Class", template("TSubclassOf", actor_ptr, kind="C"), 0x80, 8),
            ("Iface", template("TScriptInterface", actor_ptr, kind="C"), 0xA0 + 0x50, 16),
            ("Map", template("TMap", name, TypeRef("FVector", "S"), kind="C"), 0x90, 80),
            ("Path", template("TFieldPath", TypeRef("FProperty", "S")), 0xE0, 32),
        ],
        **{"A::FDup": [], "B::FDup": [], "Pkg::FOnly": []},
    )
    color = EnumDef("EColor", "uint8", Namespace({"Red": 0}, label="EColor"))
    return Dump(classes=d.classes, structs=d.structs, enums=Namespace({"EColor": color}, label="enums"))


def test_typed_struct_segment_and_its_members():
    d = _typed_dump()
    c = chain(d, "AHolder.@0x2B4:FVector.X", typed=True)
    assert c.offsets == [0x2B4] and c.path == "AHolder.@0x2B4:FVector.X" and c.result_type == TypeRef("float")
    assert [(h.raw, h.deref) for h in c.hops] == [("FVector", False), (None, False)]
    assert c.hops[0].member.owner == "AHolder" and c.hops[0].member.size == 0xC and c.hops[0].type == TypeRef("FVector", "S")


def test_typed_tarray_segment_with_index_and_cast():
    d = _typed_dump()
    c = chain(d, "AHolder.@0x2B8:TArray<AActor*>[2](APawn).Health", typed=True)
    assert c.path == "AHolder.@0x2B8:TArray<AActor*>[2](APawn).Health"
    assert c.offsets == [0x2B8, 0x10, 0x30]
    assert [h.raw for h in c.hops] == ["TArray<AActor*>", None, None]
    assert c.hops[0].type is d.classes.Samples.Arr.type and c.hops[1].cast is d.classes.APawn
    assert c.through_raw and c.through_raw_pointer
    header = chain(d, "AHolder.@0x2B8:TArray<AActor*>", typed=True)
    assert header.offsets == [0x2B8] and not header.through_raw and not header.through_raw_pointer
    assert header.hops[0].raw == "TArray<AActor*>" and not header.result_is_pointer


def test_typed_weak_segment_needs_handles_to_continue():
    d = _typed_dump()
    plain = chain(d, "AHolder.@0x2C0:TWeakObjectPtr<AActor*>", typed=True)
    assert plain.handles == () and not plain.result_is_pointer and plain.hops[0].raw == "TWeakObjectPtr<AActor*>"
    with pytest.raises(ChainError, match="not a class or struct"):
        chain(d, "AHolder.@0x2C0:TWeakObjectPtr<AActor*>.Health", typed=True)
    c = chain(d, "AHolder.@0x2C0:TWeakObjectPtr<AActor*>.Health", typed=True, handles=True)
    assert c.offsets == [0x2C0, 0x30] and c.handles == (0,) and c.through_raw and c.through_raw_pointer
    assert c.hops[0].via == "weak" and c.hops[0].raw is not None
    cast = chain(d, "AHolder.@0x2C0:TWeakObjectPtr<AActor*>(APawn).Ammo", typed=True, handles=True)
    assert cast.hops[0].cast is d.classes.APawn and cast.hops[0].raw == "TWeakObjectPtr<AActor*>"


@pytest.mark.parametrize("type_, size", [
    ("FName", 8), ("FText", 0x18), ("FString", 16), ("FVector", 0xC), ("EColor", 1), ("FMeta", 0x10),
    ("TArray<AActor*>", 16), ("TArray<int32>", 16), ("TWeakObjectPtr<AActor*>", 8), ("TSoftObjectPtr<AActor*>", 0x28),
    ("TSubclassOf<AActor*>", 8), ("TMap<FName,FVector>", 80), ("TFieldPath<FProperty>", 32), ("TArray<TArray<EColor>>", 16),
    ("Pkg::FOnly", 4),
])
def test_typed_segment_sizes_and_round_trip(type_, size):
    d = _typed_dump()
    c = chain(d, f"AHolder.@0x100:{type_}", typed=True)
    assert c.hops[0].member.size == size and c.hops[0].raw == type_ and c.path == f"AHolder.@0x100:{type_}"
    assert chain(d, c.path, typed=True) == c
    with pytest.raises(ChainError, match="AHolder is 0x400 bytes"):
        chain(d, f"AHolder.@0x{0x400 - size + 1:X}:{type_}", typed=True)
    assert chain(d, f"AHolder.@0x{0x400 - size:X}:{type_}", typed=True).offsets == [0x400 - size]


def test_typed_map_value_and_spaces_after_commas():
    d = _typed_dump()
    c = chain(d, "AHolder.@0x100:TMap<FName,  FVector>[1].Value.Y", typed=True)
    assert c.path == "AHolder.@0x100:TMap<FName,FVector>[1].Value.Y" and c.hops[0].type is d.classes.Samples.Map.type
    assert chain(d, c.path, typed=True) == c
    token = parse_path(c.path, typed=True)[1]
    assert token == ("@0x100:TMap<FName,FVector>", 1, None)
    assert parse_path("A.@256:TMap<FName, FVector>", typed=True)[1] == ("@0x100:TMap<FName,FVector>", None, None)


def test_typed_pointer_inside_a_typed_struct_counts_as_through_raw_pointer():
    c = chain(_typed_dump(), "AHolder.@0x100:FMeta.Target.Health", typed=True)
    assert c.offsets == [0x100, 0x30] and [h.raw for h in c.hops] == ["FMeta", None, None]
    assert c.through_raw and c.through_raw_pointer
    value = chain(_typed_dump(), "AHolder.@0x100:FMeta.Id", typed=True)
    assert value.through_raw and not value.through_raw_pointer
    before = chain(_typed_dump(), "AHolder.Ptr.@0x34:FName", typed=True)
    assert not before.through_raw and not before.through_raw_pointer


def test_typed_segments_behind_raw_pointers():
    d = _typed_dump()
    native = chain(d, "AHolder.@0x20:ptr.@0x10000:FVector.X", typed=True)
    assert native.offsets == [0x20, 0x10000] and native.hops[1].member.owner == "<untyped memory>"
    assert [h.raw for h in native.hops] == ["ptr", "FVector", None]
    arr = chain(d, "AHolder.@0x20:ptr.@0x8:TArray<AActor*>[0].Health", typed=True)
    assert arr.offsets == [0x20, 0x8, 0x0, 0x30]
    cast = chain(d, "AHolder.@0x20:ptr(APawn).@0x50:FName", typed=True)
    assert cast.offsets == [0x20, 0x50] and cast.hops[1].member.owner == "APawn"
    with pytest.raises(ChainError, match="APawn is 0x60 bytes"):
        chain(d, "AHolder.@0x20:ptr(APawn).@0x5C:FName", typed=True)
    with pytest.raises(ChainError, match="untyped memory"):
        chain(d, "AHolder.@0x20:ptr.Health", typed=True)
    after = chain(d, "AHolder.@0x20:ptr.@0x8:FVector.@0x4:float", typed=True)
    assert after.offsets == [0x20, 0xC]
    opaque = chain(d, "AHolder.Opaque.@0x8:FVector.Z", typed=True)
    assert opaque.offsets == [0x20] and opaque.hops[1].member.owner == "AHolder"
    with pytest.raises(ChainError, match="is 0x20 bytes"):
        chain(d, "AHolder.Opaque.@0x18:FVector", typed=True)


@pytest.mark.parametrize("path, match", [
    ("AHolder.@0x10:Nope", "unknown type name 'Nope'"),
    ("AHolder.@0x10:TArray<Nope*>", "unknown type name 'Nope'"),
    ("AHolder.@0x10:FDup", "ambiguous"),
    ("AHolder.@0x10:AActor", "class by value"),
    ("AHolder.@0x10:TArray<AActor>", "class by value"),
    ("AHolder.@0x10:AActor*", r"top-level '\*'"),
    ("AHolder.@0x10:int32*", r"top-level '\*'"),
    ("AHolder.@0x10:TArray<ptr>", "ptr"),
    ("AHolder.@0x10:ptr<int32>", "ptr"),
    ("AHolder.@0x10:TArray", "takes 1 template argument"),
    ("AHolder.@0x10:TMap<FName>", "takes 2 template argument"),
    ("AHolder.@0x10:FVector<int32>", "takes no template arguments"),
    ("AHolder.@0x10:TArray<int32>*", r"top-level '\*'"),
    ("AHolder.@0x10:TArray<TArray<int32>*>", "pointer"),
    ("AHolder.@0x10:TSet<FName>", "cannot be sized"),
    ("AHolder.@0x10:TOptional<int32>", "cannot be sized"),
    ("AHolder.@0x10:FProperty", "cannot be sized"),
    ("AHolder.@0x10:TArray<", "bad path element"),
    ("AHolder.@0x10:TArray<int32> ", None),
    ("AHolder.@0x10:TArray<int32>x", "bad path element"),
    ("AHolder.@0x10:TArray< int32>", "bad path element"),
    ("AHolder.@0x10:int32[0]", "bad path element"),
    ("AHolder.@0x10:float(APawn)", "bad path element"),
    ("AHolder.@0x10:ptr[0]", "bad path element"),
    ("AHolder.@0x10:FVector[0]", "not an indexable array"),
    ("AHolder.@0x10:FVector(APawn)", "nothing to cast"),
    ("@0x10:FVector.X", "cannot start with a raw segment"),
    ("AHolder.@0x100000000:FVector", "bad path element"),
    ("AHolder.@0x10:" + "TArray<" * 200 + "int32" + ">" * 200, "bad path element"),
])
def test_typed_refusals(path, match):
    if match is None:                                             # the path is stripped as a whole, as without typed
        assert chain(_typed_dump(), path, typed=True).hops[0].raw == "TArray<int32>"
        return
    with pytest.raises(ChainError, match=match):
        chain(_typed_dump(), path, typed=True)


@pytest.mark.parametrize("token", [
    "@0x10:FVector", "@0x10:FName", "@0x10:TArray<AActor*>", "@0x10:TMap<FName,FVector>[0]", "@0x10:TWeakObjectPtr<AActor*>(APawn)",
])
def test_without_typed_a_typed_segment_is_refused_as_before(token):
    assert raw_parts(token) is None and raw_cast(token) is None
    with pytest.raises(ChainError, match=r"a raw segment is @<offset>:<type>.*only ptr takes a cast"):
        parse_path(f"A.{token}")
    with pytest.raises(ChainError, match=r"a raw segment is @<offset>:<type>"):
        chain(_typed_dump(), f"AHolder.{token}")
    with pytest.raises(ChainError, match="bad raw type"):
        raw_segment(0x10, "FVector")


def test_typed_builders():
    assert raw_segment(16, "TMap<FName, FVector>", typed=True) == "@0x10:TMap<FName,FVector>"
    assert raw_segment(16, "TWeakObjectPtr<AActor*>", "APawn", typed=True) == "@0x10:TWeakObjectPtr<AActor*>(APawn)"
    assert raw_segment(4, "float", typed=True) == "@0x04:float" and raw_segment(4, "ptr", "UFoo", typed=True) == "@0x04:ptr(UFoo)"
    token = "@16:TArray<AActor*>[2](APawn)"
    assert raw_parts(token, typed=True) == (16, "TArray<AActor*>") and raw_cast(token, typed=True) == "APawn"
    assert raw_parts("@0x10:FName", typed=True) == (16, "FName") and raw_cast("@0x10:FName", typed=True) is None
    assert raw_parts("@0x10:AActor*", typed=True) is None and raw_parts("Health", typed=True) is None
    assert raw_parts("@0x10:float(APawn)", typed=True) is None
    for bad, match in (("TArray<", "bad raw type"), ("AActor*", r"top-level '\*'"), ("TArray<int32>[0]", "bad raw type")):
        with pytest.raises(ChainError, match=match):
            raw_segment(0, bad, typed=True)
    with pytest.raises(ChainError, match="takes no cast"):
        raw_segment(0, "float", "UFoo", typed=True)
    with pytest.raises(ChainError, match="bad cast"):
        raw_segment(0, "FName", "not a name", typed=True)


def test_typed_fallback_sizes_when_the_dump_never_has_the_type():
    d = _model_dump(_sizes={"AHolder": 0x40}, _classes=("AHolder", "AActor"), AActor=[], AHolder=[])
    assert chain(d, "AHolder.@0x00:TArray<AActor*>", typed=True).hops[0].member.size == 16
    assert chain(d, "AHolder.@0x00:TWeakObjectPtr<AActor*>", typed=True).hops[0].member.size == 8
    with pytest.raises(ChainError, match="cannot be sized"):
        chain(d, "AHolder.@0x00:TSoftObjectPtr<AActor*>", typed=True)


def test_typed_type_index_is_built_once_and_only_for_typed_segments():
    d = _typed_dump()
    chain(d, "AHolder.@0x10:int32", typed=True)
    chain(d, "AHolder.@0x10:ptr(APawn)", typed=True)
    assert d._member_types is None
    chain(d, "AHolder.@0x10:FName", typed=True)
    built = d._member_types
    chain(d, "AHolder.@0x10:FText", typed=True)
    assert built is not None and d._member_types is built


@pytest.mark.parametrize("path", ["AHolder.@0x7A0:ptr(UFoo).Member", "AHolder.@0x7A0:ptr", "AHolder.Inline.@0x04:int32"])
def test_typed_leaves_raw_scalar_and_pointer_chains_alike(path):
    d = _ptr_dump()
    assert chain(d, path, typed=True) == chain(d, path)


@pytest.mark.parametrize("path, through", [("AHolder.@0x7A0:ptr", False), ("AHolder.@0x7A0:ptr.@0x18:int32", True), ("AHolder.Count", False),
                                           ("AHolder.Inline.@0x04:int32", False)])
def test_chain_through_raw(path, through):
    assert chain(_ptr_dump(), path).through_raw is through


# -- typed raw segments: hardening ------------------------------------------------------------------


@pytest.mark.parametrize("path", [
    "AHolder.@0x10:TArray<int32>[" + "9" * 5000 + "]",
    "AHolder.@0x10:TArray<int32>[12345678901]",
    "AHolder.@0x10:TArray<int32>[\u0661]",
])
def test_typed_index_is_at_most_ten_ascii_digits(path):
    with pytest.raises(ChainError, match="bad path element"):
        chain(_typed_dump(), path, typed=True)
    assert raw_parts(path.split(".")[1], typed=True) is None and raw_cast(path.split(".")[1], typed=True) is None


@pytest.mark.parametrize("index", ["9" * 5000, "12345678901", "\u0661"])
def test_member_index_is_at_most_ten_ascii_digits(index):
    with pytest.raises(ChainError, match="bad path element"):
        parse_path(f"A.B[{index}]")


def test_random_typed_paths_only_ever_raise_chain_error():
    d, rng = _typed_dump(), random.Random(20261228)
    names = ["int32", "float", "ptr", "FVector", "FMeta", "EColor", "AActor", "APawn", "FName", "FText", "FDup", "Nope", "FProperty",
             "TArray", "TSet", "TMap", "TPair", "TWeakObjectPtr", "TSubclassOf", "TOptional", "TFieldPath", "FDelegateProperty_"]

    def type_text(depth):
        name = rng.choice(names)
        args = f"<{rng.choice([',', ', ']).join(type_text(depth + 1) for _ in range(rng.randint(1, 2)))}>" if depth < 3 and \
            rng.random() < 0.4 else ""
        return name + args + ("*" if rng.random() < 0.25 else "")

    tail = ["Health", "Value", "Key", "X", "Object", "[0]", "(APawn)", "@0x4:float", "@0x0:FName", "@0x8:ptr"]
    for _ in range(4000):
        path = f"AHolder.@0x{rng.randrange(0x500):X}:{type_text(0)}"
        for _ in range(rng.randint(0, 3)):
            piece = rng.choice(tail)
            path += piece if piece[0] in "[(" else "." + piece
        if rng.random() < 0.3:
            at = rng.randrange(len(path))
            path = path[:at] + rng.choice(["<", ">", ",", "*", ".", ":", "@", "[", "]", "(", " ", "9" * 30]) + path[at + 1:]
        for call in (partial(chain, d, path, typed=True, handles=True), partial(parse_path, path, typed=True),
                     partial(raw_parts, path.split(".", 1)[-1], typed=True)):
            try:
                call()
            except ChainError:
                pass


@pytest.mark.parametrize("path, message", [
    ("AHolder.@0x30:FText.@0x14:int64", "is 0x18 bytes"),
    ("AHolder.@0x10:FMeta.@0xE:int32", "FMeta is 0x10 bytes"),
])
def test_bounds_behind_a_typed_segment(path, message):
    with pytest.raises(ChainError, match=message):
        chain(_typed_dump(), path, typed=True)


@pytest.mark.parametrize("path, raws, through", [
    ("AHolder.@0x10:TSubclassOf<AActor*>", ["TSubclassOf<AActor*>"], False),
    ("AHolder.@0x10:TSubclassOf<AActor*>.@0x00:int32", ["TSubclassOf<AActor*>", "int32"], True),
    ("AHolder.@0x10:TScriptInterface<AActor*>", ["TScriptInterface<AActor*>"], False),
    ("AHolder.@0x10:TScriptInterface<AActor*>.@0x00:int32", ["TScriptInterface<AActor*>", "int32"], True),
    ("AHolder.@0x10:TSet<EColor>[1]", ["TSet<EColor>", None], True),
    ("AHolder.@0x10:TMap<FName,FVector>[1].Key", ["TMap<FName,FVector>", None, None], True),
    ("AHolder.@0x10:TArray<TWeakObjectPtr<AActor*>>[0](APawn).Ammo", ["TArray<TWeakObjectPtr<AActor*>>", None, None], True),
    ("AHolder.@0x10:FMeta.@0x08:EColor", ["FMeta", "EColor"], False),
    ("AHolder.@0x10:FMeta.@0x00:TArray<AActor*>[0].Health", ["FMeta", "TArray<AActor*>", None, None], True),
])
def test_typed_hops_keep_raw_and_through_raw_pointer(path, raws, through):
    d = _struct_pointer_dump()
    c = chain(d, path, typed=True, handles=True)
    assert [h.raw for h in c.hops] == raws and c.through_raw_pointer is through and c.path == path
    assert chain(d, c.path, typed=True, handles=True) == c


@pytest.mark.parametrize("template", ["TWeakObjectPtr", "TSoftObjectPtr", "TSoftClassPtr", "TLazyObjectPtr", "TSubclassOf",
                                      "TScriptInterface"])
@pytest.mark.parametrize("argument", ["FVector*", "int32", "FName"])
def test_typed_object_templates_take_only_a_class_pointer(template, argument):
    with pytest.raises(ChainError, match=f"{template} takes a class pointer"):
        chain(_typed_dump(), f"AHolder.@0x10:{template}<{argument}>", typed=True)
    with pytest.raises(ChainError, match=f"{template} takes a class pointer"):
        chain(_typed_dump(), f"AHolder.@0x10:TArray<{template}<{argument}>>", typed=True)


@pytest.mark.parametrize("path", [
    "AHolder.@0x10:TArray<FVector*>[0].X",
    "AHolder.@0x10:TArray<FVector*>[0].@0x0:float",
    "AHolder.@0x10:TArray<FVector*>[0].@0x0:FName",
    "AHolder.@0x10:TArray<FVector*>[0].@0x0:ptr",
    "AHolder.@0x10:TSet<FVector*>[0].X",
    "AHolder.@0x10:TMap<FVector*,int32>[0].Key.X",
    "AHolder.@0x10:TMap<int32,FVector*>[0].Value.X",
    "AHolder.@0x10:TPair<int32,FVector*>.Value.X",
    "AHolder.@0x10:TArray<TPair<int32,FVector*>>[0].Value.X",
])
def test_a_struct_pointer_from_a_typed_container_is_not_followed(path):
    with pytest.raises(ChainError, match="cannot be verified"):
        chain(_struct_pointer_dump(), path, typed=True)


@pytest.mark.parametrize("path", [
    "AHolder.@0x10:TArray<FVector*>[0]", "AHolder.@0x10:TMap<int32,FVector*>[0].Value", "AHolder.@0x10:TMap<FVector*,int32>[0].Value",
    "AHolder.@0x10:TArray<AActor*>[0].Health", "AHolder.@0x10:FMeta.Where.X", "AHolder.@0x10:TArray<FMeta>[0].Where.X",
    "AHolder.@0x10:TMap<int32,FMeta>[0].Value.Where.X", "AHolder.Vectors[0].X",
])
def test_struct_pointers_may_be_listed_and_reflected_ones_followed(path):
    assert chain(_struct_pointer_dump(), path, typed=True).path == path


def _struct_pointer_dump():
    """``_typed_dump`` with a ``FMeta`` that reflects a struct pointer, an ``AHolder`` that reflects an array of them and a
    ``TSet`` member somewhere, which gives ``TSet`` its observed size."""
    d = _typed_dump()
    where = TypeRef("FVector", "S", "*")
    meta = Struct("FMeta", TypeKind.STRUCT, 0x10, (), Namespace({"Where": Member("Where", "FMeta", where, 0, 8)}, label="FMeta"))
    holder = Struct("AHolder", TypeKind.CLASS, 0x400, (), Namespace(
        {"Vectors": Member("Vectors", "AHolder", TypeRef("TArray", "D", "", (where,)), 0x40, 16)}, label="AHolder"))
    sets = Struct("FSets", TypeKind.STRUCT, 80, (), Namespace(
        {"S": Member("S", "FSets", TypeRef("TSet", "D", "", (TypeRef("int32"),)), 0, 80)}, label="FSets"))
    return Dump(classes=Namespace({**d.classes, "AHolder": holder}, label="classes"),
                structs=Namespace({**d.structs, "FMeta": meta, "FSets": sets}, label="structs"), enums=d.enums)


@pytest.mark.parametrize("written, resolved", [
    ("FOnly", "Pkg::FOnly"), ("TArray<FOnly>", "TArray<Pkg::FOnly>"), ("TMap<FOnly, FOnly*>", "TMap<Pkg::FOnly,Pkg::FOnly*>"),
])
def test_the_canonical_text_uses_the_resolved_name(written, resolved):
    d = _typed_dump()
    c = chain(d, f"AHolder.@0x100:{written}", typed=True)
    name = f"@0x100:{resolved}"
    assert c.path == f"AHolder.{name}" and c.hops[0].raw == resolved and c.hops[0].member.name == name and c.hops[0].label == name
    assert chain(d, c.path, typed=True) == c and chain(d, f"AHolder.@0x100:{resolved}", typed=True) == c


def test_observed_sizes_are_published_last():
    """Another thread takes ``_observed_sizes`` being set to mean that every observed table is there."""
    order = []

    class Spy(Dump):
        __slots__ = ()

        def __setattr__(self, name, value):
            if name.startswith("_observed") and value:
                order.append(name)
            super().__setattr__(name, value)

    d = Spy(structs=_typed_dump().structs)
    order.clear()
    d.observed_size("FName")
    assert order[-1] == "_observed_sizes"
