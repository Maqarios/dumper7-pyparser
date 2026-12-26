from typing import ClassVar

import pytest

from dumper7_pyparser import Dump, Function, Member, TypeKind, TypeRef
from dumper7_pyparser._namespace import Namespace
from dumper7_pyparser.chains import chain
from dumper7_pyparser.models import Struct
from dumper7_pyparser.__main__ import main


def test_inherited_member_lookup(dump: Dump):
    pawn = dump.classes.APawn
    assert pawn.RootComponent.offset == 400
    assert pawn.RootComponent.owner == "AActor"
    assert "RootComponent" not in pawn.own_members
    assert "RootComponent" in pawn.members and "RootComponent" in pawn
    assert pawn["Outer"].owner == "UObject"
    assert pawn.find_member("Outer") == (dump.classes.UObject.Outer, dump.classes.UObject)
    assert pawn.find_member("Nope") is None


def test_most_derived_wins(dump: Dump):
    pawn = dump.classes.APawn
    assert pawn.Flags.owner == "APawn" and pawn.Flags.offset == 576
    assert dump.classes.AActor.Flags.owner == "UObject"


def test_parent_and_ancestors(dump: Dump):
    pawn = dump.classes.APawn
    assert pawn.parent is dump.classes.AActor
    assert pawn.parent_name == "AActor"
    assert [a.name for a in pawn.ancestors()] == ["AActor", "UObject"]
    assert dump.classes.UObject.parent is None
    assert pawn.is_subclass_of("UObject") and not pawn.is_subclass_of("UWorld")
    # struct inheritance resolves through the structs namespace too
    tick = dump.structs.FActorTickFunction
    assert tick.parent is dump.structs.FTickFunction
    assert tick.bCanEverTick.is_bitfield


def test_missing_member_raises_attribute_error(dump: Dump):
    with pytest.raises(AttributeError):
        dump.classes.UWorld.Nope
    with pytest.raises(KeyError):
        dump.classes.UWorld["Nope"]
    assert not hasattr(dump.classes.UWorld, "Nope")
    with pytest.raises(AttributeError):
        dump.classes.Nope


def test_functions_attached_to_classes(dump: Dump):
    world = dump.classes.UWorld
    assert world.functions.GetGameState is dump.functions.UWorld.GetGameState
    assert isinstance(world.GetGameState, Function)
    assert isinstance(world["GetLevels"], Function)
    assert "GetGameState" in world
    assert len(dump.classes.ULevel.functions) == 0


def test_inherited_functions(dump: Dump):
    pawn = dump.classes.APawn
    assert len(pawn.functions) == 0  # own functions only
    assert list(pawn.all_functions) == ["K2_SetActorLocation", "K2_DestroyActor"]
    assert pawn.K2_DestroyActor is dump.functions.AActor.K2_DestroyActor
    assert pawn["K2_DestroyActor"].owner == "AActor"
    assert "K2_DestroyActor" in pawn
    assert pawn.find_function("K2_DestroyActor") == (dump.functions.AActor.K2_DestroyActor, dump.classes.AActor)
    assert pawn.find_function("Nope") is None
    assert dump.classes.UObject.all_functions is dump.classes.UObject.functions


def test_dir_completion(dump: Dump):
    names = dir(dump.classes.APawn)
    assert {"RootComponent", "Controller", "K2_DestroyActor", "members", "parent"} <= set(names)


def test_package_prefixed_struct_names(dump: Dump):
    with pytest.raises(AttributeError, match="ambiguous"):
        dump.structs.FHitResult
    assert dump.structs["Engine::FHitResult"].size == 136
    assert dump.structs.FVector is dump.structs["FVector"]


def test_resolve(dump: Dump):
    m = dump.resolve("APawn::RootComponent")
    assert isinstance(m, Member) and m.owner == "AActor"
    f = dump.resolve("APawn::K2_DestroyActor")  # inherited function
    assert isinstance(f, Function) and f.owner == "AActor"
    assert dump.resolve("Engine::FHitResult::Location").offset == 16
    for bad in ("NoSeparator", "Nope::X", "UWorld::Nope", "::X"):
        with pytest.raises(KeyError):
            dump.resolve(bad)


def test_find_and_type_of(dump: Dump):
    assert dump.find("UWorld") is dump.classes.UWorld
    assert dump.find("FVector") is dump.structs.FVector
    assert dump.find("EWorldType") is dump.enums.EWorldType
    assert dump.find("Nope") is None
    assert dump.type_of(dump.classes.UWorld.PersistentLevel.type) is dump.classes.ULevel
    assert dump.type_of(dump.classes.UWorld.WorldType.type) is dump.enums.EWorldType
    assert dump.type_of(dump.classes.AActor.PrimaryActorTick.type) is dump.structs.FActorTickFunction
    assert dump.type_of(dump.classes.UWorld.ActorMap.type) is None  # TArray/TMap are not in the dump
    assert dump.type_of(TypeRef("int32")) is None
    assert dump.type_of(dump.classes.UWorld.PersistentLevel.type.sub_types or dump.classes.UWorld.Levels.type.sub_types[0]) is dump.classes.ULevel


def test_repr(dump: Dump):
    text = repr(dump)
    assert "classes=5" in text and "offsets=7" in text
    assert repr(dump.classes.APawn) == "<class APawn : AActor size=0x258 members=3>"
    assert repr(dump.structs.FVector).startswith("<struct FVector size=0xC")


def test_cli(fixture_dir, capsys):
    assert main([str(fixture_dir), "APawn::RootComponent", "UWorld::GetGameState"]) == 0
    out = capsys.readouterr().out
    assert "0x190" in out and "declared in AActor" in out and "GetGameState" in out
    assert main([str(fixture_dir), "UWorld::Nope"]) == 1
    assert "Nope" in capsys.readouterr().err


# -- characterization: the ancestor merge, the finds and the observed tables (hand-built dumps) --------------------


def _m(name: str, owner: str, offset: int = 0, size: int = 4, type_: TypeRef | None = None, **kw) -> Member:
    return Member(name, owner, type_ or TypeRef("int32"), offset, size, **kw)


def _f(name: str, owner: str) -> Function:
    return Function(name, owner, TypeRef("void"), (), 0, "")


def _st(name: str, members=(), parents=(), kind=TypeKind.CLASS) -> Struct:
    ns = Namespace({m.name if isinstance(m, Member) else m[0]: (m if isinstance(m, Member) else m[1]) for m in members}, label=name)
    return Struct(name, kind, 0x100, tuple(parents), ns)


def _dump_of(*structs: Struct, functions: dict[str, list[Function]] | None = None) -> Dump:
    fns = Namespace({k: Namespace({f.name: f for f in v}, label=k) for k, v in (functions or {}).items()}, label="functions")
    return Dump(classes=Namespace({s.name: s for s in structs}, label="classes"), functions=fns)


def test_no_parents_members_and_functions_are_the_own_namespaces():
    s = _st("UAlone", [_m("a", "UAlone")])
    _dump_of(s, functions={"UAlone": [_f("F", "UAlone")]})
    assert s.members is s.own_members
    assert s.all_functions is s.functions
    assert "F" in s.functions


def test_all_parents_missing_gives_a_new_labelled_namespace_equal_to_the_own_one():
    s = _st("UOrphan", [_m("a", "UOrphan")], parents=["UGone", "UAlsoGone"])
    _dump_of(s, functions={"UOrphan": [_f("F", "UOrphan")]})
    assert s.members is not s.own_members and s.members == s.own_members
    assert s.all_functions is not s.functions and s.all_functions == s.functions
    with pytest.raises(KeyError, match="not found in members of UOrphan"):
        s.members["Nope"]
    with pytest.raises(KeyError, match="not found in functions of UOrphan"):
        s.all_functions["Nope"]
    assert repr(s.members) == "<Namespace members of UOrphan: 1 entries>"
    assert repr(s.all_functions) == "<Namespace functions of UOrphan: 1 entries>"


def _three_levels():
    base = _st("UBase", [_m("a", "UBase", 0), _m("b", "UBase", 4)])
    mid = _st("UMid", [_m("c", "UMid", 8), _m("b", "UMid", 12)], parents=["UBase"])
    leaf = _st("ULeaf", [_m("d", "ULeaf", 16), _m("a", "ULeaf", 20)], parents=["UMid", "UBase"])
    fns = {"UBase": [_f("fa", "UBase"), _f("fb", "UBase")], "UMid": [_f("fc", "UMid"), _f("fb", "UMid")],
           "ULeaf": [_f("fd", "ULeaf"), _f("fa", "ULeaf")]}
    return _dump_of(base, mid, leaf, functions=fns), base, mid, leaf


def test_members_merge_keeps_base_order_and_most_derived_values():
    _, _base, mid, leaf = _three_levels()
    assert list(leaf.members) == ["a", "b", "c", "d"]            # an overridden key keeps the base-most position
    assert leaf.members["a"] is leaf.own_members["a"] and leaf.members["a"].owner == "ULeaf"
    assert leaf.members["b"] is mid.own_members["b"] and leaf.members["b"].owner == "UMid"
    assert leaf.members["c"] is mid.own_members["c"]
    assert list(mid.members) == ["a", "b", "c"] and mid.members["b"].owner == "UMid"


def test_functions_merge_keeps_base_order_and_most_derived_values():
    _, _base, mid, leaf = _three_levels()
    assert list(leaf.all_functions) == ["fa", "fb", "fc", "fd"]
    assert leaf.all_functions["fa"] is leaf.functions["fa"] and leaf.all_functions["fa"].owner == "ULeaf"
    assert leaf.all_functions["fb"] is mid.functions["fb"] and leaf.all_functions["fb"].owner == "UMid"
    assert leaf.all_functions["fc"] is mid.functions["fc"]


def test_merged_members_and_functions_are_cached_by_identity():
    _, _, mid, leaf = _three_levels()
    assert leaf.members is leaf.members and mid.members is mid.members
    assert leaf.all_functions is leaf.all_functions and mid.all_functions is mid.all_functions


def test_find_member_and_find_function_search_own_first_then_ancestors_most_derived_first():
    _, base, mid, leaf = _three_levels()
    assert leaf.find_member("a")[0] is leaf.own_members["a"] and leaf.find_member("a")[1] is leaf
    found = leaf.find_member("b")
    assert found[0] is mid.own_members["b"] and found[1] is mid
    found = leaf.find_member("c")
    assert found[0] is mid.own_members["c"] and found[1] is mid
    assert mid.find_member("a")[1] is base
    assert leaf.find_member("zzz") is None
    found = leaf.find_function("fb")
    assert found[0] is mid.functions["fb"] and found[1] is mid
    assert leaf.find_function("fa")[1] is leaf
    assert mid.find_function("fa")[1] is base
    assert leaf.find_function("zzz") is None


def test_find_member_tail_fallback_is_per_struct_unlike_the_merged_members():
    base = _st("UBase", [_m("X", "UBase", 0)])
    leaf = _st("ULeaf", [_m("Pkg::X", "ULeaf", 8)], parents=["UBase"])
    _dump_of(base, leaf)
    found = leaf.find_member("X")
    assert found[0] is leaf.own_members["Pkg::X"] and found[1] is leaf     # own struct first, via its ::X tail
    assert leaf.members["X"] is base.own_members["X"]                      # the merged data holds the base's verbatim X


def test_find_member_falls_through_to_the_base_when_the_own_tail_is_ambiguous():
    base = _st("UBase", [_m("X", "UBase", 0)])
    leaf = _st("ULeaf", [_m("A::X", "ULeaf", 8), _m("B::X", "ULeaf", 12)], parents=["UBase"])
    _dump_of(base, leaf)
    found = leaf.find_member("X")
    assert found[0] is base.own_members["X"] and found[1] is base


class _CountingNamespace(Namespace):
    """A Namespace whose ``values()`` calls are counted in a class-level list (instances are read-only)."""

    calls: ClassVar[list[int]] = []

    def values(self):
        type(self).calls.append(1)
        return super().values()


def test_observed_tables_are_not_built_at_load():
    d = _dump_of(_st("UA", [_m("a", "UA")]))
    assert d._observed_sizes is None and d._observed_alignments is None
    d.observed_size("int32")
    assert d._observed_sizes is not None and d._observed_alignments is not None
    d = _dump_of(_st("UA", [_m("a", "UA")]))
    assert d._observed_sizes is None and d._observed_alignments is None
    d.observed_alignment("int32")
    assert d._observed_sizes is not None and d._observed_alignments is not None


def test_observed_tables_for_fixed_array_pointer_bitfield_and_disagreeing_members():
    arr, ptr, bit, odd = TypeRef("FArr"), TypeRef("FPtr", "S", "*"), TypeRef("FBit"), TypeRef("FOdd")
    s = _st("UA", [
        _m("arr", "UA", 4, 16, arr, array_dim=2),
        _m("ptr", "UA", 24, 8, ptr),
        _m("bit", "UA", 32, 1, bit, bit_offset=3),
        _m("o1", "UA", 40, 4, odd),
        _m("o2", "UA", 48, 8, odd),
    ])
    d = _dump_of(s)
    assert d.observed_size("FArr") is None and d.observed_alignment("FArr") == 4   # fixed array: no size, but aligned
    assert d.observed_size("FPtr") is None and d.observed_alignment("FPtr") is None
    assert d.observed_size("FBit") is None and d.observed_alignment("FBit") is None
    assert d.observed_size("FOdd") is None and d.observed_alignment("FOdd") == 8   # sizes disagree; offsets 40, 48 -> 8


def test_observed_tables_are_built_in_one_shared_pass_and_cached():
    classes = _CountingNamespace({"UA": _st("UA", [_m("a", "UA", 4, 4, TypeRef("FFoo"))])}, label="classes")
    structs = _CountingNamespace({"FB": _st("FB", [_m("b", "FB", 8, 4, TypeRef("FFoo"))], kind=TypeKind.STRUCT)}, label="structs")
    d = Dump(classes=classes, structs=structs)
    _CountingNamespace.calls.clear()
    for _ in range(5):
        assert d.observed_size("FFoo") == 4
    for _ in range(5):
        assert d.observed_alignment("FFoo") == 4
    # each pass walks classes and structs, so two namespaces' values() calls count as one pass
    passes = len(_CountingNamespace.calls) // 2
    assert passes == 1                               # one shared pass serves both tables
    before = len(_CountingNamespace.calls)
    d.observed_size("FFoo")
    d.observed_alignment("FFoo")
    d.observed_size("FNone")
    assert len(_CountingNamespace.calls) == before


def _opt(inner: TypeRef) -> TypeRef:
    return TypeRef("TOptional", "D", "", (inner,))


def test_observed_size_of_optionals_is_keyed_by_the_full_type():
    f, i64, ptr = TypeRef("float"), TypeRef("int64"), TypeRef("AFoo", "C", "*")
    d = _dump_of(_st("UA", [
        _m("a", "UA", 0, 8, _opt(f)), _m("b", "UA", 8, 16, _opt(i64)), _m("c", "UA", 24, 8, _opt(ptr)),
        _m("d", "UA", 32, 4, TypeRef("int32")),
    ]))
    assert (d.observed_size_of(_opt(f)), d.observed_size_of(_opt(i64)), d.observed_size_of(_opt(ptr))) == (8, 16, 8)
    assert d.observed_size_of(_opt(TypeRef("int32"))) is None          # TOptional<int32> was never a member
    assert d.observed_size("TOptional") is None                        # the name-keyed table mixes every T
    assert d.observed_size_of(TypeRef("int32")) == 4                   # any other type: the name-keyed size
    assert d.observed_size_of(TypeRef("FNone")) is None


def test_observed_size_of_an_optional_refuses_members_that_disagree_or_are_not_plain():
    f = TypeRef("float")
    d = _dump_of(_st("UA", [
        _m("a", "UA", 0, 8, _opt(f)), _m("b", "UA", 8, 12, _opt(f)),                       # same type, two sizes
        _m("arr", "UA", 24, 16, _opt(TypeRef("int8")), array_dim=2),                       # fixed array: not plain
        _m("ptr", "UA", 40, 8, TypeRef("TOptional", "D", "*", (TypeRef("int16"),))),       # pointer: not plain
        _m("bit", "UA", 48, 1, _opt(TypeRef("int64")), bit_offset=1),
    ]))
    assert d.observed_size_of(_opt(f)) is None
    for t in ("int8", "int16", "int64"):
        assert d.observed_size_of(_opt(TypeRef(t))) is None


def test_only_optionals_enter_the_optional_table():
    d = _dump_of(_st("UA", [_m("a", "UA", 0, 8, _opt(TypeRef("float"))), _m("b", "UA", 8, 16, TypeRef("TArray", "C", "", (TypeRef("float"),)))]))
    d.observed_size("float")
    assert set(d._observed_optionals) == {_opt(TypeRef("float"))}
    d2 = _dump_of(_st("UA", [_m("b", "UA", 8, 16, TypeRef("TArray", "C", "", (TypeRef("float"),)))]))
    d2.observed_size("float")
    assert d2._observed_optionals == {}


def test_observed_size_of_builds_the_shared_tables_once():
    d = _dump_of(_st("UA", [_m("a", "UA", 0, 8, _opt(TypeRef("float")))]))
    assert d._observed_sizes is None
    assert d.observed_size_of(_opt(TypeRef("float"))) == 8
    assert d._observed_sizes is not None


def test_package_version_matches_pyproject():
    import re
    from pathlib import Path

    import dumper7_pyparser

    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("pyproject.toml is not next to the tests (installed copy)")
    found = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.MULTILINE)
    assert found is not None, f"no version = \"...\" line in {pyproject}"
    assert dumper7_pyparser.__version__ == found.group(1)


# -- property flags --------------------------------------------------------------


def test_has_property_flags_is_false_without_flags(dump: Dump):
    assert dump.has_property_flags is False
    assert Dump().has_property_flags is False


@pytest.mark.parametrize("kind", ["classes", "structs"])
def test_has_property_flags_sees_an_own_member_of_a_class_or_struct(kind):
    int_ = ["int32", "D", "", []]
    entries = [{"A": [{"X": [int_, 0, 4, 1]}]}, {"B": [{"Y": [int_, 0, 4, 1, -1, 0]}]}]
    assert Dump.from_raw(**{kind: entries}).has_property_flags is True


def test_has_property_flags_is_computed_on_first_use_and_cached():
    member = _m("X", "A")
    d = _dump_of(_st("A", [member]))
    member.property_flags = 0x20
    assert d.has_property_flags is True
    member.property_flags = None
    assert d.has_property_flags is True
    d._link()
    assert d.has_property_flags is False


def test_synthetic_members_have_unknown_property_flags():
    d = Dump.from_raw(structs=[{"S": [{"O": [["TOptional", "D", "", [["int32", "D", "", []]]], 0, 8, 1, -1, 0x20]}]}])
    pair = d.pair_struct(TypeRef("int32"), TypeRef("int32"))
    optional = d.type_of(d.structs.S.O.type)
    assert optional is not None
    members = [*pair.members.values(), *optional.members.values()]
    assert len(members) == 4
    assert all(m.property_flags is None and m.is_replicated is None for m in members)
    raw = chain(d, "S.O.@0x00:int32").hops[-1].member
    assert raw is not None and raw.property_flags is None
