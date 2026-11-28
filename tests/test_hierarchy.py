import random
import threading
from typing import ClassVar

from dumper7_pyparser import Dump, Member, TypeKind, TypeRef
from dumper7_pyparser._namespace import Namespace
from dumper7_pyparser.models import Struct


def _st(name: str, parents=(), kind=TypeKind.CLASS, members=()) -> Struct:
    ns = Namespace({m.name: m for m in members}, label=name)
    return Struct(name, kind, 0x100, tuple(parents), ns)


def _build(classes: dict[str, list[str]] | None = None, structs: dict[str, list[str]] | None = None) -> Dump:
    """``name -> parent names`` per kind, in dump order."""
    return Dump(
        classes=Namespace({n: _st(n, p) for n, p in (classes or {}).items()}, label="classes"),
        structs=Namespace({n: _st(n, p, TypeKind.STRUCT) for n, p in (structs or {}).items()}, label="structs"),
    )


def _names(structs) -> list[str]:
    return [s.name for s in structs]


class _CountingNamespace(Namespace):
    """A Namespace whose ``values()`` calls are counted in a class-level list (instances are read-only)."""

    calls: ClassVar[list[int]] = []

    def values(self):
        type(self).calls.append(1)
        return super().values()


_TREE_1 = {"A": [], "B": ["A"], "C": ["A"], "D": ["B"], "E": ["C"]}
_TREE_2 = {"A": [], "B": ["A"], "C": ["A"], "F": ["A"], "D": ["B"], "G": ["C"], "E": ["C"], "H": ["G"]}


# -- subclasses -------------------------------------------------------------------


def test_subclasses_lists_children_in_dump_order_and_a_leaf_has_none():
    d = _build({"UBase": [], "UZ": ["UBase"], "UA": ["UBase"], "UM": ["UBase"], "UGrand": ["UZ"]})
    assert _names(d.subclasses(d.classes.UBase)) == ["UZ", "UA", "UM"]
    assert _names(d.subclasses(d.classes.UZ)) == ["UGrand"]
    assert d.subclasses(d.classes.UGrand) == ()
    assert isinstance(d.subclasses(d.classes.UBase), tuple)


def test_subclasses_lists_classes_before_structs_when_both_derive_from_the_same_parent():
    d = _build({"UBase": [], "UC1": ["UBase"], "UC2": ["UBase"]}, {"FS1": ["UBase"], "FS2": ["UBase"]})
    assert _names(d.subclasses(d.classes.UBase)) == ["UC1", "UC2", "FS1", "FS2"]
    d = _build({"UC": ["FBase"]}, {"FBase": [], "FS": ["FBase"]})
    assert _names(d.subclasses(d.structs.FBase)) == ["UC", "FS"]


def test_struct_inheritance_is_indexed_too():
    d = _build(structs={"FBase": [], "FMid": ["FBase"], "FLeaf": ["FMid"]})
    assert d.subclasses(d.structs.FBase) == (d.structs.FMid,)
    assert d.subclasses(d.structs.FMid) == (d.structs.FLeaf,)
    assert d.subclasses(d.structs.FLeaf) == ()


def test_only_the_first_parent_counts():
    d = _build({"UA": [], "UB": [], "UKid": ["UA", "UB"]})
    assert d.subclasses(d.classes.UA) == (d.classes.UKid,)
    assert d.subclasses(d.classes.UB) == ()


def test_a_missing_parent_makes_the_child_a_root_without_a_crash():
    d = _build({"UBase": [], "UKid": ["UBase"], "UOrphan": ["UGone"]}, {"FS": ["UGone"]})
    orphan, fs = d.classes.UOrphan, d.structs.FS
    for s in [*d.classes.values(), *d.structs.values()]:
        assert orphan not in d.subclasses(s) and fs not in d.subclasses(s)
    assert d.family(orphan) == (orphan,)


def test_an_ambiguous_tail_parent_lists_the_child_under_neither():
    d = _build({"A::X": [], "B::X": [], "UKid": ["X"]})
    assert d.subclasses(d.classes["A::X"]) == () and d.subclasses(d.classes["B::X"]) == ()
    assert d.family(d.classes.UKid) == (d.classes.UKid,)


def test_a_unique_tail_parent_resolves_and_so_does_the_qualified_name():
    d = _build({"Pkg::X": [], "UBare": ["X"], "UFull": ["Pkg::X"]})
    assert _names(d.subclasses(d.classes["Pkg::X"])) == ["UBare", "UFull"]


def test_a_class_that_resolves_to_itself_as_its_parent_is_not_listed_under_itself():
    d = _build({"Pkg::X": ["X"]})
    x = d.classes["Pkg::X"]
    assert d.find_struct("X") is x                       # the premise: the tail fallback finds the class itself
    assert x not in d.subclasses(x)
    assert d.subclasses(x) == ()
    assert d.family(x) == (x,)


def test_a_synthetic_pair_and_a_foreign_struct_have_no_subclasses_and_a_family_of_themselves():
    d = _build({"UBase": [], "UKid": ["FA"]}, {"FA": []})
    pair = d.pair_struct(TypeRef("int32"), TypeRef("AActor", TypeKind.CLASS, "*"))
    assert d.subclasses(pair) == () and d.family(pair) == (pair,)
    other = _build({"UOther": ["FA"]}, {"FA": []})
    foreign = other.structs.FA
    assert foreign is not d.structs.FA
    local_family = d.family(d.structs.FA)               # cached before the foreign one is asked for
    assert local_family == (d.structs.FA, d.classes.UKid)
    assert d.subclasses(foreign) == () and d.family(foreign) == (foreign,)
    assert d.family(foreign) != local_family
    assert d.family(d.structs.FA) is local_family
    assert d.subclasses(d.structs.FA) == (d.classes.UKid,)       # this dump's own FA still has its child


# -- family ------------------------------------------------------------------------


def test_family_order_is_the_last_unexpanded_struct_first_and_not_breadth_or_depth_first():
    d = _build(_TREE_1)
    assert _names(d.family(d.classes.A)) == ["A", "B", "C", "E", "D"]
    d = _build(_TREE_2)
    got = _names(d.family(d.classes.A))
    assert got == ["A", "B", "C", "F", "G", "E", "H", "D"]
    assert got != list("ABCFDGEH")                    # breadth-first
    assert got != list("ABDCGHEF")                    # pre-order depth-first
    assert _names(d.family(d.classes.C)) == ["C", "G", "E", "H"]
    assert d.family(d.classes.H) == (d.classes.H,)
    assert d.family(d.classes.F) == (d.classes.F,)


def test_a_parent_cycle_terminates_with_each_struct_once():
    d = _build({"UX": ["UY"], "UY": ["UX"]})
    x, y = d.classes.UX, d.classes.UY
    fam = d.family(x)
    assert fam[0] is x and set(fam) == {x, y} and len(fam) == 2


def test_family_is_the_struct_plus_the_transitive_closure_of_subclasses_without_duplicates():
    d = _build(
        {"UR": [], "UA": ["UR"], "UB": ["UR"], "UC": ["UA"], "UD": ["FS1"], "UOrphan": ["UGone"], "UX": ["UY"], "UY": ["UX"]},
        {"FS1": ["UB"], "FS2": ["FS1"], "FS3": ["UC"]},
    )
    for s in [*d.classes.values(), *d.structs.values()]:
        closure, todo = {s}, [s]
        while todo:
            for sub in d.subclasses(todo.pop()):
                if sub not in closure:
                    closure.add(sub)
                    todo.append(sub)
        fam = d.family(s)
        assert set(fam) == closure
        assert len(fam) == len(set(fam))
        assert fam[0] is s


# -- caching ------------------------------------------------------------------------


def test_family_is_cached_only_for_structs_that_have_subclasses():
    d = _build({"UA": [], "UB": ["UA"], "UC": ["UB"]}, {"FA": []})
    assert d._subclasses is None and d._families == {}
    a, c = d.classes.UA, d.classes.UC
    assert d.family(a) is d.family(a)
    assert d.family(d.classes.UB) is d.family(d.classes.UB)
    stored = len(d._families)
    assert stored >= 1
    d.family(c)
    d.family(d.structs.FA)
    foreign_ua = _build({"UA": []}).classes.UA
    assert d.family(a) == (a, d.classes.UB, c)
    assert d.family(foreign_ua) == (foreign_ua,)           # not d's cached tuple for the same name
    assert len(d._families) == stored


def test_the_subclass_index_is_built_lazily_on_the_first_call_of_either_method():
    d = _build({"UA": [], "UB": ["UA"]})
    assert d._subclasses is None and d._families == {}
    d.subclasses(d.classes.UA)
    assert d._subclasses is not None
    d = _build({"UA": [], "UB": ["UA"]})
    d.family(d.classes.UA)
    assert d._subclasses is not None


def test_the_index_is_built_once():
    classes = _CountingNamespace({n: _st(n, p) for n, p in {"UA": [], "UB": ["UA"], "UC": ["UA"], "UD": ["UB"]}.items()}, label="classes")
    structs = _CountingNamespace({"FS": _st("FS", ["UA"], TypeKind.STRUCT)}, label="structs")
    d = Dump(classes=classes, structs=structs)
    _CountingNamespace.calls.clear()
    for s in (classes.UA, classes.UB, classes.UC, classes.UD, structs.FS):
        d.subclasses(s)
        d.family(s)
    assert len(_CountingNamespace.calls) == 2         # one build: classes and structs walked once each


def test_concurrent_family_calls_agree():
    classes = {"URoot": []}
    for i in range(60):
        classes[f"UKid{i}"] = ["URoot"]
        for j in range(4):
            classes[f"UKid{i}_{j}"] = [f"UKid{i}"]
    d = _build(classes)
    root = d.classes.URoot
    results, errors = [], []
    barrier = threading.Barrier(8, timeout=10)

    def work():
        try:
            barrier.wait()
            results.append(d.family(root))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert not any(t.is_alive() for t in threads)
    assert not errors and len(results) == 8
    assert all(r == results[0] for r in results)
    assert len(results[0]) == len(classes)
    final = d.family(root)
    assert final is d.family(root)
    assert all(r == final for r in results)


# -- invariants over the fixture dump -----------------------------------------------


def test_fixture_subclasses_agree_with_find_struct(dump: Dump):
    seen = 0
    for c in [*dump.classes.values(), *dump.structs.values()]:
        if not c.parents:
            continue
        p = dump.find_struct(c.parents[0])
        if p is not None and p is not c:
            assert c in dump.subclasses(p)
            seen += 1
        else:
            for s in [*dump.classes.values(), *dump.structs.values()]:
                assert c not in dump.subclasses(s) or dump.find_struct(c.parents[0]) is s
    assert seen > 0


def test_fixture_family_members_descend_from_the_struct(dump: Dump):
    for x in [*dump.classes.values(), *dump.structs.values()]:
        fam = dump.family(x)
        assert fam[0] is x and len(fam) == len(set(fam))
        for m in fam[1:]:
            cur, reached = m, False
            for _ in range(len(dump.classes) + len(dump.structs) + 1):      # bound: a cycle cannot loop forever
                if not cur.parents:
                    break
                cur = dump.find_struct(cur.parents[0])
                if cur is None:
                    break
                if cur is x:
                    reached = True
                    break
            assert reached, f"{m.name} does not reach {x.name} through first parents"


def _reference_family(d: Dump, s: Struct) -> tuple[Struct, ...]:
    out, stack = [s], [s]
    while stack:
        for sub in d.subclasses(stack.pop()):
            out.append(sub)
            stack.append(sub)
    return tuple(out)


def test_family_equals_the_reference_walk_on_a_generated_acyclic_dump():
    rng = random.Random(20240607)
    classes: dict[str, list[str]] = {}
    structs: dict[str, list[str]] = {}
    names: list[str] = []
    for i in range(300):
        is_struct = rng.random() < 0.4
        name = f"{'F' if is_struct else 'U'}{i}"
        parents = [rng.choice(names)] if names and rng.random() < 0.85 else []      # some roots; the parent is any earlier node
        (structs if is_struct else classes)[name] = parents
        names.append(name)
    d = _build(classes, structs)
    mixed = sum(1 for s in d.classes.values() if {c.kind for c in d.subclasses(s)} == {TypeKind.CLASS, TypeKind.STRUCT})
    assert mixed > 0 and any(d.subclasses(s) for s in d.structs.values())           # the shape the test is about
    for s in [*d.classes.values(), *d.structs.values()]:
        assert d.family(s) == _reference_family(d, s)


def test_family_equals_the_reference_walk_on_the_fixture_dump(dump: Dump):
    for s in [*dump.classes.values(), *dump.structs.values()]:
        assert dump.family(s) == _reference_family(dump, s)


# -- Struct attribute access --------------------------------------------------------


def test_members_named_family_and_subclasses_still_resolve_on_a_struct():
    fam = Member("family", "UX", TypeRef("int32"), 0, 4)
    sub = Member("subclasses", "UX", TypeRef("int32"), 4, 4)
    s = _st("UX", members=[fam, sub])
    d = Dump(classes=Namespace({"UX": s}, label="classes"))
    assert s.family is fam and s["family"] is fam
    assert s.subclasses is sub and s["subclasses"] is sub
    assert d.family(s) == (s,)
