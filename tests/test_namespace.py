import pytest

from dumper7_pyparser import Namespace


@pytest.fixture
def ns() -> Namespace[int]:
    return Namespace({"UObject": 1, "Engine::FHitResult": 2, "Other::FHitResult": 3, "Core::FVector": 4, "keys": 5}, label="t")


def test_attribute_and_item_access(ns):
    assert ns.UObject == 1
    assert ns["UObject"] == 1
    assert ns.get("UObject") == 1
    assert ns.get("Nope") is None
    assert ns.get("Nope", 0) == 0


def test_package_suffix_fallback(ns):
    assert ns.FVector == 4
    assert ns["FVector"] == 4
    assert "FVector" in ns
    assert ns["Core::FVector"] == 4


def test_ambiguous_suffix_raises(ns):
    with pytest.raises(KeyError, match="ambiguous"):
        ns["FHitResult"]
    with pytest.raises(AttributeError, match="ambiguous"):
        ns.FHitResult
    assert "FHitResult" not in ns
    assert ns["Engine::FHitResult"] == 2


def test_missing_raises_attribute_error_for_hasattr(ns):
    assert not hasattr(ns, "Missing")
    with pytest.raises(KeyError):
        ns["Missing"]
    assert getattr(ns, "Missing", "dflt") == "dflt"


def test_real_attributes_win_over_keys(ns):
    assert callable(ns.keys)
    assert ns["keys"] == 5


def test_mapping_protocol_and_order(ns):
    assert list(ns) == ["UObject", "Engine::FHitResult", "Other::FHitResult", "Core::FVector", "keys"]
    assert len(ns) == 5
    assert dict(ns.items())["keys"] == 5
    assert 42 not in ns
    assert ns == {"UObject": 1, "Engine::FHitResult": 2, "Other::FHitResult": 3, "Core::FVector": 4, "keys": 5}


def test_dir_lists_identifier_keys(ns):
    names = dir(ns)
    assert "UObject" in names and "keys" in names
    assert "Engine::FHitResult" not in names


def test_read_only(ns):
    with pytest.raises(AttributeError):
        ns.UObject = 9
    with pytest.raises(TypeError):
        ns["X"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        hash(ns)


def test_repr_and_empty():
    assert "t" in repr(Namespace(label="t"))
    assert len(Namespace()) == 0


# -- the suffix index (0.3.1): same answers as the linear scan it replaced -----------------


def _linear(data: dict, key: str):
    """What ``Namespace.__getitem__`` did before the index: verbatim, else the one key ending in ``::key``."""
    if key in data:
        return data[key]
    candidates = [k for k in data if k.endswith("::" + key)]
    if len(candidates) == 1:
        return data[candidates[0]]
    if candidates:
        raise KeyError(f"{key!r} is ambiguous in t; candidates: {sorted(candidates)}")
    raise KeyError(f"{key!r} not found in t")


def test_nested_package_key_is_found_by_each_tail():
    ns = Namespace({"A::B::C": 1, "X::Y": 2}, label="t")
    assert ns["C"] == 1
    assert ns["B::C"] == 1
    assert ns["A::B::C"] == 1
    assert ns.get("B::C") == 1 and "B::C" in ns
    assert ns.get("B") is None and "B" not in ns        # a middle part is no tail


def test_ambiguous_key_with_a_package_in_it():
    ns = Namespace({"A::B::C": 1, "Z::B::C": 2}, label="t")
    with pytest.raises(KeyError, match="ambiguous"):
        ns["B::C"]
    with pytest.raises(KeyError, match=r"candidates: \['A::B::C', 'Z::B::C'\]"):
        ns["C"]
    assert ns.get("C") is None and ns.get("C", 7) == 7 and "C" not in ns     # as before: no answer, no error
    assert ns["A::B::C"] == 1


def test_a_verbatim_key_wins_over_a_tail():
    ns = Namespace({"FVector": 1, "Core::FVector": 2, "Other::FVector": 3}, label="t")
    assert ns["FVector"] == 1 and ns.get("FVector") == 1 and "FVector" in ns


def test_a_miss_on_an_empty_namespace():
    ns = Namespace(label="t")
    assert ns.get("Nope") is None and "Nope" not in ns
    with pytest.raises(KeyError, match="'Nope' not found in t"):
        ns["Nope"]


def test_the_index_is_built_once_even_when_no_key_has_a_package():
    """Most namespaces hold no ``Package::Name`` key: their (empty) index must not be rebuilt on every miss,
    which would be the linear scan again."""
    ns = Namespace({"UObject": 1, "AActor": 2}, label="t")
    assert ns._tails is None                 # lazy: nothing is built until a miss
    assert ns["UObject"] == 1 and ns._tails is None
    assert ns.get("Nope") is None
    built = ns._tails
    assert built == {}
    assert "Other" not in ns and ns.get("Nope2", 0) == 0
    with pytest.raises(KeyError):
        ns["Nope3"]
    assert ns._tails is built


def test_non_string_keys_behave_as_before():
    ns = Namespace({"UObject": 1}, label="t")
    assert 42 not in ns
    with pytest.raises(TypeError):
        ns[1]  # type: ignore[index]
    with pytest.raises(TypeError):
        ns.get(None)  # type: ignore[arg-type]


def test_the_index_answers_exactly_like_the_linear_scan():
    data = {"UObject": 1, "Engine::FHitResult": 2, "Other::FHitResult": 3, "Core::FVector": 4, "keys": 5,
            "A::B::C": 6, "Z::B::C": 7, "Q::B::D": 8, "A:::B": 9, "P::": 10, "::Lead": 11, "FVector2": 12,
            "Deep::Er::Still::Leaf": 13, "Leaf": 14, "M::Leaf": 15}
    ns = Namespace(data, label="t")
    probes = set(data) | {""}
    for key in data:
        for pos in range(len(key) + 1):
            probes.add(key[pos:])            # every tail, the ones the scan accepts and the ones it does not
    probes |= {"Nope", "B", "C", "D", ":B", "B::C", "Er::Still::Leaf", "Still::Leaf", "ector"}
    for key in sorted(probes):
        try:
            want = _linear(data, key)
        except KeyError as exc:
            with pytest.raises(KeyError) as got:
                ns[key]
            assert got.value.args == exc.args, key
            assert ns.get(key, "dflt") == "dflt", key
            assert key not in ns, key
        else:
            assert ns[key] == want, key
            assert ns.get(key, "dflt") == want, key
            assert key in ns, key
