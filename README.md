# dumper7-pyparser

Object-style Python access to the JSON files that [Dumper-7](https://github.com/Encryqed/Dumper-7)
writes in its `Dumpspace/` output folder (the same files served by
[dumpspace.spuckwaffel.com](https://dumpspace.spuckwaffel.com)).

Zero runtime dependencies. Python 3.10+.

## Install

```bash
pip install git+https://github.com/Maqarios/dumper7-pyparser
# or, from a checkout:
pip install .
```

## Usage

```python
from dumper7_pyparser import load_dump

dump = load_dump("path/to/Dumpspace")   # plain .json or .json.gz, any subset of the five files

# classes and structs
world = dump.classes.UWorld
world.size                               # 0x800
world.PersistentLevel                    # Member
world.PersistentLevel.offset             # 0x30
hex(world.PersistentLevel)               # '0x30'  (Member supports int()/hex())
str(world.ActorMap.type)                 # 'TMap<FName, AActor*>'
world.PersistentLevel.type.name          # 'ULevel'
world.PersistentLevel.type.is_pointer    # True

dump.structs.FVector.X.offset            # 0

# inheritance is transparent
pawn = dump.classes.APawn
pawn.RootComponent.owner                 # 'AActor'   (declared on a parent)
pawn.own_members                         # only APawn's own fields
pawn.members                             # merged chain, most-derived wins
pawn.parent.name                         # 'AActor'
[a.name for a in pawn.ancestors()]       # ['AActor', 'UObject']
pawn.find_member("Outer")                # (Member, declaring Struct)
dump.subclasses(dump.classes.AActor)     # direct subclasses of AActor, classes first
dump.family(dump.classes.AActor)         # AActor and everything deriving from it

# replication flags (None when the dump does not say)
dump.has_property_flags                  # True if any class or struct member has flags
role = dump.classes.APawn.RemoteRole     # declared on AActor
role.property_flags                      # raw EPropertyFlags, e.g. 0x20 (PROPERTY_NET is set)
role.is_replicated                       # Net and not RepSkip
role.rep_notify                          # replicated and RepNotify
role.rep_skip                            # RepSkip

# functions (own + inherited via attribute access)
pawn.K2_DestroyActor.offset
dump.functions.AActor.K2_SetActorLocation.signature
# 'bool K2_SetActorLocation(FVector& NewLocation, bool bSweep, FHitResult& SweepHitResult, bool bTeleport)'
dump.functions.AActor.K2_SetActorLocation.flags   # ('Final', 'Native', 'Public', 'BlueprintCallable')

# enums
dump.enums.EWorldType.Game               # 1
dump.enums.EWorldType.name_of(1)         # 'Game'
dump.enums.EWorldType.underlying_type    # 'uint8'

# global offsets
dump.offsets.OFFSET_GWORLD
dump.offsets.OFFSET_GOBJECTS

# lookups
dump.resolve("APawn::RootComponent")     # Member or Function, walks inheritance
dump.find("FVector")                     # class, struct or enum by name
dump.type_of(world.PersistentLevel.type) # the Struct/EnumDef a TypeRef points at

# file metadata
dump.info.classes.updated_at             # datetime (UTC)
dump.info.offsets.credit                 # {'dumper_used': 'Dumper-7', ...}
```

`dump.subclasses(struct)` lists the classes and structs whose first parent resolves to `struct`:
classes first, then structs, each in dump order. A first parent that does not resolve (missing or
ambiguous) makes its child a root, listed under no struct. The result is `()` for a leaf, and for a
struct the dump does not hold (another dump's `Struct`, or a `pair_struct`).

`dump.family(struct)` is `struct` and everything deriving from it: what a pointer declared as
`struct` may point at. Its order is part of the contract. It starts with `struct`, then repeatedly
appends the direct subclasses of the last listed struct not yet expanded. So `A>{B, C}, B>{D}, C>{E}`
(A's direct subclasses are B and C, and so on) gives `(A, B, C, E, D)`. Each struct appears once, so a
parent cycle ends. It is `(struct,)` for a leaf and for a struct the dump does not hold.

The subclass index behind both is built once per dump, on the first call of either method.

### Getting a dump

Run Dumper-7 with the Dumpspace generator enabled and point `load_dump` at its `Dumpspace/` folder.
Public dumps from dumpspace.spuckwaffel.com can be fetched directly as the same five files:

```
https://raw.githubusercontent.com/Spuckwaffel/dumpspace/main/Games/<Engine>/<Location>/ClassesInfo.json.gz
```

where `<Engine>` and `<Location>` come from that repo's `Games/GameList.json` (e.g. `Unreal-Engine-4/Mordhau`).

### Caveats

- Replication flags need a dump whose member tuples carry them (a Dumper-7 build that writes `propertyFlags`).
  Without them `property_flags` and the three properties built on it are `None` (unknown), which is not the same as
  `0` (known, no flags). Synthetic members (optional, delegate, field path, pair, raw segments) are always `None`.
- The flag is static. It does not prove that the actor (or component) replicates, who receives the value or who has
  authority. "Not replicated" is not the same as "client-only": RPCs and derived state exist. An inline struct's
  fields carry no `Net` flag of their own: whether they are sent depends on the member that holds the struct, and for
  a struct with its own `NetSerialize`, a replicated holder does not mean every field is sent.
- Current Dumper-7 never sets the `&` reference marker on parameters, so `Param.is_reference` is
  `False` for its output. Out-parameters are not distinguishable from the dump alone.
- `TArray`, `TMap`, `TSubclassOf` and other templates have no definition in the dump, so
  `dump.type_of()` returns `None` for them; inspect `TypeRef.sub_types` instead. The one exception
  is `TPair<K, V>` (what a `TMap` slot holds): `type_of` returns the synthetic struct from
  `dump.pair_struct(K, V)` with `Key` and `Value` members. `TypeRef.is_pair` is true for such a ref
  (by value, not a pointer); `TypeRef.pair(K, V)` builds one.
- Three more templates the dump never defines are served as synthetic structs, cached like the pair
  (the same object for an equal ref; a pointer-typed ref gets none):
  `TOptional<T>` has `Value: T` at 0 and, when the size the dump's members give this exact
  `TOptional<T>` (`dump.observed_size_of(ref)`) is larger than `T`, `bIsSet: bool` right after it
  (equal size is the intrusive unset state: `Value` only; never observed: `None`);
  `FDelegateProperty_` has `Object: TWeakObjectPtr<UObject*>` at 0 and `FunctionName: FName` at 8, served
  when the dump's members of it are `8 + FName` bytes (or it has none); `TFieldPath<...>` has
  `ResolvedOwner: TWeakObjectPtr<UStruct*>` at 8 and `Path: TArray<FName>` at 16, served when its
  members are 32 bytes (that field order is an engine hypothesis, not reflected).
- `TypeRef.family` says what a type name means, whatever the unreliable kind letter: `array set map pair
  class_ref interface weak soft soft_class lazy optional optional_untyped field_path delegate
  multicast_delegate sparse_delegate name string utf8_string ansi_string text`, `""` for any other name.
  `HANDLE_FAMILIES` (`weak soft soft_class lazy`: the first 8 bytes are a GObjects index and serial) and
  `PLAIN_DEREF_FAMILIES` (`class_ref interface`: the first 8 bytes are an address) are exported from the package.

### Unreflected ranges

Native C++ members are not reflected, so parts of a struct's `[0, size)` are covered by no member.
`dump.gaps(struct)` returns them as a tuple of `Gap(start, end, owner, kind, padding, soft)`, sorted by `start`
and cached per struct (nothing is computed at load):

```python
for gap in dump.gaps(dump.classes.APlayerController):
    print(gap)   # e.g. hole APlayerController 0x6E8..0x708 (size 0x20)
```

- Coverage is the union of every inheritance level's own members, so a parent member shadowed by a child's
  same-named one still counts, and a child member placed below its parent's size covers those bytes.
  The members' union and the gaps partition `[0, size)` (members can overlap). The first `gaps()` call builds one
  lazy dump-wide index (for `soft`).
- A gap lies inside one level's byte range; `owner` is that level's name.
- `kind`: `hole` (between members), `tail` (up to the end of the owner's range), `header` (the root level of
  a class that has no members, usually the `UObject` header) and `missing_parent` (bytes that may belong to a
  parent the dump does not define; `owner` is that parent's name).
- `padding` is true when alignment alone explains the gap (never for `header` and `missing_parent`).
- `soft`, on any gap: how many of its trailing bytes some descendant in the dump covers with a member of its own
  (with `claimed_from = struct.size - claim`, `soft = max(0, end - max(start, claimed_from))`). Those bytes are not
  free in an instance of that descendant. `str(gap)` appends ` soft 0x8` when it is non-zero.

### Pointer chains

`dumper7_pyparser.chains` is an opt-in query layer that answers "how do I reach this member in
memory" using only the dump. It never reads memory: a chain is data plus a rendered string, and you
walk it with your own reader.

```python
from dumper7_pyparser.chains import chain, find_paths

c = chain(dump, "GWorld.PersistentLevel.Actors[0]")   # values below are from a real Mordhau dump
c.offsets            # [0x59200F8, 0x30, 0x98, 0x0]   module-relative, Cheat-Engine style
c.base               # 'module'  ('object' when rooted at a class, e.g. "UWorld.PersistentLevel")
c.result_type        # TypeRef('AActor*')
print(c.render())
# GWorld.PersistentLevel.Actors[0]
#   [module base]
#   +0x59200F8 GWorld : UWorld*  -> deref
#   +0x30     PersistentLevel : ULevel*  -> deref
#   +0x98     Actors : TArray<AActor*>  -> read Data pointer
#   +0x0      [0] : AActor*  (index 0 x 8)  -> deref
#   offsets: [0x59200F8, 0x30, 0x98, 0x0]

for route in find_paths(dump, "GWorld", "APlayerController"):
    print(route)     # e.g. GWorld.OwningGameInstance.LocalPlayers[0].PlayerController: 0x59200F8 -> 0x180 -> 0x38 -> 0x0 -> 0x30  (APlayerController*)
```

Offsets contract: `addr = base; for off in offsets[:-1]: addr = read_pointer(addr + off); result = addr + offsets[-1]`.
`base` is the game module's image base for `module` chains and an instance address for `object`
chains. The result is the address *of* the final member; if `result_is_pointer` read it once more.
Embedded structs are folded into a single offset.

`Chain.handles` is a tuple of positions in `offsets`: `k` is in it when the 8 bytes read at `addr + offsets[k]`
are a handle (`int32` GObjects index, `int32` serial), not an address. It is empty unless the chain was made with
`handles=True`. For the last position (a chain that ends on a handle member) it is the read the caller makes
because `result_is_pointer` is true. The matching `Hop` has `deref=True` and `via` set to the family
(`"weak"`, `"soft"`, `"soft_class"`, `"lazy"`); `via` is `None` on every address hop.

- Roots: a class/struct, `Owner::Member`, or an `OffsetsInfo.json` global (`GWorld`, `GObjects`,
  `GNames`, or any raw `OFFSET_*` key). Only `GWorld` is a pointer the chain can descend through.
- Index steps: fixed C arrays and `TArray` (data pointer at +0, stride from the dump or a small
  primitive table; `pointer_size=` defaults to 8), and the sparse containers `TSet`/`TMap`:
  `Set[2]` is the element, `Map[3]` a `TPair<K, V>` whose `.Key`/`.Value` continue the walk
  (`Map[3].Value(APawn).Controller`). The index is the slot in the engine's sparse array, holes
  included: the dump cannot say which slots are live, so a walker must test bit `i` of the
  container's allocation flags (inline words at +0x10, or at the pointer at +0x20 when `MaxBits`
  at +0x2C exceeds 128) and knows the live count as `Num - NumFreeIndices` (+0x08, +0x34). Each
  slot is `TSetElement<T> { T; int32 HashNextId; int32 HashIndex }`, so the stride
  (`chains.set_element_layout`) needs the element's alignment, which no Dumpspace records:
  `chains.alignment` takes pointers and primitives as exact, an enum as the size the dump's members of it have (else
  its underlying type, which Dumper-7 derives from the values and may differ), dump-defined structs from
  their members (raised to 16 for the SIMD types `FQuat`/`FVector4`/`FPlane`/`FMatrix`/`FTransform`),
  and undefined types such as `FName`, `FText` or `TWeakObjectPtr` from the largest power of two
  dividing every offset the dump's own members of that type sit at (`dump.observed_alignment`).
  Smart pointers still raise `ChainError`. `chains.set_element_layout(dump, elem)` returns
  `(size, align, stride)` for a slot holding `elem`; for a `TMap` pass `TypeRef.pair(K, V)`.
- Casts: `Actors[0](APawn).Controller` or `Controller(APlayerController).PlayerCameraManager` re-type
  an object pointer as a subclass defined in the dump (the declared class itself, or one deriving
  from it), so the walk can continue into members the declared type lacks. The hop keeps its offset
  and gets `cast` set; the dump cannot know what the object really is, so the caller must. Roots and
  non-pointers cannot be cast.
- Raw offset segment: `Opaque[0].Value.@0x04:float` names a type at a byte offset inside a struct or
  class the dump gives no members for. `@<offset>:<type>`, the offset hex (`0x4`) or decimal, the type
  one of `chains.RAW_TYPES` (`bool int8 uint8 int16 uint16 int32 uint32 int64 uint64 float double`,
  case-sensitive). `parse_path` returns the canonical `@0x04:float` (`@0x{offset:02X}:{type}`), which
  `chains.raw_segment(offset, type)` builds and `chains.raw_parts(token)` takes apart
  (`(offset, type)`, or `None` for anything that is not a raw segment). It must be the last element, cannot be the root, takes no
  index or cast, and must lie inside the struct (`offset + size <= struct.size`, else `ChainError`
  naming the size; after a cast the cast target's size, otherwise the declared struct's). The hop looks like a member's (a synthetic `Member`), so offsets fold as usual.
  Reading is allowed on any struct, class or pair slot; whether writing is safe is the caller's call.
- Raw pointer segment: `@<offset>:ptr` (`chains.RAW_POINTER`, not in `RAW_TYPES`) is a pointer the dump does not
  reflect, and a path may continue through it. `@0x7A0:ptr(UFoo)` casts the pointee to a class the dump defines
  (a struct is refused). `chains.raw_segment(offset, "ptr", "UFoo")` builds it, `raw_cast(token)` returns its class,
  `parse_path` yields `("@0x7A0:ptr", None, "UFoo")`. Every raw hop has `Hop.raw` (`"int32"`, ..., `"ptr"`); a pointer hop has
  `deref=True`, a synthetic `void*` member, and `cast` set when cast. `Chain.handles` stays `()`.

  | path | meaning |
  | --- | --- |
  | `C.@0x7A0:ptr` | ends on the pointer; `result_is_pointer` is true |
  | `C.@0x7A0:ptr(UFoo).Member` | dereference, cast to `UFoo`, continue with its members |
  | `C.@0x7A0:ptr(UFoo).@0x30:int32` | a raw word inside it, bounded by `UFoo.size` |
  | `C.@0x7A0:ptr.@0x18:int32` | untyped native memory, a raw word at +0x18 (no size bound) |
  | `C.@0x7A0:ptr.@0x18:ptr(UItem).Count` | a pointer inside native memory, cast to `UItem`, then a member |

  After an uncast `ptr` only raw segments may follow. `Hop.raw` is set on the raw hop itself only; hops after a raw
  pointer are ordinary, so scan every hop or use `Chain.through_raw_pointer` (true when a hop other than the last is
  a raw pointer: the value is read through a pointer the dump does not reflect and nothing verifies; a path that
  merely ends on one is false). On a raw pointer hop `cast` is not a re-typing of a declared type: there is none, the
  target is any class of the dump and nothing checked it, so a runtime guard must verify the object really is of that
  class. For a cast hop `hop.type` and `hop.cast` are authoritative; the synthetic `hop.member.type` stays `void*`,
  and `hop.member.owner` is the placeholder `"<untyped memory>"` behind an uncast pointer (not a struct name).
- Typed raw segment (opt-in): with `typed=True`, `chain`, `parse_path`, `raw_parts`, `raw_cast` and `raw_segment`
  also take `@<offset>:Type[index](Cast)`, where `Type := Name | Name<Arg, ...>` and `Arg := Type` or `Type*`. The
  segment stands for a member of that type at that offset, so indexes, casts, handles (still with `handles=True`) and
  struct members work as on a reflected one, and the path may continue.

  | path | meaning |
  | --- | --- |
  | `C.@0x2B4:FVector.X` | a member of a struct that starts at +0x2B4 |
  | `C.@0x2B8:TArray<AActor*>[2](APawn).Health` | element 2 of an array header at +0x2B8, cast, then a member |
  | `C.@0x2C0:TWeakObjectPtr<AActor*>` | a handle; descending through it needs `handles=True` |
  | `C.@0x2C8:FName` | likewise `FString`, `FText`, an enum, `TSoftObjectPtr<..>`, `TSubclassOf<..>` |
  | `C.@0x2D0:TMap<FName,int32>[0].Value` | the value in a map slot |

  A name is, in this order, a scalar of `RAW_TYPES`, a struct, an enum or a type the dump's members use; a class is
  taken only as a pointer inside a template (`AActor*`), and `A::B` names resolve as elsewhere. Refused with a
  `ChainError`: unknown or ambiguous names, a class by value, a top-level `*` (`@<offset>:ptr(UFoo)` stays the only
  pointer spelling), `ptr` inside a template, a wrong number of template arguments, and a type that cannot be sized.
  `TWeakObjectPtr`, `TSoftObjectPtr`, `TSoftClassPtr`, `TLazyObjectPtr`, `TSubclassOf` and `TScriptInterface` take
  only a class pointer. A struct pointer that is an element, key or value of a typed container may end a path but not
  be followed: nothing can verify what it points at.
  The size is `chains.element_size`'s; a `TArray` (16) and a `TWeakObjectPtr` (8) the dump has no member of take
  those sizes. The segment must fit the struct like a scalar one (no bound behind an uncast `ptr`). Canonical text
  has no spaces (`TMap<FName,int32>`; spaces after commas are accepted) and uses the names the dump resolved
  (`FHitResult` becomes `Engine::FHitResult`), and `Chain.path` parses back to an equal chain. `Hop.raw` of the segment's hop is that type text. The dump cannot say the bytes hold such a value: reading
  is the caller's guess, and writing more so. `Chain.through_raw` is true when a hop other than the last is raw.
  `Chain.through_raw_pointer` is also true when a typed segment, or a member of the struct it names, is followed as
  a pointer or handle before the last hop. Without `typed` (the default) none of this changes anything.
- `TSubclassOf<X>` and `TScriptInterface<X>` members are descended like pointers with no opt-in: the first 8
  bytes are an address, and the next member is looked up in the dump's `UClass` (not `X`) respectively
  `UObject` (not the interface). A cast on such a hop is checked against that class.
- `chain(dump, path, handles=True)` also descends through `TWeakObjectPtr<X>`, `TSoftObjectPtr<X>`,
  `TSoftClassPtr<X>` (typed `UClass`) and `TLazyObjectPtr<X>` members and container elements, in `X`. The
  hop reads a handle, so the caller resolves it through GObjects instead of reading an address (`Chain.handles`,
  `Hop.via`). Without `handles=True` (the default) descending through one is a `ChainError`, so a caller that only
  knows `offsets` never reads handle bytes as a pointer.
- Old UE4 dumps name delegate members `UDelegateProperty_` and `UMulticastDelegateProperty_`; parsing maps them to
  `FDelegateProperty_` and `FMulticastInlineDelegateProperty_` (before UE 4.22 a multicast delegate is the inline form).
- A `FMulticastInlineDelegateProperty_` member indexes like a `TArray<FDelegateProperty_>`
  (`Multi[0].FunctionName`); a fixed array of object pointers indexes, then dereferences (`Slots[2].Health`).
- A raw segment is also accepted after a plain member whose type has no definition and no synthetic struct
  (`FOptionalProperty_`, `FText`, ...), bounded by the member's size (one element's size for a fixed array, indexed or not:
  `Arr.@0x04:int32` is element 0); not after a primitive, enum, name, string, container or handle pointer.
- `find_paths(dump, src, dst, max_depth=3, include_subclasses=True, limit=50)` does a breadth-first
  search over member types and returns runnable chains, using `[0]` for array elements.

```bash
python -m dumper7_pyparser path/to/Dumpspace --chain "GWorld.Levels[0].Actors" --paths GWorld APlayerController
```

### Names that are not valid attributes

Dumper-7 emits `Package::Name` when a name is not unique (e.g. `Engine::FHitResult`).
Attribute access falls back to the unique key with that suffix, so `dump.structs.FVector`
still works when the file says `CoreUObject::FVector`. If the suffix is ambiguous, or the name
clashes with a real attribute such as `size` or `keys`, use item access: `dump.structs["Engine::FHitResult"]`,
`dump.classes.UWorld["size"]`.

`unqualified(name)` (importable from the package root) returns the part of `name` after the last
`::`, or `name` itself when there is none: `unqualified("Engine::FHitResult")` is `'FHitResult'`.
It is not the rule the library's own lookups use: `Namespace` lookups, `find_struct` and
`is_subclass_of` accept any unique `::`-suffix, including a multi-segment one (`B::C` matches `A::B::C`).

### Command line

```bash
python -m dumper7_pyparser path/to/Dumpspace                 # counts + metadata
python -m dumper7_pyparser path/to/Dumpspace UWorld::Levels  # resolve Owner::Name
```

## File format

Each of `ClassesInfo.json`, `StructsInfo.json`, `EnumsInfo.json`, `FunctionsInfo.json`,
`OffsetsInfo.json` is `{"updated_at": "<ms epoch>", "version": 10202, "data": [...]}`.

| File | `data` entry |
|---|---|
| Classes / Structs | `{"Name": [{"__InheritInfo": ["Parent", ...]}, {"__MDKClassSize": n}, {"Member": [type, offset, size, arrayDim, bitOffset?, propertyFlags?]}, ...]}` |
| Enums | `{"EName": [[{"Value": n}, ...], "uint8"]}` |
| Functions | `{"Owner": [{"Func": [returnType, [[type, "&" or "", "name"], ...], offset, "Flag\|Flag"]}, ...]}` |
| Offsets | `["OFFSET_NAME", n]` |

`propertyFlags` is the property's raw unsigned 64-bit `EPropertyFlags` as a number. When it is present, `bitOffset` is
`-1` for a member that is no bitfield. The bits read here are exported as `PROPERTY_NET` (0x20), `PROPERTY_REP_SKIP`
(0x80000000) and `PROPERTY_REP_NOTIFY` (0x100000000).

A `type` is `[name, kind, extended, [subTypes...]]` where `kind` is `D`efault, `S`truct, `C`lass,
`E`num or `F`unction and `extended` is `"*"` for pointers. Template arguments live in `subTypes`.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/ruff check src tests
.venv/bin/mypy
```
