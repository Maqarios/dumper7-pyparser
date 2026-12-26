"""Object-style access to Dumper-7 Dumpspace JSON dumps.

    from dumper7_pyparser import load_dump

    dump = load_dump("path/to/Dumpspace")
    dump.classes.UWorld.PersistentLevel.offset   # int
    dump.structs.FVector.X.type                  # TypeRef('float')
    dump.enums.EFoo.Bar                          # int
    dump.functions.UWorld.GetName.signature      # str
    dump.offsets.OFFSET_GWORLD                   # int

Pointer-chain queries (opt-in, no memory access) live in ``dumper7_pyparser.chains``.
"""

from ._io import FILE_NAMES
from ._namespace import Namespace
from .dump import Dump, load_dump
from .models import PROPERTY_NET, PROPERTY_REP_NOTIFY, PROPERTY_REP_SKIP, EnumDef, FileInfo, Function, Gap, GapKind, Member, Param, Struct
from .types import HANDLE_FAMILIES, PLAIN_DEREF_FAMILIES, DumpFormatError, TypeKind, TypeRef, unqualified

__all__ = [
    "FILE_NAMES",
    "HANDLE_FAMILIES",
    "PLAIN_DEREF_FAMILIES",
    "PROPERTY_NET",
    "PROPERTY_REP_NOTIFY",
    "PROPERTY_REP_SKIP",
    "Dump",
    "DumpFormatError",
    "EnumDef",
    "FileInfo",
    "Function",
    "Gap",
    "GapKind",
    "Member",
    "Namespace",
    "Param",
    "Struct",
    "TypeKind",
    "TypeRef",
    "load_dump",
    "unqualified",
]

__version__ = "0.8.0"
