#!/usr/bin/env python3
"""Symbolizes the DIAG-RAW blocks the live renderer's diagnostics print (Windows).

    python scripts/symbolize-stacks.py <stderr.txt> [--last N] [--dbghelp PATH]

Each block lists frames as `m<i>+<offset>` and the modules `m<i> = <base> <path>` they belong
to; this loads every module's symbols with dbghelp (its PDB beside the module, or the path the
module records) and prints `module!function file:line` per frame. Profile blocks list one
address per row with its sample count as the row label.

dbghelp: the Windows SDK's (Debuggers\\x64, line numbers from PDBs) when present, else the
system one.
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import os
import re
import sys


class SymbolInfo(ctypes.Structure):
    _fields_ = [
        ("SizeOfStruct", wt.ULONG), ("TypeIndex", wt.ULONG), ("Reserved", ctypes.c_uint64 * 2),
        ("Index", wt.ULONG), ("Size", wt.ULONG), ("ModBase", ctypes.c_uint64), ("Flags", wt.ULONG),
        ("Value", ctypes.c_uint64), ("Address", ctypes.c_uint64), ("Register", wt.ULONG),
        ("Scope", wt.ULONG), ("Tag", wt.ULONG), ("NameLen", wt.ULONG), ("MaxNameLen", wt.ULONG),
        ("Name", ctypes.c_char * 1024),
    ]


class Line64(ctypes.Structure):
    _fields_ = [
        ("SizeOfStruct", wt.DWORD), ("Key", ctypes.c_void_p), ("LineNumber", wt.DWORD),
        ("FileName", ctypes.c_char_p), ("Address", ctypes.c_uint64),
    ]


def load_dbghelp(path):
    candidates = [path] if path else []
    candidates += [
        os.path.expandvars(r"%ProgramFiles(x86)%\Windows Kits\10\Debuggers\x64\dbghelp.dll"),
        "dbghelp.dll",
    ]
    for c in candidates:
        try:
            return ctypes.WinDLL(c)
        except OSError:
            continue
    sys.exit("dbghelp.dll not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--last", type=int, default=0, help="only the last N blocks")
    ap.add_argument("--dbghelp")
    a = ap.parse_args()

    dbg = load_dbghelp(a.dbghelp)
    proc = ctypes.c_void_p(0x5053_5649)  # any unique value: no live process is read
    dbg.SymSetOptions(0x2 | 0x10)  # UNDNAME | LOAD_LINES
    dbg.SymInitializeW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, wt.BOOL]
    if not dbg.SymInitializeW(proc, None, False):
        sys.exit("SymInitialize failed")
    dbg.SymLoadModuleExW.restype = ctypes.c_uint64
    dbg.SymLoadModuleExW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p,
                                     ctypes.c_uint64, wt.DWORD, ctypes.c_void_p, wt.DWORD]
    dbg.SymFromAddr.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
                                ctypes.POINTER(SymbolInfo)]
    dbg.SymGetLineFromAddr64.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(wt.DWORD),
                                         ctypes.POINTER(Line64)]

    text = open(a.log, encoding="utf-8", errors="replace").read()
    blocks = re.findall(r"DIAG-RAW begin.*?DIAG-RAW end", text, re.S)
    if a.last:
        blocks = blocks[-a.last:]
    loaded = {}
    for block in blocks:
        mods = {int(i): (int(b, 16), n.strip()) for i, b, n in re.findall(r"  m(\d+) = (0x[0-9a-f]+) (.*)", block)}
        for base, name in mods.values():
            if (base, name) not in loaded:
                loaded[(base, name)] = dbg.SymLoadModuleExW(proc, None, name, None, base, 0, None, 0)
        print(block.splitlines()[0])
        for line in block.splitlines():
            m = re.match(r"  thread (\S+):(.*)", line)
            if not m:
                continue
            print(f"thread {m.group(1)}:")
            for tok in m.group(2).split():
                mm = re.match(r"m(\d+)\+(0x[0-9a-f]+)", tok)
                if not mm:
                    print(f"    {tok}")
                    continue
                base, name = mods[int(mm.group(1))]
                addr = base + int(mm.group(2), 16)
                si = SymbolInfo(SizeOfStruct=88, MaxNameLen=1000)
                disp = ctypes.c_uint64()
                sym = si.Name.decode(errors="replace") if dbg.SymFromAddr(proc, addr, ctypes.byref(disp), ctypes.byref(si)) else "?"
                ln = Line64(SizeOfStruct=ctypes.sizeof(Line64))
                d32 = wt.DWORD()
                loc = ""
                if dbg.SymGetLineFromAddr64(proc, addr, ctypes.byref(d32), ctypes.byref(ln)) and ln.FileName:
                    loc = f" {ln.FileName.decode(errors='replace')}:{ln.LineNumber}"
                print(f"    {os.path.basename(name)}!{sym}{loc}")
        print()


if __name__ == "__main__":
    main()
