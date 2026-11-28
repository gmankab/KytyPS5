#!/usr/bin/env python3
"""Reference export for the gold conversion test: reads a capture's gpu-state/ and golden/
through the reference reader module (gold_dump.py, path given as argument) and prints one line
per stored image / pass target with the SHA-256 of its raw texel bytes as that reader decodes
them, plus the metadata the Rust reader must reproduce. Standard library only.

  gold_hashes.py <gold_dump.py> <capture dir>

Lines:
  I <id> <address> <size> <width> <height> <backing format> <subresource count>
  S <id> <sub index> <raw bytes> <sha256>              (status ok only)
  P <pass> <kind> <first_op> <last_op> <target count>
  T <pass> <target index> <raw bytes> <sha256>         (status ok only)
  F <pass> <target index>
"""
import hashlib
import importlib.util
import os
import sys


def main():
    spec = importlib.util.spec_from_file_location("gold_dump", sys.argv[1])
    gd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gd)
    d = sys.argv[2]
    cache = {}

    def digest(path, off):
        key = (path, off)
        if key not in cache:
            raw = gd.read_blob(path, off)
            cache[key] = (len(raw), hashlib.sha256(raw).hexdigest())
        return cache[key]

    sdata = os.path.join(d, "gpu-state", "data.bin")
    for i in gd.load_jsonl(os.path.join(d, "gpu-state", "images.jsonl")):
        if not i["selected"]:
            continue
        k = i["key"]
        print("I", i["id"], int(k["address"], 16), k["size"], k["width"], k["height"],
              i["backing"]["format"], len(i["subresources"]))
        for n, s in enumerate(i["subresources"]):
            if s["status"] == "ok":
                size, h = digest(sdata, s["offset"])
                print("S", i["id"], n, size, h)
    gdir = gd.golden_dir(d)
    pdata = os.path.join(gdir, "data.bin")
    for p in gd.load_jsonl(os.path.join(gdir, "passes.jsonl")):
        print("P", p["pass"], p["kind"], p["first_op"], p["last_op"], len(p["targets"]))
        for n, t in enumerate(p["targets"]):
            if t["status"] == "ok":
                size, h = digest(pdata, t["offset"])
                print("T", p["pass"], n, size, h)
        sys.stdout.flush()
    fin = gd.load_json(os.path.join(gdir, "final.json"))
    if fin:
        print("F", fin["pass"], 0)


if __name__ == "__main__":
    main()
