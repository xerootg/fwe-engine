#!/usr/bin/env python3
"""Inventory of a GLM-5.3-Flash GGUF: metadata, tensor types per role, and the embedded chat template.

Reads only the GGUF headers (gguf-py memory-maps the files; no tensor data is touched).

usage: inventory.py OUT_JSON SHARD [SHARD ...]
  needs the llama.cpp fork's gguf-py on PYTHONPATH.
Writes OUT_JSON with:
  kv        every scalar key and every array of at most 64 entries; longer arrays as {len, head}
  template  tokenizer.chat_template, verbatim
  tensors   [name, ggml type name, shape] for every tensor of every shard
  roles     {role: {type name: count}} where role is the tensor name with the block index removed
"""
import collections
import json
import re
import sys

import gguf


def field_value(field):
    t = field.types[0] if field.types else None
    if t == gguf.GGUFValueType.ARRAY:
        sub = field.types[-1]
        n = len(field.data)
        if sub == gguf.GGUFValueType.STRING:
            vals = [bytes(field.parts[i]).decode("utf-8", "replace") for i in field.data[:64]]
        else:
            vals = [field.parts[i].tolist()[0] for i in field.data[:64]]
        return vals if n <= 64 else {"len": n, "head": vals[:8]}
    if t == gguf.GGUFValueType.STRING:
        return bytes(field.parts[field.data[0]]).decode("utf-8", "replace")
    return field.parts[field.data[0]].tolist()[0]


def main():
    out, shards = sys.argv[1], sys.argv[2:]
    kv, tensors, template = {}, [], None
    for path in shards:
        r = gguf.GGUFReader(path, "r")
        for name, field in r.fields.items():
            if name.startswith("GGUF.") or name.startswith("split."):
                continue
            if name == "tokenizer.chat_template":
                template = field_value(field)
                continue
            kv.setdefault(name, field_value(field))
        for t in r.tensors:
            tensors.append([t.name, t.tensor_type.name, [int(x) for x in t.shape]])
    roles = collections.defaultdict(collections.Counter)
    for name, ty, _ in tensors:
        roles[re.sub(r"^blk\.\d+\.", "blk.N.", name)][ty] += 1
    json.dump({"kv": kv, "template": template, "tensors": tensors,
               "roles": {k: dict(v) for k, v in sorted(roles.items())}},
              open(out, "w"), indent=1, ensure_ascii=False)
    for role, counts in sorted(roles.items()):
        print(f"{role:40s} {dict(counts)}")


if __name__ == "__main__":
    main()
