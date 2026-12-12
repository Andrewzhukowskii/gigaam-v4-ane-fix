#!/usr/bin/env python3
"""Patch the GigaAM-v4 CoreML encoder so it stops dropping words on Apple Neural Engine (M1).

Input : the encoder .mlpackage of the ilsvls/gigaam-v4-adaptive-coreml build
        (encoder-shared/stage-00.mlpackage).
Output: a patched .mlpackage. Weights are copied byte-for-byte; only the MIL program changes.

Two edits are applied to every function (short / main / medium / long):

  1. "bypass" tail edit. In the tail of the graph, ops named bypass*  =  bypass + c * x
     whose scalar multiplier |c| is below a threshold (default 6.2e-5, the smallest
     normal fp16 number) are removed: the sum is replaced by its first operand and the
     now-dead multiply and constants are deleted. In the shipped build these are three
     adds with c = 1.03e-5, 1.54e-5, 2.32e-5 (fp16 subnormals). Their contribution is
     below the fp16 step of the tensor they are added to.

  2. Depthwise conv without transposes. Each depthwise conv (kernel 5) of the conformer
     conv modules (8 of them per function) is rewritten, with the same weights, as
     pad + 5 slices * per-channel weight + adds + bias, in the [1, T, C] layout, so the
     transposes around it disappear.

Only protobuf-level graph editing is done: no model is loaded into memory or run.
Requires: coremltools, numpy.
"""
import argparse
import json
import os
import shutil
import struct
import sys

import numpy as np
from coremltools.proto import MIL_pb2, Model_pb2

FP16 = MIL_pb2.DataType.Value("FLOAT16")
INT32 = MIL_pb2.DataType.Value("INT32")
STR = MIL_pb2.DataType.Value("STRING")
DW_NAME = "conv_module_depthwise_conv_weight"   # marks the depthwise convs
_cnt = [0]


# ---------------------------------------------------------------- helpers
def uniq(p):
    _cnt[0] += 1
    return f"cure_{p}_{_cnt[0]}"


def tensor_type(dtype, dims):
    vt = MIL_pb2.ValueType()
    vt.tensorType.dataType = dtype
    vt.tensorType.rank = len(dims)
    for d in dims:
        vt.tensorType.dimensions.add().constant.size = d
    return vt


def const_op(name, val, dtype=FP16):
    op = MIL_pb2.Operation()
    op.type = "const"
    arr = np.asarray(val)
    dims = list(arr.shape)
    out = op.outputs.add()
    out.name = name
    out.type.CopyFrom(tensor_type(dtype, dims))
    v = op.attributes["name"]
    v.type.tensorType.dataType = STR
    v.immediateValue.tensor.strings.values.append(name)
    a = op.attributes["val"]
    a.type.CopyFrom(tensor_type(dtype, dims))
    t = a.immediateValue.tensor
    flat = arr.reshape(-1).tolist()
    if dtype == FP16:
        t.bytes.values = np.asarray(flat, np.float16).tobytes()
    elif dtype == INT32:
        t.ints.values.extend([int(x) for x in flat])
    elif dtype == STR:
        t.strings.values.extend([str(x) for x in flat])
    return op


def simple_op(typ, out_name, out_type, **inputs):
    op = MIL_pb2.Operation()
    op.type = typ
    for k, v in inputs.items():
        op.inputs[k].arguments.add().name = v
    o = op.outputs.add()
    o.name = out_name
    o.type.CopyFrom(out_type)
    return op


def read_blob(weights_path, off):
    with open(weights_path, "rb") as f:
        f.seek(off)
        h = f.read(64)
        sent, _dt, size, doff = struct.unpack("<IIQQ", h[:24])
        assert sent == 0xDEADBEEF, "unexpected weight blob header"
        f.seek(doff)
        return np.frombuffer(f.read(size), np.float16).copy()


def argn(op, k):
    if k not in op.inputs:
        return None
    b = op.inputs[k].arguments[0]
    return b.name if b.HasField("name") else None


def const_val(op):
    v = op.attributes["val"]
    if v.HasField("immediateValue"):
        t = v.immediateValue.tensor
        if t.HasField("bytes"):
            return np.frombuffer(t.bytes.values, np.float16).astype(np.float32)
        if t.HasField("floats"):
            return np.array(t.floats.values, np.float32)
    return None


def used_names(ops, blk):
    return {b.name for op in ops for ar in op.inputs.values() for b in ar.arguments
            if b.HasField("name")} | set(blk.outputs)


def set_ops(blk, ops):
    del blk.operations[:]
    for op in ops:
        blk.operations.add().CopyFrom(op)


def block(spec, fn):
    f = spec.mlProgram.functions[fn]
    return f.block_specializations[f.opset]


# ---------------------------------------------------------------- edit 1
def drop_tiny_bypass(blk, thr):
    ops = list(blk.operations)
    byout = {o.name: op for op in ops for o in op.outputs}
    dropped, rename = [], {}
    for op in ops:
        if op.type != "add" or not op.outputs[0].name.startswith("bypass"):
            continue
        xb, y = argn(op, "x"), argn(op, "y")
        m = byout.get(y)
        if m is None or m.type != "mul":
            continue
        cop = byout.get(argn(m, "x"))
        if cop is None or cop.type != "const":
            continue
        c = const_val(cop)
        if c is not None and c.size == 1 and abs(float(c[0])) < thr:
            xb = rename.get(xb, xb)
            rename[op.outputs[0].name] = xb
            dropped.append((op.outputs[0].name, float(c[0])))
    if not rename:
        return dropped
    for op in ops:
        for ar in op.inputs.values():
            for b in ar.arguments:
                if b.HasField("name") and b.name in rename:
                    b.name = rename[b.name]
    keep = [op for op in ops if op.outputs[0].name not in rename]
    # remove muls / consts that became dead
    changed = True
    while changed:
        changed = False
        used = used_names(keep, blk)
        nk = [op for op in keep
              if not (all(o.name not in used for o in op.outputs) and op.type in ("mul", "const"))]
        if len(nk) != len(keep):
            changed = True
        keep = nk
    set_ops(blk, keep)
    return dropped


# ---------------------------------------------------------------- edit 2
def depthwise_no_transpose(blk, weights_path):
    cnt = 0
    while True:
        ops = list(blk.operations)
        byout = {o.name: op for op in ops for o in op.outputs}
        cons = {}
        for op in ops:
            for ar in op.inputs.values():
                for b in ar.arguments:
                    if b.HasField("name"):
                        cons.setdefault(b.name, []).append(op)
        tgt = [op for op in ops if op.type == "conv" and DW_NAME in (argn(op, "weight") or "")]
        if not tgt:
            return cnt
        cv = tgt[0]
        tr1 = byout[argn(cv, "x")]
        y3 = argn(tr1, "x")
        tr2 = cons[cv.outputs[0].name][0]
        assert tr2.type == "transpose", "unexpected graph around depthwise conv"
        y5 = tr2.outputs[0].name
        wop, bop = byout[argn(cv, "weight")], byout[argn(cv, "bias")]
        Wt = read_blob(weights_path, wop.attributes["val"].blobFileValue.offset).reshape(-1, 5)
        Bs = read_blob(weights_path, bop.attributes["val"].blobFileValue.offset)
        ytype = byout[y3].outputs[0].type
        dims = [d.constant.size for d in ytype.tensorType.dimensions]   # [1, T, C]
        T, C = dims[1], dims[2]
        new = []
        pn, pm, pv, yp = uniq("pad"), uniq("padmode"), uniq("padval"), uniq("yp")
        new += [const_op(pn, np.array([0, 0, 2, 2, 0, 0], np.int32), INT32),
                const_op(pm, "constant", STR), const_op(pv, np.float16(0))]
        new.append(simple_op("pad", yp, tensor_type(FP16, [1, T + 4, C]),
                             x=y3, pad=pn, mode=pm, constant_val=pv))
        acc = None
        for k in range(5):
            bn, en, sk, wk, mkn = uniq("b"), uniq("e"), uniq("s"), uniq("w"), uniq("m")
            new += [const_op(bn, np.array([0, k, 0], np.int32), INT32),
                    const_op(en, np.array([1, k + T, C], np.int32), INT32),
                    simple_op("slice_by_index", sk, ytype, x=yp, begin=bn, end=en),
                    const_op(wk, Wt[:, k].astype(np.float16)),
                    simple_op("mul", mkn, ytype, x=sk, y=wk)]
            if acc is None:
                acc = mkn
            else:
                an = uniq("acc")
                new.append(simple_op("add", an, ytype, x=acc, y=mkn))
                acc = an
        bc, fin = uniq("bias"), uniq("dwout")
        new += [const_op(bc, Bs.astype(np.float16)), simple_op("add", fin, ytype, x=acc, y=bc)]
        for op in ops:
            for ar in op.inputs.values():
                for b in ar.arguments:
                    if b.HasField("name") and b.name == y5:
                        b.name = fin
        drop = {id(cv), id(tr2)} | ({id(tr1)} if len(cons[tr1.outputs[0].name]) == 1 else set())
        keep = []
        for op in ops:
            if id(op) in drop:
                if op is cv:
                    keep.extend(new)
                continue
            keep.append(op)
        set_ops(blk, keep)
        cnt += 1


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="source encoder .mlpackage (ilsvls build, encoder-shared/stage-00.mlpackage)")
    ap.add_argument("--dst", required=True, help="output .mlpackage (must not exist)")
    ap.add_argument("--functions", nargs="+", default=["short", "main", "medium", "long"],
                    help="functions to keep; the first one becomes the default function (default: %(default)s)")
    ap.add_argument("--threshold", type=float, default=6.2e-5,
                    help="drop bypass terms with |multiplier| below this (default: %(default)s)")
    ap.add_argument("--compile", action="store_true",
                    help="also compile to <dst without .mlpackage>.mlmodelc (slow; needs macOS)")
    a = ap.parse_args()

    base = os.path.join(a.src, "Data", "com.apple.CoreML")
    wsrc = os.path.join(base, "weights", "weight.bin")
    if os.path.exists(a.dst):
        sys.exit(f"error: {a.dst} already exists")

    spec = Model_pb2.Model()
    with open(os.path.join(base, "model.mlmodel"), "rb") as f:
        spec.ParseFromString(f.read())
    missing = [fn for fn in a.functions if fn not in spec.mlProgram.functions]
    if missing:
        sys.exit(f"error: functions not in source model: {missing}")
    for k in list(spec.mlProgram.functions.keys()):
        if k not in a.functions:
            del spec.mlProgram.functions[k]
    keep = [f for f in spec.description.functions if f.name in a.functions]
    del spec.description.functions[:]
    for f in keep:
        spec.description.functions.add().CopyFrom(f)
    spec.description.defaultFunctionName = a.functions[0]

    report = {}
    for fn in a.functions:
        blk = block(spec, fn)
        dropped = drop_tiny_bypass(blk, a.threshold)
        n = depthwise_no_transpose(blk, wsrc)
        report[fn] = {"dropped_bypass": dropped, "conv_no_transpose": n}

    d = os.path.join(a.dst, "Data", "com.apple.CoreML")
    os.makedirs(os.path.join(d, "weights"))
    with open(os.path.join(d, "model.mlmodel"), "wb") as f:
        f.write(spec.SerializeToString())
    shutil.copyfile(wsrc, os.path.join(d, "weights", "weight.bin"))
    shutil.copyfile(os.path.join(a.src, "Manifest.json"), os.path.join(a.dst, "Manifest.json"))

    print("Patch report")
    for fn, r in report.items():
        terms = ", ".join(f"{n} (c={c:.3g})" for n, c in r["dropped_bypass"]) or "none"
        print(f"  {fn}: removed {len(r['dropped_bypass'])} bypass term(s): {terms}; "
              f"rewrote {r['conv_no_transpose']} depthwise conv(s)")
    print(f"written: {a.dst}")

    if a.compile:
        import coremltools as ct
        out = os.path.splitext(a.dst)[0] + ".mlmodelc"
        if os.path.exists(out):
            shutil.rmtree(out)
        shutil.move(ct.utils.compile_model(a.dst), out)
        print(f"compiled: {out}")


if __name__ == "__main__":
    main()
