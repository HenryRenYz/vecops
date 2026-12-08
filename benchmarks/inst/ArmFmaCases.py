# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Generate the register-only kernels and case list for ArmFmaMeasure.c."""

from dataclasses import dataclass
from pathlib import Path
import sys


UNROLL = 128
CHAINS = (1, 2, 4, 8, 16)
FP_BITS = {
    "fp16": ("h", 0x3C00, 0x3000),
    "bf16": ("h", 0x3F80, 0x3E00),
    "fp32": ("s", 0x3F800000, 0x3E000000),
    "fp64": ("d", 0x3FF0000000000000, 0x3FC0000000000000),
}
WIDTH = {"b": 8, "h": 16, "s": 32, "d": 64}


@dataclass(frozen=True)
class Case:
    mode: str
    dtype: str
    form: str
    instruction: str
    dst: str
    src: str
    fp_src: str = ""
    fp_dst: str = ""


def cases():
    for dtype, (lane, _, _) in FP_BITS.items():
        if dtype == "bf16":
            continue
        for mode in ("neon64", "neon128"):
            bits = int(mode[4:])
            lanes = bits // WIDTH[lane]
            if lanes < 2:
                continue
            shape = f"{lanes}{lane}"
            for op in ("fmla", "fmls"):
                yield Case(mode, dtype, "vector", f"{op} v{{d}}.{shape}, v0.{shape}, v{{s}}.{shape}",
                           lane, lane, dtype, dtype)
                yield Case(mode, dtype, "indexed", f"{op} v{{d}}.{shape}, v0.{shape}, v{{s}}.{lane}[1]",
                           lane, lane, dtype, dtype)
            for rotation in (0, 90, 180, 270):
                yield Case(mode, dtype, f"rotation{rotation}",
                           f"fcmla v{{d}}.{shape}, v0.{shape}, v{{s}}.{shape}, #{rotation}",
                           lane, lane, dtype, dtype)
                if shape in ("4h", "8h", "4s"):
                    index = 0 if shape == "4h" else 1
                    yield Case(mode, dtype, f"indexed_rot{rotation}",
                               f"fcmla v{{d}}.{shape}, v0.{shape}, v{{s}}.{lane}[{index}], #{rotation}",
                               lane, lane, dtype, dtype)
        for op in ("fmla", "fmls", "fnmla", "fnmls", "fmad", "fmsb", "fnmad", "fnmsb"):
            yield Case("sve", dtype, "p0/m", f"{op} z{{d}}.{lane}, p0/m, z0.{lane}, z{{s}}.{lane}",
                       lane, lane, dtype, dtype)
        for op in ("fmla", "fmls"):
            yield Case("sve", dtype, "indexed", f"{op} z{{d}}.{lane}, z0.{lane}, z{{s}}.{lane}[1]",
                       lane, lane, dtype, dtype)
        for rotation in (0, 90, 180, 270):
            yield Case("sve", dtype, f"p0/m_rot{rotation}",
                       f"fcmla z{{d}}.{lane}, p0/m, z0.{lane}, z{{s}}.{lane}, #{rotation}",
                       lane, lane, dtype, dtype)
            if lane != "d":
                yield Case("sve", dtype, f"indexed_rot{rotation}",
                           f"fcmla z{{d}}.{lane}, z0.{lane}, z{{s}}.{lane}[1], #{rotation}",
                           lane, lane, dtype, dtype)

    for op in ("fmlal", "fmlsl", "fmlal2", "fmlsl2", "bfmlalb", "bfmlalt", "bfdot"):
        bf16 = op.startswith("bf")
        dst = "2s" if op in ("fmlal", "fmlsl", "fmlal2", "fmlsl2") else "4s"
        src = "2h" if dst == "2s" else "8h"
        for form, second in (("vector", f"v{{s}}.{src}"), ("indexed", "v{s}.2h[1]" if op == "bfdot" else "v{s}.h[1]")):
            yield Case("neon64" if dst == "2s" else "neon128", "bf16->fp32" if bf16 else "fp16->fp32",
                       form, f"{op} v{{d}}.{dst}, v0.{src}, {second}", "s", "h",
                       "bf16" if bf16 else "fp16", "fp32")
            if not bf16:
                yield Case("neon128", "fp16->fp32", form,
                           f"{op} v{{d}}.4s, v0.4h, {second.replace('.2h', '.4h')}",
                           "s", "h", "fp16", "fp32")

    for op in ("fmlalb", "fmlalt", "fmlslb", "fmlslt", "bfmlalb", "bfmlalt", "bfdot"):
        bf16 = op.startswith("bf")
        for form, index in (("vector", ""), ("indexed", "[1]")):
            yield Case("sve", "bf16->fp32" if bf16 else "fp16->fp32", form,
                       f"{op} z{{d}}.s, z0.h, z{{s}}.h{index}", "s", "h",
                       "bf16" if bf16 else "fp16", "fp32")

    for lane in WIDTH:
        dtype = f"i/u{WIDTH[lane]}"
        for op in ("mla", "mls", "mad", "msb"):
            yield Case("sve", dtype, "p0/m", f"{op} z{{d}}.{lane}, p0/m, z0.{lane}, z{{s}}.{lane}",
                       lane, lane)
        if lane != "b":
            for op in ("mla", "mls"):
                yield Case("sve", dtype, "indexed", f"{op} z{{d}}.{lane}, z0.{lane}, z{{s}}.{lane}[1]",
                           lane, lane)
        for bits in (64, 128):
            lanes = bits // WIDTH[lane]
            if lane == "d":
                continue
            for op in ("mla", "mls"):
                yield Case(f"neon{bits}", dtype, "vector",
                           f"{op} v{{d}}.{lanes}{lane}, v0.{lanes}{lane}, v{{s}}.{lanes}{lane}", lane, lane)
                if lane != "b":
                    yield Case(f"neon{bits}", dtype, "indexed",
                               f"{op} v{{d}}.{lanes}{lane}, v0.{lanes}{lane}, v{{s}}.{lane}[1]", lane, lane)

    for src, dst in zip("bhs", "hsd"):
        for prefix, dtype in (("s", "i"), ("u", "u"), ("sqd", "i")):
            if prefix == "sqd" and src == "b":
                continue
            dtype = f"{dtype}{WIDTH[src]}->{WIDTH[dst]}"
            for stem in ("mlal", "mlsl"):
                for part in ("b", "t"):
                    op = prefix + stem + part
                    yield Case("sve", dtype, "vector", f"{op} z{{d}}.{dst}, z0.{src}, z{{s}}.{src}", dst, src)
                    if src != "b":
                        yield Case("sve", dtype, "indexed",
                                   f"{op} z{{d}}.{dst}, z0.{src}, z{{s}}.{src}[1]", dst, src)
                for part, bits in (("", 64), ("2", 128)):
                    op = prefix + stem + part
                    shape = f"{bits // WIDTH[src]}{src}"
                    dest = f"{128 // WIDTH[dst]}{dst}"
                    yield Case("neon128", dtype, "vector", f"{op} v{{d}}.{dest}, v0.{shape}, v{{s}}.{shape}", dst, src)
                    if src != "b":
                        yield Case("neon128", dtype, "indexed",
                                   f"{op} v{{d}}.{dest}, v0.{shape}, v{{s}}.{src}[1]", dst, src)

    for op, dtype in (("sdot", "i8->i32"), ("udot", "u8->u32"), ("usdot", "u8*i8->i32"),
                      ("sudot", "i8*u8->i32")):
        for mode in ("neon128", "sve"):
            for form in ("vector", "indexed"):
                if op == "sudot" and form == "vector":
                    continue
                if mode == "sve":
                    index = "[1]" if form == "indexed" else ""
                    instruction = f"{op} z{{d}}.s, z0.b, z{{s}}.b{index}"
                else:
                    tail = "v{s}.4b[1]" if form == "indexed" else "v{s}.16b"
                    instruction = f"{op} v{{d}}.4s, v0.16b, {tail}"
                yield Case(mode, dtype, form, instruction, "s", "b")
    for op, dtype in (("sdot", "i16->i64"), ("udot", "u16->u64")):
        for form, index in (("vector", ""), ("indexed", "[1]")):
            yield Case("sve", dtype, form, f"{op} z{{d}}.d, z0.h, z{{s}}.h{index}", "d", "h")

    for lane in WIDTH:
        dtype = f"i{WIDTH[lane]}"
        for rotation in (0, 90, 180, 270):
            yield Case("sve", dtype, f"rotation{rotation}",
                       f"cmla z{{d}}.{lane}, z0.{lane}, z{{s}}.{lane}, #{rotation}", lane, lane)
            if lane in ("h", "s"):
                yield Case("sve", dtype, f"indexed_rot{rotation}",
                           f"cmla z{{d}}.{lane}, z0.{lane}, z{{s}}.{lane}[1], #{rotation}", lane, lane)
        for op in ("sqrdmlah", "sqrdmlsh"):
            yield Case("sve", dtype, "vector", f"{op} z{{d}}.{lane}, z0.{lane}, z{{s}}.{lane}", lane, lane)
            if lane != "b":
                yield Case("sve", dtype, "indexed", f"{op} z{{d}}.{lane}, z0.{lane}, z{{s}}.{lane}[1]", lane, lane)
            if lane in ("h", "s"):
                for bits in (64, 128):
                    shape = f"{bits // WIDTH[lane]}{lane}"
                    for form, second in (("vector", f"v{{s}}.{shape}"), ("indexed", f"v{{s}}.{lane}[1]")):
                        yield Case(f"neon{bits}", dtype, form,
                                   f"{op} v{{d}}.{shape}, v0.{shape}, {second}", lane, lane)


def broadcast(reg, lane, value, mode):
    bits = WIDTH[lane]
    value &= (1 << bits) - 1
    lines = [f"  movz x9, #{value & 0xFFFF}"]
    for shift in range(16, bits, 16):
        piece = (value >> shift) & 0xFFFF
        if piece:
            lines.append(f"  movk x9, #{piece}, lsl #{shift}")
    gpr = "x9" if lane == "d" else "w9"
    dest = f"v{reg}.{128 // bits}{lane}" if mode.startswith("neon") else f"z{reg}.{lane}"
    return [*lines, f"  dup {dest}, {gpr}"]


def kernel(case, symbol, chains):
    registers = range(16, 16 + chains)
    if case.mode == "calibration":
        registers = (*range(1, 9), *range(10, 18))[:chains]
    yield f".global {symbol}"
    yield f".type {symbol}, %function"
    yield f"{symbol}:"
    if case.mode == "streaming":
        yield "  smstart sm"
    if case.mode == "calibration":
        for reg in registers:
            yield f"  mov x{reg}, #1"
    elif case.mode != "control":
        if not case.mode.startswith("neon"):
            yield "  ptrue p0.b"
        if case.fp_src:
            _, one, increment = FP_BITS[case.fp_src]
            _, initial, _ = FP_BITS[case.fp_dst]
            opposite = increment | 1 << (WIDTH[case.src] - 1)
            # 1 +/- 1/8 keeps floating-point inputs and results normal.
            source_values = (one, increment, opposite)
            if case.instruction.startswith(("fnmla ", "fnmls ", "fmsb ", "fnmad ")):
                # These recurrences negate the accumulator, so keep the addend fixed.
                source_values = (one, increment, increment)
        else:
            initial = 1
            source_values = (1, 1, -1)
            if case.dtype.startswith("u") or case.instruction.startswith("sudot "):
                source_values = (1, 1, 1)
            if case.instruction.startswith("sqrdml"):
                quarter = 1 << (WIDTH[case.src] - 3)
                source_values = (quarter, quarter, -quarter)
        for reg, value in enumerate(source_values):
            yield from broadcast(reg, case.src, value, case.mode)
        for reg in registers:
            yield from broadcast(reg, case.dst, initial, case.mode)
    yield "  .p2align 6"
    yield "1:"
    for i in range(UNROLL if case.mode != "control" else 0):
        yield "  " + case.instruction.format(d=registers[i % chains], s=1 + i // chains % 2)
    yield "  subs x0, x0, #1"
    yield "  b.ne 1b"
    if case.mode == "streaming":
        yield "  smstop sm"
    yield "  ret"
    yield f".size {symbol}, .-{symbol}"


def generate(output):
    all_cases = list(cases())
    all_cases += [Case(**{**vars(case), "mode": "streaming"}) for case in all_cases if case.mode == "sve"]
    all_cases.insert(0, Case("control", "-", "empty", "", "d", "d"))
    all_cases.insert(1, Case("calibration", "i64", "dependent_add", "add x{d}, x{d}, #1", "d", "d"))
    with (output / "arm-fma.S").open("w") as asm, (output / "arm-fma.inc").open("w") as inc:
        print(".text", file=asm)
        print(f"#define FMA_UNROLL {UNROLL}", file=inc)
        print(f"#define FMA_CHAIN_COUNT {len(CHAINS)}", file=inc)
        print("static const int chain_counts[] = {" + ", ".join(map(str, CHAINS)) + "};", file=inc)
        rows = []
        for index, case in enumerate(all_cases):
            symbols = []
            for chains in CHAINS:
                symbol = f"arm_fma_{index}_{chains}"
                print(*kernel(case, symbol, chains), sep="\n", file=asm)
                print(f"extern void {symbol}(uint64_t);", file=inc)
                symbols.append(symbol)
            op = case.instruction.split()[0] if case.instruction else "empty"
            instruction = case.instruction.format(d=16, s=1)
            rows.append(f'  {{"{case.mode}", "{case.dtype}", "{op}", "{case.form}", "{instruction}", '
                        "{" + ", ".join(symbols) + "}},")
        print('.section .note.GNU-stack,"",%progbits', file=asm)
        print("static const struct fma_case cases[] = {", *rows, "};", sep="\n", file=inc)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
