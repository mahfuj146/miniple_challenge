import argparse
import shutil
from pathlib import Path
import numpy as np


def pack_chunk_exact_fit_bfd(
    arr: np.ndarray,
    bos_id: int,
    seq_len: int = 2048,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """
    Pack a 1D uint16 token array into exact `seq_len`-token bins using G=0
    Best-Fit Decreasing on sub-`seq_len` docs, full chunks for long docs,
    and sequential slicing for quarantined fallback tokens.
    Returns (packed_bins_flat, leftover_tail, stats).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n = len(arr)
    if n == 0:
        empty = np.empty(0, dtype=np.uint16)
        return empty, empty, {
            "exact_sub_bins": 0,
            "full_long_bins": 0,
            "fallback_bins": 0,
        }

    bos_pos = np.flatnonzero(arr == bos_id)
    if len(bos_pos) == 0:
        usable = (n // seq_len) * seq_len
        out = arr[:usable].reshape(-1, seq_len).copy()
        rng.shuffle(out, axis=0)
        return out.reshape(-1), arr[usable:].copy(), {
            "exact_sub_bins": 0,
            "full_long_bins": 0,
            "fallback_bins": len(out),
        }

    fallback_parts: list[np.ndarray] = []
    if bos_pos[0] > 0:
        fallback_parts.append(arr[: bos_pos[0]])

    ends = np.append(bos_pos[1:], n)
    starts = bos_pos

    pure_bins: list[np.ndarray] = []
    open_bins: dict[int, list[list[np.ndarray]]] = {}
    short_docs: list[np.ndarray] = []

    full_long_bins = 0
    for s, e in zip(starts, ends):
        doc = arr[s:e]
        d_len = len(doc)
        if d_len >= seq_len:
            n_full = d_len // seq_len
            full_chunks = doc[: n_full * seq_len].reshape(n_full, seq_len)
            for row in full_chunks:
                pure_bins.append(row)
            full_long_bins += n_full
            rem_tail = doc[n_full * seq_len :]
            if len(rem_tail) > 0:
                fallback_parts.append(rem_tail)
        else:
            short_docs.append(doc)

    short_docs.sort(key=len, reverse=True)

    exact_sub_bins = 0
    for doc in short_docs:
        d_len = len(doc)

        if d_len in open_bins and open_bins[d_len]:
            parts = open_bins[d_len].pop()
            if not open_bins[d_len]:
                del open_bins[d_len]
            parts.append(doc)
            packed = np.concatenate(parts)
            pure_bins.append(packed)
            exact_sub_bins += 1
            continue

        best_rem = None
        for rem in sorted(open_bins.keys()):
            if rem >= d_len and open_bins[rem]:
                best_rem = rem
                break

        if best_rem is not None:
            parts = open_bins[best_rem].pop()
            if not open_bins[best_rem]:
                del open_bins[best_rem]
            parts.append(doc)
            open_bins.setdefault(best_rem - d_len, []).append(parts)
        else:
            open_bins.setdefault(seq_len - d_len, []).append([doc])

    for part_lists in open_bins.values():
        for parts in part_lists:
            fallback_parts.extend(parts)

    fallback_bins_list: list[np.ndarray] = []
    if fallback_parts:
        fb_stream = np.concatenate(fallback_parts)
        n_fb = len(fb_stream) // seq_len
        if n_fb > 0:
            fb_rows = fb_stream[: n_fb * seq_len].reshape(n_fb, seq_len)
            for row in fb_rows:
                fallback_bins_list.append(row)
        fb_leftover = fb_stream[n_fb * seq_len :].copy()
    else:
        fb_leftover = np.empty(0, dtype=np.uint16)

    all_bins = pure_bins + fallback_bins_list
    if all_bins:
        stacked = np.stack(all_bins, axis=0)
        rng.shuffle(stacked, axis=0)
        packed_stream = stacked.reshape(-1).astype(np.uint16, copy=False)
    else:
        packed_stream = np.empty(0, dtype=np.uint16)

    return packed_stream, fb_leftover, {
        "exact_sub_bins": exact_sub_bins,
        "full_long_bins": full_long_bins,
        "fallback_bins": len(fallback_bins_list),
    }


def repack_file(
    src_path: Path,
    dst_path: Path,
    bos_id: int,
    seq_len: int,
    chunk_tokens: int,
    seed: int,
) -> None:
    src_bytes = src_path.stat().st_size
    assert src_bytes % 2 == 0, f"Unexpected odd byte size in {src_path}: {src_bytes}"
    total_tokens = src_bytes // 2

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    src_mem = np.memmap(src_path, dtype=np.uint16, mode="r", shape=(total_tokens,))
    totals = {"exact_sub_bins": 0, "full_long_bins": 0, "fallback_bins": 0}

    carry = np.empty(0, dtype=np.uint16)
    written_tokens = 0

    with open(dst_path, "wb") as f_out:
        for start in range(0, total_tokens, chunk_tokens):
            end = min(start + chunk_tokens, total_tokens)
            chunk = np.asarray(src_mem[start:end], dtype=np.uint16)
            combined = np.concatenate([carry, chunk]) if len(carry) > 0 else chunk

            packed, carry, st = pack_chunk_exact_fit_bfd(
                combined, bos_id=bos_id, seq_len=seq_len, rng=rng
            )
            assert len(packed) % seq_len == 0, "Packed chunk is not seq_len-aligned!"
            if len(packed) > 0:
                f_out.write(packed.tobytes())
                written_tokens += len(packed)
            for k, v in st.items():
                totals[k] += v

        # Flush final sub-seq_len remainder once at the very end (preserves +1 label token)
        if len(carry) > 0:
            f_out.write(carry.tobytes())
            written_tokens += len(carry)

    dst_bytes = dst_path.stat().st_size
    assert written_tokens == total_tokens, f"Token mismatch: {written_tokens} != {total_tokens}"
    assert dst_bytes == src_bytes, f"Byte mismatch: {dst_bytes} != {src_bytes}"

    total_bins = totals["exact_sub_bins"] + totals["full_long_bins"] + totals["fallback_bins"]
    pure_bins = totals["exact_sub_bins"] + totals["full_long_bins"]
    pure_pct = (pure_bins / total_bins * 100.0) if total_bins > 0 else 0.0
    fb_pct = (totals["fallback_bins"] / total_bins * 100.0) if total_bins > 0 else 0.0

    print(f"[OK] {src_path.name}")
    print(f"     Bytes : {dst_bytes:,} (exact match | tokens: {written_tokens:,} | tail: {len(carry)})")
    print(
        f"     Bins  : {total_bins:,} total | pure={pure_bins:,} ({pure_pct:.2f}%) "
        f"[exact_sub={totals['exact_sub_bins']:,}, long={totals['full_long_bins']:,}] | "
        f"fallback={totals['fallback_bins']:,} ({fb_pct:.2f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline G=0 Exact-Fit BFD + Quarantined Fallback repacker.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/ultrafineweb_3b"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/ultrafineweb_3b_bfd"))
    parser.add_argument("--bos-id", type=int, default=32759)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--chunk-tokens", type=int, default=50_331_648)  # 24,576 * 2048
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.chunk_tokens % args.seq_len != 0:
        raise ValueError(f"--chunk-tokens ({args.chunk_tokens}) must be a multiple of --seq-len ({args.seq_len}).")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bin_files = sorted(args.input_dir.glob("*.bin"))
    if not bin_files:
        raise FileNotFoundError(f"No .bin files found in {args.input_dir}")

    for idx, src in enumerate(bin_files):
        dst = args.output_dir / src.name
        if src.name == "val_l2.bin":
            shutil.copy2(src, dst)
            print(f"[SKIP] {src.name} copied untouched (frozen validation file)")
            continue
        repack_file(
            src_path=src,
            dst_path=dst,
            bos_id=args.bos_id,
            seq_len=args.seq_len,
            chunk_tokens=args.chunk_tokens,
            seed=args.seed + idx,
        )

    for other in args.input_dir.iterdir():
        if other.is_file() and other.suffix != ".bin":
            shutil.copy2(other, args.output_dir / other.name)

    print("\nDone. All training files repacked with exact byte parity; val_l2.bin and metadata copied untouched.")


if __name__ == "__main__":
    main()