# Results

## Time-stamped results (do not modify)

| File | Content |
|---|---|
| `RISULTATI-v1.0.txt` | Parity of π(x) for 14 values of x, fixed on 2026-11-28. Computed with version 1.0 of the program (development commit `2a9872f5579770ee48dda479bb1d9964683e5c0b`), which is not part of this repository (see Versions in the main README). Parity 1 means π(x) is odd. |
| `RISULTATI-v1.0.sha256.txt` | SHA-256 of `RISULTATI-v1.0.txt`. |
| `RISULTATI-v1.0.txt.ots` | OpenTimestamps receipt of `RISULTATI-v1.0.txt`, stamped on 2026-11-29, unchanged. It contains the same SHA-256 and the pending attestations of three calendars. |
| `RISULTATI-v1.0.txt.upgraded.ots` | The same receipt completed with `ots upgrade` on 2026-12-15: it adds the Bitcoin attestations, blocks 978059 and 978065 (mined on 2026-11-29 at 10:30 and 12:00 UTC). |
| `ORIGINAL-SOURCE.sha256.txt` | SHA-256 of `ORIGINAL-SOURCE.tar`, the source archive of version 1.0 (the 56 files of development commit `2a9872f5579770ee48dda479bb1d9964683e5c0b` that make up version 1.0, written with `git archive`). The archive is not in this repository; it is available from the author on request. |
| `ORIGINAL-SOURCE.tar.ots` | OpenTimestamps receipt of `ORIGINAL-SOURCE.tar`, stamped on 2026-12-15 and completed with `ots upgrade`: attested in Bitcoin block 980319 (merkle root `f079ade8dded0ed2d82a823778d94299696a62c6a07fc73e1fc4689f32b065a3`, 2026-12-15 20:03 UTC); `ots verify` checks it against the archive. |

The first three files keep the names they had when they were stamped (the development notes were in Italian;
*risultati* means *results*). Git is told not to convert their line endings (`.gitattributes`), so a checkout
on any system gives the stamped bytes.

Check:

```sh
cd results
sha256sum -c RISULTATI-v1.0.sha256.txt                              # expected: RISULTATI-v1.0.txt: OK
ots verify -f RISULTATI-v1.0.txt RISULTATI-v1.0.txt.upgraded.ots    # needs a local Bitcoin node
ots --no-bitcoin verify -f RISULTATI-v1.0.txt RISULTATI-v1.0.txt.upgraded.ots   # without one, see below
```

Without a Bitcoin node, the second form prints the Merkle root that each block must have; compare it with any
block explorer, or use the web verifier at opentimestamps.org. The original receipt `RISULTATI-v1.0.txt.ots` can
still be verified: `ots verify` fetches the same attestations from the calendars.

## Run files

`runs/` holds the run files written by version 1.0 of the program for every run behind the table, one JSON
file per run. All machines had an NVIDIA GeForce RTX 4090.

| Folder | Runs | Machine (CPU threads used) | Parameters |
|---|---|---|---|
| `A1/` | campaign A at x: 1e26, 2^92..2^97, 5^40, 5^41, 3^60, 3^61, 10^30 | AMD EPYC 7742 (61) | `--zk 4` (defaults otherwise) |
| `A2/` | campaign A at x: 1e26, 10^31, 10^32 | AMD EPYC 9554 (30) | as A1 |
| `B/` | campaign B at x − r for all 14 values | AMD EPYC 9554 (30), another machine | `--zk 3 --c 2 --L 32768 --batch 16384 --chb 15 --ymax-walk 2^91` |
| `C/` | checks with M mod 2^32 (`--m32`): `m0` at 1e26; `c0`, `c1`, `c2` at 2^96 with the parameters of A, of B, and with the CPU walk for all small d; `c2` at 10^31 | AMD EPYC 7C13 (24) | see the files |
| `V/` | validation runs at 10^27, 10^28, 10^29 (at x only; known values, OEIS A006880), with a fixed cut (file names ending in `-dstar<D>`) and with the dynamic cut; written by version 1.0 (development commit e8eeb3c, which differs from 2a9872f only in service scripts, not in the program) | AMD EPYC 7742 (61), the machine of A1 | `--zk 4` |

The 1e26 runs of A1, A2 and C use a fixed cut (`--dstar 805`) so that their partial sums can be compared with
runs on other machines; 1e26 is a known value (OEIS A006880).

In campaign B the program computes the parity of π(x − r); the parity of π(x) is that value plus the number of
primes in (x − r, x], counted with PARI/GP (`forprime`, each prime proved with `isprime`; script
`tools/shift_check.py`). r is an integer in [10^4, 10^5] drawn from the
SHA-256 of `<seed>:<expression>` with seed 20261124, where `<expression>` is x exactly as it was written on the
command line of campaign A: for 10^26 that was `1e26`, which gives r = 29738 (the spelling `10^26` would give 53465);
for the other values the spelling is the one in the table (`2^92`, `10^30`, ...). `tools/shift_check.py table`
recomputes every r of the table.

### Keys of the run files

The run files were written by version 1.0, whose output keys are Italian. The main ones:

| Key | Meaning |
|---|---|
| `x`, `espressione` | x in decimal and as written on the command line |
| `completo` | true if the run finished |
| `git` | commit of the code (12 hex digits) |
| `sistema` | machine: OS, compiler, CPU, threads, memory, GPU; `fornitore` = rental provider |
| `parametri` | parameters: `z`, `zk` (z = zk·x^(2/7)), `L2` (sieve limit of the Mertens sweep, L2 = c·x^(2/5)), `L_blocco` (terms per GPU block), `batch` (blocks per launch), `chb` (log2 of the sweep segment per thread), `M_bit` (8 or 32: M is kept mod 2^8 or mod 2^32), `dstar` (cut between CPU walk and GPU), `dstar_fisso` (fixed cut, 0 = dynamic), `ymax_walk` |
| `risultato` | `T_mod4` (T(x) mod 4), `T_odd_mod` (T_odd(x) mod 2^`T_odd_bit_validi`), `parita_pi` (parity of π(x)), `errori_blocco` (GPU blocks that failed the end-of-block check and were recomputed on the CPU) |
| `controlli` | in-run checks: share of GPU blocks recomputed on the CPU (`frazione_ricontrollo`) and differences found (`differenze_ricontrollo`); M(10^j) mod 256 against OEIS A084237 (`M10_*`) |
| `catena_radici` | for each k ≥ 2: ⌊x^(1/k)⌋ (`radice`) and the parity of π of it (`parita_pi`) |
| `somme_mod_2^32` | partial sums of T_odd by part of the program (`cammino_A` = CPU walk, `gpu_*` = GPU kernels, `parti_piccole_cpu` = CPU part of the GPU terms, `coda` = tail, `D_odd_U`, `Mprimo_z` = M'(z)), each mod 2^32 but meaningful only mod 2^`M_bit` |
| `gpu`, `cammino_cpu`, `parti_piccole_cpu`, `spazzata`, `tempi` | counters and times (seconds) |

### What was removed

From the run files only the field `comando` was removed (the command line, which held absolute paths of the rented
machines). They were copied with `tools/sanitize_runs.py`, which deletes that one line and leaves every other byte
unchanged; the parameters of each run are in `parametri`.

## Operation counts

`operation_counts/` holds the counts of elementary operations of the CPU algorithm for x = 10^12..10^24 and the
script that fits their slope; see `operation_counts/README.md`.

## Certificates of the counts of primes

`certificates/` proves, without probabilistic tests, the number of primes in each of the 14 intervals (x − r, x]
used by campaign B:

| File | Content |
|---|---|
| `intervals.py` | the check (Python 3.10+, standard library only, about 10 seconds): `python3 intervals.py` |
| `lucas.txt` | one line per prime p in the intervals (and every prime factor above 10^5 that the certificates need): p, a witness g, and all prime factors of p − 1 with multiplicity |
| `parities.csv` | the 14 values: base, exponent, x, parity of π(x), shift r, number of primes in (x − r, x], status |
| `intervals.txt` | the expected output of `intervals.py` |

What `intervals.py` checks:
- every line of `lucas.txt` is a Lucas certificate (complete factorization of p − 1): the product of the listed factors is
  p − 1, each factor is a prime already proved (a prime up to 10^5 from a sieve, or an earlier line), g^(p−1) ≡ 1
  (mod p) and g^((p−1)/q) ≢ 1 (mod p) for every listed prime q. Then p is prime;
- every other integer of each interval is composite: it has a prime factor up to 97, or some a ≤ 32 with
  a^(n−1) ≢ 1 (mod n), which proves that n is composite;
- the number of proved primes in each interval equals the count in `parities.csv`, and the integer k-th roots of x
  and x − r agree as the shift needs (x − r and x have the same ⌊·^(1/k)⌋ for every k, except when x is an exact
  power).
It does not check the parities of π(x) themselves; those come from the program.

The column `status` uses the categories of the main README: `agrees_with_published` (agrees with an exact value
of π(x) in the OEIS or with H. Lifchitz's page), `differs_from_lifchitz_page` (differs from the values listed on
H. Lifchitz's page as of 15 December 2026), `new` (computed twice on different machines; not yet independently
confirmed).

