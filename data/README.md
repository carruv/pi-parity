# Reference data

| File | Content | Source |
|---|---|---|
| `oeis/b006880.txt` | π(10^n) | OEIS A006880 (b-file) |
| `oeis/b007053.txt` | π(2^n) | OEIS A007053 (b-file) |
| `oeis/b084237.txt` | M(10^n), Mertens function | OEIS A084237 (b-file synthesized from the sequence entry) |
| `T_powers_of_10.csv` | T(10^k) = Σ_{n ≤ 10^k} 2^ω(n) for k = 1..24, T mod 4, parity of π(10^k) | computed with the exact CPU algorithm (`src/core/grouped_s.hpp`, `T_exact`); the parities agree with OEIS A006880 |

The OEIS data are from The On-Line Encyclopedia of Integer Sequences (https://oeis.org), published under the
Creative Commons Attribution-ShareAlike 4.0 license (CC BY-SA 4.0).
