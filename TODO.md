# TODO

## Prover 3 (`prover3mat_mult.py`)

### Track the sum of `L_B` instead of summing `D_B`

Let S be the sum of the current `L_B`, and S0, S1 the sums of its two halves.

- S = 1 at the start (one-hot columns, and the entries of `w_c` sum to 1)
- S1 = S - S0, so only the first half is ever summed
- sum(D_B) = S1 - S0, so a = (N/2) * (S1 - S0)
- after folding with r: S' = S0 + r * (S1 - S0). This holds in every round.

Updating S is not free, so mix the two approaches. With k nonzeros in `L_B` and
k0 in the first half, the estimated weighted cost per round is:

- summing `D_B` (now): about k
- tracking S: about k0 + 8

- [ ] Track S while k - k0 is more than about 8, then go back to summing `D_B`
      and stop updating S (the last round never needs the update)
- [ ] Only compute `D_B[j]` where `L_B[j]` and `L_B[j + N/2]` are both nonzero
- [ ] Test that H and the round polynomials match the current prover, and compare cost

## Verifier 3 (`verifier_matmult3.py`)

- [ ] Use the structure of A and B (it still runs the general algorithm)
- [ ] Add exact operation-count tests once the counts settle (the PDF asks for them)
