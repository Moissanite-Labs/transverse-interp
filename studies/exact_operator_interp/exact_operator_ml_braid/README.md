# When does a smaller replay error cost a positive pivot?

An exact solve favours less damping as the replay range shrinks. Storage may require more than that optimum. The same distinction occurs when a label remains available somewhere but moves away from the input we need, or when an edit preserves a protected input but gives up the best quadratic continuation.

[Proofs and counterexamples](PROOFS.md) give the hypotheses. The [test plan](PLAN.md) fixes the comparisons. [CERT.json](CERT.json) contains the exact format cells, all seed records and pooled counts. Run from this directory with Python 3.11 or later.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
sha256sum -c SHA256SUMS
python3 -I -B verify_braids.py | cmp - CERT.json
python3 -I -O -B verify_braids.py | cmp - CERT.json
python3 -I -B -W error verify_braids.py | cmp - CERT.json
python3 -I -B test_mutations.py
```

The verifier reads no saved result. It uses integers and fractions and prints a fresh certificate. The mutation driver requires each of 14 substitutions to fail at its specified check in optimised mode. The verifier includes 19 false-claim controls. The arguments are hand proofs. The counts are finite exact checks and synthetic comparisons.

* **Storage.** We test rank inversion, rounding ties and positive definiteness directly across seven binary formats and three integer grids. At the chosen E2M1 threshold, reducing the peak of a single spike costs strict positivity at the new optimum for all 16 signs. For a flat vector eight signs restore positivity and eight leave it lost. These two fixed controls repeat across seeds. Across 20 seeded inputs with four independent entries uniform on the integers 1 through 8, the peak falls 96 times, ties 40 times and rises 184 times over all signs.
* **Decisions.** The allocator covers 125 assignments per seed. The observed inputs are the two outer queries at three times the middle intercept in either direction, plus zero on odd seeds. Requiring all three exposed labels as well costs extra in 3 of 20 cases. Replacing unequal boxes by their largest radius costs extra in 14 cases. All thresholds agree with independent enumeration. In a separate test we sum independent uniform unsigned codes at 2, 3 and 4 bits with shifts (0,0,0), (0,1,1), (0,1,2) or (0,2,2,2). Omitting carries changes 3,337 of 5,760 winner sets, including 153 of 371 top ties. Exact widths change zero.
* **Edits.** A positive scalar pivot uniform from 1 to 5, eight ternary couplings and complement metric nine times the identity give a positive Schur complement. Each seed uses all 1,140 triples of a fixed twenty-word book. Of 22,800 triples, 11,700 contain both zero and positive motion costs. On these, the informed coordinate needs 11,700 reads. Random coordinate order needs 39,459 reads for full identification and 23,889 for the binary distinction alone. Random dense ternary probes spend 19,338 and 16,145 respectively, counting eight reads for a failure. Seven full identifications fail and no binary separations fail. Sequentially finding the first rainbow costs 39,805 coordinate inspections. A dense inner product and a coordinate read need different work. These counts give no timing claim.

The inputs to the composition are the [storage and margin](https://github.com/Moissanite-Labs/siliquant/tree/a9bc5a512c862fa27ce2534385b0768d388b1f9d/studies/exact_operator_quant/wilkinson_caustics), [allocation](https://github.com/Moissanite-Labs/siliquant/tree/a9bc5a512c862fa27ce2534385b0768d388b1f9d/studies/exact_operator_quant/riesz_simplex_snf), [envelope, ternary book and sign](../attention_looped_rl_operators/), [replay](https://github.com/Moissanite-Labs/transverse-interp/pull/26) and [protected edit](https://github.com/Moissanite-Labs/transverse-interp/pull/27) studies. See also [Kurz on short trifferent codes](https://arxiv.org/abs/2310.13563). The verification here checks the supplied book directly without using its optimality.
