# Which parts of an edit survive storage and reuse?

Give me three ternary keys and all their pairwise inner products. Can I tell whether one coordinate separates all three? [Two triples with the same Gram matrix](attention_looped_rl_operators/PROOFS.md) give opposite answers. If the keys are possible edits, I might only need to distinguish the ones that cost me something to protect. The [braid calculation](exact_operator_ml_braid/) counts the reads for each question and gives an example where I can dispense with the read altogether.

Now suppose I have protected the input exactly. If I round each adapter and add, do I get the same action on that input as when I add and round once? [Two pairs of edits](weight_edit_commutator/) reverse which order retains the small coefficients. Reusing the result in a loop makes the locations of those errors matter again.

| Study | Verifier and controls | Related work under review |
|---|---|---|
| [Attention scores, ternary keys and finite controllers](attention_looped_rl_operators/) | [Strict activity, separation and reset words](attention_looped_rl_operators/verify_bounds.py) · [mutations](attention_looped_rl_operators/test_mutants.py) | [Protected subspaces and policy advantage #27](https://github.com/Moissanite-Labs/transverse-interp/pull/27) · [`exact_stability` #29](https://github.com/Moissanite-Labs/transverse-interp/pull/29) |
| [Exact operator braid](exact_operator_ml_braid/) | [Replay, pivots and protected edits](exact_operator_ml_braid/verify_braids.py) · [mutations](exact_operator_ml_braid/test_mutations.py) | [Schur damping #26](https://github.com/Moissanite-Labs/transverse-interp/pull/26) · [Subspace shielding #27](https://github.com/Moissanite-Labs/transverse-interp/pull/27) |
| [Post-NeurIPS 2026 operator audits](post_neurips26_audits/) | [Loop survival, rotation and bit allocation](post_neurips26_audits/verify.py) · [negative controls](post_neurips26_audits/attack.py) · [tables](post_neurips26_audits/report.py) | [Tied loop errors #28](https://github.com/Moissanite-Labs/transverse-interp/pull/28) · [`exact_stability` #29](https://github.com/Moissanite-Labs/transverse-interp/pull/29) |
| [Weight edits and the quantisation commutator](weight_edit_commutator/) | [Direct products](weight_edit_commutator/verify.py) · [closed forms](weight_edit_commutator/oracle.py) · [paired fits](weight_edit_commutator/ablation.py) | [Looped language models #28](https://github.com/Moissanite-Labs/transverse-interp/pull/28) · [`adapter_commutator` #30](https://github.com/Moissanite-Labs/transverse-interp/pull/30) |

## Replay

Run `sha256sum -c SHA256SUMS` inside each folder. The [score verifier](attention_looped_rl_operators/README.md) regenerates its certificate in place. The [braid](exact_operator_ml_braid/README.md) and [operator audits](post_neurips26_audits/README.md) print theirs for comparison. For the adapters run `bash replay.sh`. Each study uses the Python standard library and runs independently of the related packages.

The rational witnesses settle the stated finite comparisons. The proofs are by hand and the ablations use synthetic data. A reset time for a finite controller gives us no forgetting horizon for continuous attention.

The four studies retain their [Apache 2.0 licence](LICENSE).
