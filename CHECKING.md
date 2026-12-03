# Re-checking
* Lean: Lean 4.36.0 + Mathlib commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`; `lake env lean lean/ANTIGRAVITY_AD2_2_FusedAdjointCommutingLayer.lean`; the `#print axioms` lines list only `propext, Classical.choice, Quot.sound`.
* Numerics: see README "Re-running". Needs an NVIDIA GPU, torch + triton, and PennyLane 0.45.1 with `pennylane-lightning-gpu` 0.45.0 for the references.
