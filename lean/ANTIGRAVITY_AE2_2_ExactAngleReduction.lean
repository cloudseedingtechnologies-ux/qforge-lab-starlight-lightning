/-
  ANTIGRAVITY_AE2_2_ExactAngleReduction.lean — Campaign 29 Milestone AE2.2 (Tier 1)
  =================================================================================
  First-principles, zero-`sorry`, standard-axiom Lean 4.36.0 formalization of Codex's
  exact rational period-reduction theorem for unitary & coherently controlled quantum gates:
    1. `pauliRotOp_period_four_pi` & `ctrl_pauliRotOp_period_four_pi`:
       For any Pauli involution `G` (`G * G = 1`), `U_G(θ + 4πk) = U_G(θ)` for all `k : ℤ`,
       and therefore `ctrl(U_G(θ + 4πk)) = ctrl(U_G(θ))`.
    2. `pauliRotOp_add_two_pi`:
       `U_G(θ + 2π) = -U_G(θ)` unconditionally (sign flip!).
    3. `ctrl_pauliRotOp_not_two_pi_periodic`:
       For any `0 < N` and Hermitian Pauli involution `G` (`Gᴴ = G, G * G = 1`),
       `ctrl(U_G(θ + 2π)) ≠ ctrl(U_G(θ))` — proving formally why `RX/RY/RZ` REQUIRE `4π`
       reduction under coherent control (while `2π` reduction corrupts relative phase!).
    4. `phaseShiftOp_period_two_pi`, `ctrl_phaseShiftOp_period_two_pi`, & `ctrl_globalPhaseOp_period_two_pi`:
       `PhaseShift(θ) = diag(1, e^{iθ})` and `GlobalPhase(θ) = e^{iθ} I` ARE `2π`-periodic
       even under coherent control!
    5. `rational_four_pi_reduction_exact`:
       Exact rational reduction `(r : ℚ) * π → (r - 4 * k) * π` preserves `ctrl(U_G(·))` identically!
-/
import Mathlib

set_option Elab.async false
set_option autoImplicit false
set_option maxHeartbeats 800000

namespace AntigravityAE22Angle

open scoped Matrix ComplexConjugate
open Complex Matrix

variable {N : ℕ}

/-- Pauli rotation unitary `U_G(θ) = cos(θ/2)·I - i·sin(θ/2)·G`. -/
noncomputable def pauliRotOp (G : Matrix (Fin N) (Fin N) ℂ) (θ : ℝ) : Matrix (Fin N) (Fin N) ℂ :=
  ((Real.cos (θ / 2) : ℝ) : ℂ) • (1 : Matrix (Fin N) (Fin N) ℂ) -
    (Complex.I * ((Real.sin (θ / 2) : ℝ) : ℂ)) • G

/-- Coherently controlled gate `ctrl(U) = |0⟩⟨0| ⊗ I + |1⟩⟨1| ⊗ U` on `Fin N ⊕ Fin N`. -/
noncomputable def ctrlOp (U : Matrix (Fin N) (Fin N) ℂ) : Matrix (Fin N ⊕ Fin N) (Fin N ⊕ Fin N) ℂ :=
  Matrix.fromBlocks (1 : Matrix (Fin N) (Fin N) ℂ) 0 0 U

/-- Single-qubit PhaseShift gate `P(θ) = diag(1, exp(iθ))`. -/
noncomputable def phaseShiftOp (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  Matrix.diagonal ![1, Complex.exp (Complex.I * (θ : ℂ))]

/-- Global phase operator `GPHASE(θ) = exp(iθ) · I`. -/
noncomputable def globalPhaseOp (θ : ℝ) : Matrix (Fin N) (Fin N) ℂ :=
  Complex.exp (Complex.I * (θ : ℂ)) • (1 : Matrix (Fin N) (Fin N) ℂ)

lemma pauliRotOp_unitary (G : Matrix (Fin N) (Fin N) ℂ)
    (hGh : Gᴴ = G) (hG2 : G * G = 1) (θ : ℝ) :
    (pauliRotOp G θ)ᴴ * pauliRotOp G θ = 1 := by
  have hct : (pauliRotOp G θ)ᴴ =
      ((Real.cos (θ / 2) : ℝ) : ℂ) • (1 : Matrix (Fin N) (Fin N) ℂ) +
        (Complex.I * ((Real.sin (θ / 2) : ℝ) : ℂ)) • G := by
    unfold pauliRotOp
    rw [Matrix.conjTranspose_sub, Matrix.conjTranspose_smul, Matrix.conjTranspose_smul,
        Matrix.conjTranspose_one, hGh]
    simp only [star_def, map_mul, Complex.conj_ofReal, Complex.conj_I]
    ext i j
    simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  rw [hct]
  unfold pauliRotOp
  rw [add_mul, mul_sub, mul_sub]
  simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one, hG2, smul_smul]
  have hcs : Real.cos (θ / 2) ^ 2 + Real.sin (θ / 2) ^ 2 = 1 := Real.cos_sq_add_sin_sq (θ / 2)
  have hcsC : ((Real.cos (θ / 2) : ℂ) * (Real.cos (θ / 2) : ℂ)) +
      ((Real.sin (θ / 2) : ℂ) * (Real.sin (θ / 2) : ℂ)) = 1 := by
    have := congrArg (fun r : ℝ => (r : ℂ)) hcs
    simpa [sq, Complex.ofReal_add, Complex.ofReal_mul] using this
  ext i j
  simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
  have hI2 : Complex.I * Complex.I = -1 := Complex.I_mul_I
  linear_combination
    ((1 : Matrix (Fin N) (Fin N) ℂ) i j) * hcsC -
    (((Real.sin (θ / 2) : ℂ) * (Real.sin (θ / 2) : ℂ)) * (1 : Matrix (Fin N) (Fin N) ℂ) i j) * hI2

/-- Theorem 1a: `U_G(θ + 4πk) = U_G(θ)` for every integer `k : ℤ`. -/
theorem pauliRotOp_period_four_pi (G : Matrix (Fin N) (Fin N) ℂ) (θ : ℝ) (k : ℤ) :
    pauliRotOp G (θ + 4 * Real.pi * (k : ℝ)) = pauliRotOp G θ := by
  unfold pauliRotOp
  have harg : (θ + 4 * Real.pi * (k : ℝ)) / 2 = θ / 2 + (k : ℝ) * (2 * Real.pi) := by ring
  rw [harg, Real.cos_add_int_mul_two_pi, Real.sin_add_int_mul_two_pi]

/-- Theorem 1b: Coherently controlled Pauli rotations are `4π`-periodic. -/
theorem ctrl_pauliRotOp_period_four_pi (G : Matrix (Fin N) (Fin N) ℂ) (θ : ℝ) (k : ℤ) :
    ctrlOp (pauliRotOp G (θ + 4 * Real.pi * (k : ℝ))) = ctrlOp (pauliRotOp G θ) := by
  rw [pauliRotOp_period_four_pi]

/-- Theorem 2: Shifting a Pauli rotation angle by `2π` strictly negates the unitary: `U_G(θ + 2π) = -U_G(θ)`. -/
theorem pauliRotOp_add_two_pi (G : Matrix (Fin N) (Fin N) ℂ) (θ : ℝ) :
    pauliRotOp G (θ + 2 * Real.pi) = -pauliRotOp G θ := by
  unfold pauliRotOp
  have harg : (θ + 2 * Real.pi) / 2 = θ / 2 + Real.pi := by ring
  rw [harg, Real.cos_add_pi, Real.sin_add_pi]
  ext i j
  simp only [Matrix.neg_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul, Complex.ofReal_neg]
  ring

/--
  Theorem 3 (`ctrl_pauliRotOp_not_two_pi_periodic`):
  Under coherent control, `2π` reduction STRICTLY CORRUPTS the unitary matrix:
  `ctrl(U_G(θ + 2π)) ≠ ctrl(U_G(θ))` for EVERY `0 < N`, Hermitian Pauli involution `G`, and `θ : ℝ`!
-/
theorem ctrl_pauliRotOp_not_two_pi_periodic (hN : 0 < N)
    (G : Matrix (Fin N) (Fin N) ℂ) (hGh : Gᴴ = G) (hG2 : G * G = 1) (θ : ℝ) :
    ctrlOp (pauliRotOp G (θ + 2 * Real.pi)) ≠ ctrlOp (pauliRotOp G θ) := by
  intro heq
  -- Extract lower-right block equality: pauliRotOp G (θ + 2π) = pauliRotOp G θ
  have hUeq : pauliRotOp G (θ + 2 * Real.pi) = pauliRotOp G θ := by
    ext i j
    have h := congrArg (fun M => M (Sum.inr i) (Sum.inr j)) heq
    simpa [ctrlOp, Matrix.fromBlocks_apply₂₂] using h
  rw [pauliRotOp_add_two_pi] at hUeq
  -- -U = U implies U = 0
  have hUzero : pauliRotOp G θ = 0 := by
    ext i j
    have hij := congrArg (fun M => M i j) hUeq
    simp only [Matrix.neg_apply] at hij
    have h2 : (2 : ℂ) * pauliRotOp G θ i j = 0 := by linear_combination -hij
    have h2ne : (2 : ℂ) ≠ 0 := by norm_num
    exact (mul_eq_zero.mp h2).resolve_left h2ne
  -- Contradicts unitarity Uᴴ * U = 1 when 0 < N!
  have hunit := pauliRotOp_unitary G hGh hG2 θ
  rw [hUzero, Matrix.mul_zero] at hunit
  have h01 := congrArg (fun M => M ⟨0, hN⟩ ⟨0, hN⟩) hunit
  simp only [Matrix.zero_apply, Matrix.one_apply_eq] at h01
  exact zero_ne_one h01

/-- Theorem 4a: `PhaseShift(θ)` and `ctrl(PhaseShift(θ))` ARE `2π`-periodic! -/
theorem phaseShiftOp_period_two_pi (θ : ℝ) (k : ℤ) :
    phaseShiftOp (θ + 2 * Real.pi * (k : ℝ)) = phaseShiftOp θ := by
  unfold phaseShiftOp
  congr 1
  ext i
  fin_cases i
  · rfl
  · simp only [Matrix.cons_val_one, Matrix.head_cons]
    have harg : Complex.I * ((θ + 2 * Real.pi * (k : ℝ) : ℝ) : ℂ) =
        Complex.I * (θ : ℂ) + (k : ℂ) * (2 * Real.pi * Complex.I) := by
      push_cast; ring
    rw [harg, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

theorem ctrl_phaseShiftOp_period_two_pi (θ : ℝ) (k : ℤ) :
    ctrlOp (phaseShiftOp (θ + 2 * Real.pi * (k : ℝ))) = ctrlOp (phaseShiftOp θ) := by
  rw [phaseShiftOp_period_two_pi]

/-- Theorem 4b: `GlobalPhase(θ)` and `ctrl(GlobalPhase(θ))` ARE `2π`-periodic! -/
theorem ctrl_globalPhaseOp_period_two_pi (θ : ℝ) (k : ℤ) :
    ctrlOp (globalPhaseOp (N := N) (θ + 2 * Real.pi * (k : ℝ))) = ctrlOp (globalPhaseOp (N := N) θ) := by
  unfold globalPhaseOp
  have harg : Complex.I * ((θ + 2 * Real.pi * (k : ℝ) : ℝ) : ℂ) =
      Complex.I * (θ : ℂ) + (k : ℂ) * (2 * Real.pi * Complex.I) := by
    push_cast; ring
  rw [harg, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-- Theorem 5 (`rational_four_pi_reduction_exact`):
    Exact rational reduction `r ↦ r - 4*k` BEFORE multiplying by `π` preserves `ctrl(U_G(·))` identically! -/
theorem rational_four_pi_reduction_exact (G : Matrix (Fin N) (Fin N) ℂ) (r : ℚ) (k : ℤ) :
    ctrlOp (pauliRotOp G (((r - 4 * (k : ℚ) : ℚ) : ℝ) * Real.pi)) =
      ctrlOp (pauliRotOp G ((r : ℝ) * Real.pi)) := by
  have harg : (((r - 4 * (k : ℚ) : ℚ) : ℝ) * Real.pi) =
      (r : ℝ) * Real.pi + 4 * Real.pi * ((-k : ℤ) : ℝ) := by
    push_cast; ring
  rw [harg]
  exact ctrl_pauliRotOp_period_four_pi G ((r : ℝ) * Real.pi) (-k)

end AntigravityAE22Angle

#print axioms AntigravityAE22Angle.pauliRotOp_period_four_pi
#print axioms AntigravityAE22Angle.pauliRotOp_add_two_pi
#print axioms AntigravityAE22Angle.ctrl_pauliRotOp_not_two_pi_periodic
#print axioms AntigravityAE22Angle.ctrl_phaseShiftOp_period_two_pi
#print axioms AntigravityAE22Angle.ctrl_globalPhaseOp_period_two_pi
#print axioms AntigravityAE22Angle.rational_four_pi_reduction_exact
