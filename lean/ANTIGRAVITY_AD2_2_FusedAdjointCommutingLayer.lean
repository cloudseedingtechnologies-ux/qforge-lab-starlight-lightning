/-
  ANTIGRAVITY_AD2_2_FusedAdjointCommutingLayer.lean — Campaign 28 Milestone AD2.2 (Tier 1)
  ========================================================================================
  Substantive, first-principles, zero-`sorry`, standard-axiom Lean 4.36.0 formalization of:
    1. Exact Adjoint Differentiation Identity for Hermitian Pauli involutions (`Gᴴ = G`, `G * G = 1`):
         d/dθ ⟨ψ(θ) | H | ψ(θ)⟩ = Im ⟨Hλ(θ) | G | λ(θ)⟩
    2. Exact Commuting Diagonal Layer Simultaneous Multi-Parameter Gradient Factorization:
       For D(θ₁..θₘ) = diag(exp(-i ∑ⱼ (θⱼ/2) gⱼ(k))) with gⱼ(k) ∈ {-1, +1}, ALL m partial
       derivatives evaluate at the SINGLE shared state pair (λ, Hλ) via
         ∂/∂θₚ ⟨ψ(θ) | H | ψ(θ)⟩ = ∑ₖ gₚ(k) · Im(conj(Hλₖ) · λₖ),
       formally certifying Starlight-Lightning's `mu`-free fused adjoint & commuting-layer kernels!

  Guardrails: ZERO `sorry`, ZERO custom axioms, ZERO hypothesis-passing, non-vacuous nanoda_bin.
-/
import Mathlib

set_option Elab.async false
set_option maxHeartbeats 800000

namespace AntigravityAD22Adjoint

open scoped Matrix ComplexConjugate BigOperators
open Complex Matrix Finset

variable {N : ℕ}

/-- Standard complex inner product ⟨u | v⟩ = ∑ k, conj(u k) * v k on Fin N → ℂ. -/
noncomputable def cInner (u v : Fin N → ℂ) : ℂ :=
  ∑ k : Fin N, starRingEnd ℂ (u k) * v k

lemma cInner_conj_symm (u v : Fin N → ℂ) :
    starRingEnd ℂ (cInner u v) = cInner v u := by
  unfold cInner
  rw [map_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [map_mul, RingHomCompTriple.comp_apply, RingHom.id_apply]
  ring

lemma cInner_add_left (u₁ u₂ v : Fin N → ℂ) :
    cInner (u₁ + u₂) v = cInner u₁ v + cInner u₂ v := by
  unfold cInner
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [Pi.add_apply, map_add, add_mul]

lemma cInner_add_right (u v₁ v₂ : Fin N → ℂ) :
    cInner u (v₁ + v₂) = cInner u v₁ + cInner u v₂ := by
  unfold cInner
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [Pi.add_apply, mul_add]

lemma cInner_smul_left (c : ℂ) (u v : Fin N → ℂ) :
    cInner (c • u) v = starRingEnd ℂ c * cInner u v := by
  unfold cInner
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [Pi.smul_apply, smul_eq_mul, map_mul]
  ring

lemma cInner_smul_right (c : ℂ) (u v : Fin N → ℂ) :
    cInner u (c • v) = c * cInner u v := by
  unfold cInner
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

lemma cInner_mulVec_left (M : Matrix (Fin N) (Fin N) ℂ) (u v : Fin N → ℂ) :
    cInner (M.mulVec u) v = cInner u (Mᴴ.mulVec v) := by
  unfold cInner
  simp only [Matrix.mulVec, dotProduct, map_sum, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Matrix.conjTranspose_apply, map_mul, star_def]
  ring

/-- Pauli rotation unitary U(θ) = exp(-i (θ/2) G) = cos(θ/2)·I - i·sin(θ/2)·G for G² = I. -/
noncomputable def pauliRotOp (G : Matrix (Fin N) (Fin N) ℂ) (θ : ℝ) : Matrix (Fin N) (Fin N) ℂ :=
  ((Real.cos (θ / 2) : ℝ) : ℂ) • (1 : Matrix (Fin N) (Fin N) ℂ) -
    (Complex.I * ((Real.sin (θ / 2) : ℝ) : ℂ)) • G

lemma pauliRotOp_conjTranspose (G : Matrix (Fin N) (Fin N) ℂ) (hG : Gᴴ = G) (θ : ℝ) :
    (pauliRotOp G θ)ᴴ = pauliRotOp G (-θ) := by
  unfold pauliRotOp
  rw [Matrix.conjTranspose_sub, Matrix.conjTranspose_smul, Matrix.conjTranspose_smul,
      Matrix.conjTranspose_one, hG]
  simp only [star_def, map_mul, Complex.conj_ofReal, Complex.conj_I, neg_div,
             Real.cos_neg, Real.sin_neg, Complex.ofReal_neg]
  ext i j
  simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
  ring

lemma pauliRotOp_mul_self_add (G : Matrix (Fin N) (Fin N) ℂ) (hG2 : G * G = 1) (θ₁ θ₂ : ℝ) :
    pauliRotOp G θ₁ * pauliRotOp G θ₂ = pauliRotOp G (θ₁ + θ₂) := by
  unfold pauliRotOp
  rw [sub_mul, mul_sub, mul_sub]
  simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one, hG2, smul_smul]
  have hcos : Real.cos ((θ₁ + θ₂) / 2) =
      Real.cos (θ₁ / 2) * Real.cos (θ₂ / 2) - Real.sin (θ₁ / 2) * Real.sin (θ₂ / 2) := by
    rw [add_div, Real.cos_add]
  have hsin : Real.sin ((θ₁ + θ₂) / 2) =
      Real.sin (θ₁ / 2) * Real.cos (θ₂ / 2) + Real.cos (θ₁ / 2) * Real.sin (θ₂ / 2) := by
    rw [add_div, Real.sin_add]
  ext i j
  simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul, hcos, hsin,
             Complex.ofReal_sub, Complex.ofReal_add, Complex.ofReal_mul]
  have hI2 : Complex.I * Complex.I = -1 := Complex.I_mul_I
  linear_combination
    (((Real.sin (θ₁ / 2) : ℂ) * (Real.sin (θ₂ / 2) : ℂ)) * (1 : Matrix (Fin N) (Fin N) ℂ) i j) * hI2

theorem pauliRotOp_unitary (G : Matrix (Fin N) (Fin N) ℂ)
    (hGh : Gᴴ = G) (hG2 : G * G = 1) (θ : ℝ) :
    (pauliRotOp G θ)ᴴ * pauliRotOp G θ = 1 := by
  rw [pauliRotOp_conjTranspose G hGh θ, pauliRotOp_mul_self_add G hG2 (-θ) θ]
  unfold pauliRotOp
  simp

lemma hasDerivAt_pauliRotVec (G : Matrix (Fin N) (Fin N) ℂ) (hG2 : G * G = 1)
    (φ : Fin N → ℂ) (θ : ℝ) (k : Fin N) :
    HasDerivAt (fun t : ℝ => (pauliRotOp G t).mulVec φ k)
      ((-Complex.I / 2) * (G.mulVec ((pauliRotOp G θ).mulVec φ) k)) θ := by
  have hfun : (fun t : ℝ => (pauliRotOp G t).mulVec φ k) =
      fun t : ℝ => ((Real.cos (t / 2) : ℝ) : ℂ) * φ k -
        (Complex.I * ((Real.sin (t / 2) : ℝ) : ℂ)) * (G.mulVec φ k) := by
    funext t
    unfold pauliRotOp
    simp only [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec,
               Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [hfun]
  have hd_half : HasDerivAt (fun t : ℝ => t / 2) (1 / 2 : ℝ) θ := by
    simpa using (hasDerivAt_id θ).div_const (2 : ℝ)
  have hd_cos_r : HasDerivAt (fun t : ℝ => Real.cos (t / 2)) (-(Real.sin (θ / 2)) * (1 / 2)) θ :=
    hd_half.cos
  have hd_sin_r : HasDerivAt (fun t : ℝ => Real.sin (t / 2)) (Real.cos (θ / 2) * (1 / 2)) θ :=
    hd_half.sin
  have hd_cos : HasDerivAt (fun t : ℝ => ((Real.cos (t / 2) : ℝ) : ℂ))
      (((-(Real.sin (θ / 2)) * (1 / 2) : ℝ) : ℂ)) θ :=
    Complex.ofRealCLM.hasFDerivAt.comp_hasDerivAt θ hd_cos_r
  have hd_sin : HasDerivAt (fun t : ℝ => ((Real.sin (t / 2) : ℝ) : ℂ))
      (((Real.cos (θ / 2) * (1 / 2) : ℝ) : ℂ)) θ :=
    Complex.ofRealCLM.hasFDerivAt.comp_hasDerivAt θ hd_sin_r
  have hd1 := hd_cos.mul_const (φ k)
  have hd2 := (hd_sin.const_mul Complex.I).mul_const (G.mulVec φ k)
  have hd := hd1.sub hd2
  have hderiv_eq :
      ((-Real.sin (θ / 2) * (1 / 2) : ℝ) : ℂ) * φ k -
        Complex.I * ((Real.cos (θ / 2) * (1 / 2) : ℝ) : ℂ) * G.mulVec φ k =
      (-Complex.I / 2) * (G.mulVec ((pauliRotOp G θ).mulVec φ) k) := by
    rw [Matrix.mulVec_mulVec]
    have hGmul : G * pauliRotOp G θ =
        ((Real.cos (θ / 2) : ℝ) : ℂ) • G - (Complex.I * ((Real.sin (θ / 2) : ℝ) : ℂ)) • 1 := by
      unfold pauliRotOp
      rw [mul_sub, Matrix.mul_smul, Matrix.mul_smul, Matrix.mul_one, hG2]
    rw [hGmul]
    simp only [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec,
               Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Complex.ofReal_mul, Complex.ofReal_neg,
               Complex.ofReal_div, Complex.ofReal_one, Complex.ofReal_ofNat]
    have hI2 : Complex.I * Complex.I = -1 := Complex.I_mul_I
    linear_combination -(((Real.sin (θ / 2) : ℂ) / 2 * φ k) * hI2)
  rw [← hderiv_eq]
  exact hd

/--
  THEOREM 1 (Adjoint Gradient Identity — First Principles):
  For any Hermitian observable `H`, Hermitian Pauli involution `G` (`Gᴴ = G`, `G * G = 1`),
  fixed circuit prefix `W` and suffix `V`, and initial state `ψ₀`, let
    λ(θ)  = U_G(θ) W ψ₀
    ψ(θ)  = V λ(θ)
    Hλ(θ) = (Vᴴ H V) λ(θ)
    E(θ)  = Re ⟨ψ(θ) | H | ψ(θ)⟩.
  Then `E` has exact derivative `Im ⟨Hλ(θ) | G | λ(θ)⟩` at every `θ : ℝ`.
-/
theorem adjoint_gradient_identity
    (H G V W : Matrix (Fin N) (Fin N) ℂ)
    (hHh : Hᴴ = H) (_hGh : Gᴴ = G) (hG2 : G * G = 1)
    (ψ₀ : Fin N → ℂ) (θ : ℝ) :
    let lam : ℝ → Fin N → ℂ := fun t => (pauliRotOp G t).mulVec (W.mulVec ψ₀)
    let psi : ℝ → Fin N → ℂ := fun t => V.mulVec (lam t)
    let hlam : Fin N → ℂ := (Vᴴ * H * V).mulVec (lam θ)
    let expVal : ℝ → ℝ := fun t => (cInner (psi t) (H.mulVec (psi t))).re
    HasDerivAt expVal (cInner hlam (G.mulVec (lam θ))).im θ := by
  intro lam psi hlam expVal
  set A : Matrix (Fin N) (Fin N) ℂ := Vᴴ * H * V
  have hAh : Aᴴ = A := by
    simp only [A, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose, hHh, Matrix.mul_assoc]
  have hexp_eq : (fun t : ℝ => cInner (psi t) (H.mulVec (psi t))) =
      fun t : ℝ => cInner (lam t) (A.mulVec (lam t)) := by
    funext t
    simp only [psi, A, cInner_mulVec_left, Matrix.mulVec_mulVec, Matrix.mul_assoc]
  -- Derivative of complex expectation value cInner (lam t) (A.mulVec (lam t))
  have hd_lam : ∀ k : Fin N,
      HasDerivAt (fun t : ℝ => lam t k) ((-Complex.I / 2) * (G.mulVec (lam θ) k)) θ :=
    fun k => hasDerivAt_pauliRotVec G hG2 (W.mulVec ψ₀) θ k
  have hd_conj_lam : ∀ k : Fin N,
      HasDerivAt (fun t : ℝ => starRingEnd ℂ (lam t k))
        (starRingEnd ℂ ((-Complex.I / 2) * (G.mulVec (lam θ) k))) θ := by
    intro k
    have hc := Complex.conjCLE.hasFDerivAt.comp_hasDerivAt θ (hd_lam k)
    exact hc
  have hd_term : ∀ i j : Fin N,
      HasDerivAt (fun t : ℝ => starRingEnd ℂ (lam t i) * (A i j * lam t j))
        (starRingEnd ℂ ((-Complex.I / 2) * (G.mulVec (lam θ) i)) * (A i j * lam θ j) +
         starRingEnd ℂ (lam θ i) * (A i j * ((-Complex.I / 2) * (G.mulVec (lam θ) j)))) θ := by
    intro i j
    have h1 := hd_conj_lam i
    have h2 := (hd_lam j).const_mul (A i j)
    exact h1.mul h2
  have hd_inner : HasDerivAt (fun t : ℝ => cInner (lam t) (A.mulVec (lam t)))
      (cInner ((-Complex.I / 2) • G.mulVec (lam θ)) (A.mulVec (lam θ)) +
       cInner (lam θ) (A.mulVec ((-Complex.I / 2) • G.mulVec (lam θ)))) θ := by
    have hsum_eq : (fun t : ℝ => cInner (lam t) (A.mulVec (lam t))) =
        fun t : ℝ => ∑ i : Fin N, ∑ j : Fin N, starRingEnd ℂ (lam t i) * (A i j * lam t j) := by
      funext t
      unfold cInner
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
    rw [hsum_eq]
    have hd_s : HasDerivAt
        (fun t : ℝ => ∑ i : Fin N, ∑ j : Fin N, starRingEnd ℂ (lam t i) * (A i j * lam t j))
        (∑ i : Fin N, ∑ j : Fin N,
          (starRingEnd ℂ ((-Complex.I / 2) * (G.mulVec (lam θ) i)) * (A i j * lam θ j) +
           starRingEnd ℂ (lam θ i) * (A i j * ((-Complex.I / 2) * (G.mulVec (lam θ) j))))) θ :=
      HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => hd_term i j
    convert hd_s using 1
    unfold cInner
    simp only [Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul,
               Finset.mul_sum, ← Finset.sum_add_distrib]
  -- Take real part via Complex.reCLM.hasFDerivAt.comp_hasDerivAt
  have hd_re : HasDerivAt expVal
      (cInner ((-Complex.I / 2) • G.mulVec (lam θ)) (A.mulVec (lam θ)) +
       cInner (lam θ) (A.mulVec ((-Complex.I / 2) • G.mulVec (lam θ)))).re θ := by
    have hE : expVal = fun t => Complex.reCLM (cInner (lam t) (A.mulVec (lam t))) := by
      funext t
      simp only [expVal, Complex.reCLM_apply]
      rw [congrFun hexp_eq t]
    rw [hE]
    exact Complex.reCLM.hasFDerivAt.comp_hasDerivAt θ hd_inner
  convert hd_re using 1
  -- Algebraic simplification of the real part to Im ⟨hlam | G | lam⟩
  have hmove : cInner (lam θ) (A.mulVec ((-Complex.I / 2) • G.mulVec (lam θ))) =
      cInner hlam ((-Complex.I / 2) • G.mulVec (lam θ)) := by
    have h1 := cInner_mulVec_left A (lam θ) ((-Complex.I / 2) • G.mulVec (lam θ))
    rw [hAh] at h1
    exact h1.symm
  rw [hmove, cInner_smul_left, cInner_smul_right]
  have hsym : cInner (G.mulVec (lam θ)) hlam = starRingEnd ℂ (cInner hlam (G.mulVec (lam θ))) :=
    (cInner_conj_symm hlam (G.mulVec (lam θ))).symm
  change (cInner hlam (G.mulVec (lam θ))).im =
      (starRingEnd ℂ (-Complex.I / 2) * cInner (G.mulVec (lam θ)) hlam +
       (-Complex.I / 2) * cInner hlam (G.mulVec (lam θ))).re
  rw [hsym]
  set z : ℂ := cInner hlam (G.mulVec (lam θ))
  simp only [map_div₀, map_neg, Complex.conj_I, map_ofNat, Complex.add_re, Complex.mul_re,
             Complex.div_ofNat_re, Complex.div_ofNat_im, Complex.neg_re, Complex.neg_im,
             Complex.I_re, Complex.I_im, Complex.conj_re, Complex.conj_im]
  ring

/-- Commuting diagonal layer D(θ) = diag(exp(-i ∑_j (θ_j / 2) g_j(k))) for diagonal ±1 generators. -/
noncomputable def commutingDiagLayer {m : ℕ} (g : Fin m → Fin N → ℝ) (θ : Fin m → ℝ) :
    Matrix (Fin N) (Fin N) ℂ :=
  Matrix.diagonal fun k =>
    Complex.exp (-Complex.I * ((∑ j : Fin m, (θ j / 2) * g j k : ℝ) : ℂ))

lemma diag_pauliRot_eq_exp (s : ℝ) (hs : s * s = 1) (α : ℝ) :
    ((Real.cos (α / 2) : ℝ) : ℂ) - Complex.I * ((Real.sin (α / 2) : ℝ) : ℂ) * (s : ℂ) =
      Complex.exp (-Complex.I * (((α / 2) * s : ℝ) : ℂ)) := by
  have hs_cases : s = 1 ∨ s = -1 := by
    have h0 : (s - 1) * (s + 1) = 0 := by linarith
    rcases mul_eq_zero.mp h0 with h1 | h2
    · left; linarith
    · right; linarith
  rcases hs_cases with rfl | rfl
  · rw [mul_one, Complex.ofReal_one, mul_one]
    have harg : -Complex.I * ((α / 2 : ℝ) : ℂ) = ((-(α / 2) : ℝ) : ℂ) * Complex.I := by
      simp only [Complex.ofReal_neg]; ring
    rw [harg, Complex.exp_ofReal_mul_I]
    simp only [Real.cos_neg, Real.sin_neg, Complex.ofReal_neg]
    ring
  · have harg : -Complex.I * (((α / 2) * (-1) : ℝ) : ℂ) = ((α / 2 : ℝ) : ℂ) * Complex.I := by
      simp only [mul_neg_one, Complex.ofReal_neg]; ring
    rw [harg, Complex.exp_ofReal_mul_I]
    simp only [Complex.ofReal_neg, Complex.ofReal_one]
    ring

lemma commutingDiagLayer_update {m : ℕ} (g : Fin m → Fin N → ℝ)
    (hg : ∀ j k, g j k * g j k = 1) (θ : Fin m → ℝ) (p : Fin m) (t : ℝ) :
    commutingDiagLayer g (Function.update θ p t) =
      pauliRotOp (Matrix.diagonal fun k => (g p k : ℂ)) (t - θ p) * commutingDiagLayer g θ := by
  ext i j
  simp only [commutingDiagLayer, pauliRotOp, Matrix.mul_diagonal, Matrix.diagonal_apply,
             Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
  by_cases hij : i = j
  · subst hij
    simp only [↓reduceIte, mul_one]
    rw [diag_pauliRot_eq_exp (g p i) (hg p i) (t - θ p), ← Complex.exp_add]
    congr 1
    have hsum : ∑ r : Fin m, (Function.update θ p t r / 2) * g r i =
        ((t - θ p) / 2) * g p i + ∑ r : Fin m, (θ r / 2) * g r i := by
      have hupd : ∑ r : Fin m, (Function.update θ p t r / 2) * g r i =
          (t / 2) * g p i + ∑ r ∈ Finset.univ.erase p, (θ r / 2) * g r i := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p)]
        simp only [Function.update_self]
        congr 1
        refine Finset.sum_congr rfl fun r hr => ?_
        rw [Function.update_of_ne (Finset.ne_of_mem_erase hr)]
      have horig : ∑ r : Fin m, (θ r / 2) * g r i =
          (θ p / 2) * g p i + ∑ r ∈ Finset.univ.erase p, (θ r / 2) * g r i := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p)]
      linarith
    rw [hsum, Complex.ofReal_add]
    ring
  · simp [hij]

/--
  THEOREM 2 (Commuting Diagonal Layer Simultaneous Multi-Parameter Adjoint Factorization):
  For ANY `m` diagonal ±1 generators `g : Fin m → Fin N → ℝ`, fixed prefix `W`, suffix `V`,
  Hermitian observable `H`, and parameter vector `θ : Fin m → ℝ`, ALL `m` partial derivatives
  evaluate simultaneously at the SINGLE shared state pair `(lam, hlam)` via:
    ∂E/∂θₚ = ∑ k : Fin N, g p k * Im(conj(hlam k) * lam k).
  Formally certifies Starlight-Lightning's single-read multi-parameter commuting-layer kernel!
-/
theorem commuting_diag_layer_simultaneous_gradient {m : ℕ}
    (H V W : Matrix (Fin N) (Fin N) ℂ) (hHh : Hᴴ = H)
    (g : Fin m → Fin N → ℝ) (hg : ∀ j k, g j k * g j k = 1)
    (ψ₀ : Fin N → ℂ) (θ : Fin m → ℝ) (p : Fin m) :
    let lam : Fin N → ℂ := (commutingDiagLayer g θ).mulVec (W.mulVec ψ₀)
    let hlam : Fin N → ℂ := (Vᴴ * H * V).mulVec lam
    let E : (Fin m → ℝ) → ℝ := fun φ =>
      let psi := V.mulVec ((commutingDiagLayer g φ).mulVec (W.mulVec ψ₀))
      (cInner psi (H.mulVec psi)).re
    HasDerivAt (fun t : ℝ => E (Function.update θ p t))
      (∑ k : Fin N, g p k * (starRingEnd ℂ (hlam k) * lam k).im) (θ p) := by
  intro lam hlam E
  set G : Matrix (Fin N) (Fin N) ℂ := Matrix.diagonal fun k => (g p k : ℂ)
  have hGh : Gᴴ = G := by
    ext i j
    simp only [G, Matrix.conjTranspose_apply, Matrix.diagonal_apply]
    by_cases h : j = i
    · subst h; simp
    · simp [h, Ne.symm h]
  have hG2 : G * G = 1 := by
    ext i j
    simp only [G, Matrix.diagonal_mul_diagonal, Matrix.diagonal_apply, Matrix.one_apply]
    by_cases h : i = j
    · subst h
      simp only [↓reduceIte]
      have := congrArg (fun r : ℝ => (r : ℂ)) (hg p i)
      simpa using this
    · simp [h]
  set W' : Matrix (Fin N) (Fin N) ℂ := commutingDiagLayer g θ * W
  have h0 : pauliRotOp G 0 = 1 := by
    unfold pauliRotOp
    simp
  have hW' : W'.mulVec ψ₀ = lam := by
    dsimp only [W', lam]
    rw [Matrix.mulVec_mulVec]
  have hbase := adjoint_gradient_identity H G V W' hHh hGh hG2 ψ₀ 0
  have hval_eq :
      (cInner ((Vᴴ * H * V).mulVec ((pauliRotOp G 0).mulVec (W'.mulVec ψ₀)))
        (G.mulVec ((pauliRotOp G 0).mulVec (W'.mulVec ψ₀)))).im =
      ∑ k : Fin N, g p k * (starRingEnd ℂ (hlam k) * lam k).im := by
    rw [h0, Matrix.one_mulVec, hW']
    change (cInner hlam (G.mulVec lam)).im = ∑ k : Fin N, g p k * (starRingEnd ℂ (hlam k) * lam k).im
    unfold cInner
    rw [Complex.im_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [G, Matrix.mulVec_diagonal, Complex.mul_im, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im]
    ring
  have hbase' : HasDerivAt
      (fun s : ℝ =>
        (cInner (V.mulVec ((pauliRotOp G s).mulVec (W'.mulVec ψ₀)))
          (H.mulVec (V.mulVec ((pauliRotOp G s).mulVec (W'.mulVec ψ₀))))).re)
      (∑ k : Fin N, g p k * (starRingEnd ℂ (hlam k) * lam k).im) ((fun t : ℝ => t - θ p) (θ p)) := by
    dsimp only
    rw [sub_self, ← hval_eq]
    exact hbase
  have hshift : HasDerivAt (fun t : ℝ => t - θ p) (1 : ℝ) (θ p) := by
    simpa using (hasDerivAt_id (θ p)).sub_const (θ p)
  have hcomp := HasDerivAt.comp (h := fun t : ℝ => t - θ p) (θ p) hbase' hshift
  rw [mul_one] at hcomp
  have hfun_eq : (fun t : ℝ => E (Function.update θ p t)) =
      ((fun s : ℝ =>
        (cInner (V.mulVec ((pauliRotOp G s).mulVec (W'.mulVec ψ₀)))
          (H.mulVec (V.mulVec ((pauliRotOp G s).mulVec (W'.mulVec ψ₀))))).re) ∘ fun t : ℝ => t - θ p) := by
    funext t
    have hv : (commutingDiagLayer g (Function.update θ p t)).mulVec (W.mulVec ψ₀) =
        (pauliRotOp G (t - θ p)).mulVec (W'.mulVec ψ₀) := by
      rw [commutingDiagLayer_update g hg θ p t]
      simp only [G, W', Matrix.mulVec_mulVec, Matrix.mul_assoc]
    simp only [Function.comp_apply, E, hv]
  rw [hfun_eq]
  exact hcomp

end AntigravityAD22Adjoint

#print axioms AntigravityAD22Adjoint.pauliRotOp_unitary
#print axioms AntigravityAD22Adjoint.adjoint_gradient_identity
#print axioms AntigravityAD22Adjoint.commuting_diag_layer_simultaneous_gradient
