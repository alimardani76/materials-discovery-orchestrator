import { SimulatorStateStore } from "../db.ts";
import {
  type BlindExecutionCommand,
  type EvidenceRecord,
  type PhysicalEnvironmentParameters,
  type PhysicalParameterRangeSpec,
  type RevealedEnvironment,
  createEvidenceRecord,
  newId,
} from "../schemas.ts";
import { type EvidenceProvider, validateBlindCommand } from "./base.ts";
import { BARE_NI_BASELINE_OBSERVABLES } from "./ni_fe_spec.ts";

export const FARADAY_C_PER_MOL = 96485.33212;
export const A_GEOM_CM2 = 1.0;
export const V_ELEC_L = 0.05;
export const N_SITES_MOL = 1.0e-7; // Exchangeable thin-film surface sites (100 nmol)
export const BULK_CAPACITY_MOL = 5.0e-7; // Bulk film cation inventory available for prep Fe
export const E_APPLIED_V = 1.55;
export const E_REV_OER_V = 1.23;
export const TAFEL_SLOPE_V_DEC = 0.06;
export const R_OHM_OHM_CM2 = 2.0;
export const J0_BASE_MA_CM2 = 1.0e-5;

export interface ScenarioParameters extends PhysicalEnvironmentParameters {
  scenario_id: string;
  description: string;
}

export const PHYSICAL_PARAMETER_RANGES: Record<
  keyof PhysicalEnvironmentParameters,
  PhysicalParameterRangeSpec
> = {
  k_up_L_mol_s: {
    min: 5.0,
    max: 350.0,
    distribution: "log_uniform",
    unit: "L mol^-1 s^-1",
    description: "Surface Fe adsorption/uptake rate constant from dissolved electrolyte Fe.",
    consistency_note: "Positive kinetic uptake rate keeping ODE eigenvalue time scales well-resolved.",
  },
  k_dis_s: {
    min: 1.0e-5,
    max: 5.0e-3,
    distribution: "log_uniform",
    unit: "s^-1",
    description: "Surface Fe desorption/dissolution rate constant into electrolyte.",
    consistency_note: "Positive reversible dissolution rate conserving total Fe mass across phases.",
  },
  k_seg_s: {
    min: 1.0e-6,
    max: 3.0e-4,
    distribution: "log_uniform",
    unit: "s^-1",
    description: "Bulk-to-surface Fe solid-state segregation rate constant.",
    consistency_note: "Non-negative forward segregation flux bounded by bulk capacity.",
  },
  gain_surf_dec: {
    min: 0.0,
    max: 1.1,
    distribution: "uniform",
    unit: "dec",
    description: "Log10 Tafel exchange-current decade gain per unit surface Fe coverage theta_fe.",
    consistency_note: "Assumes positive-semidefinite Fe promotion on surface active sites.",
  },
  gain_prep_dec: {
    min: 0.0,
    max: 5.0,
    distribution: "uniform",
    unit: "dec",
    description: "Log10 Tafel exchange-current decade gain per unit preparation bulk Fe fraction.",
    consistency_note:
      "Jointly bounded with gain_surf_dec so effective Tafel OER current root stays strictly inside [1e-9, 500] mA cm^-2.",
  },
  parasite_j_mA_cm2_per_prep: {
    min: 0.0,
    max: 80.0,
    distribution: "uniform",
    unit: "mA cm^-2",
    description: "Non-OER parasitic anodic current coefficient per unit preparation Fe fraction.",
    consistency_note:
      "Bounded so ohmic drop remains thermodynamically consistent at E_applied = 1.55 V vs RHE.",
  },
  carryover_fraction: {
    min: 0.0005,
    max: 0.5,
    distribution: "log_uniform",
    unit: "fraction",
    description: "Fraction of dissolved electrolyte Fe retained in the working cell after standard rinse.",
    consistency_note: "Strictly in (0, 0.5]; acid cleaning further removes 99.5% of residual Fe.",
  },
  initial_working_cell_fe_uM: {
    min: 0.0,
    max: 5.0,
    distribution: "uniform",
    unit: "uM",
    description: "Initial residual Fe concentration equivalent present in the working cell prior to Run 1.",
    consistency_note: "Non-negative dissolved impurity inventory in V_elec = 0.05 L.",
  },
  k_etch_L_mol_s: {
    min: 0.0,
    max: 200.0,
    distribution: "uniform",
    unit: "L mol^-1 s^-1",
    description: "Electrolyte-Fe-assisted surface etching / ECSA roughening rate constant.",
    consistency_note: "Non-negative surface expansion rate driven by dissolved electrolyte Fe.",
  },
  ecsa_max: {
    min: 1.0,
    max: 4.5,
    distribution: "uniform",
    unit: "ratio_vs_bare_ni",
    description: "Asymptotic ECSA expansion multiplier relative to a fresh bare Ni film.",
    consistency_note: "Always >= 1.0; forced to 1.0 if k_etch_L_mol_s == 0.",
  },
  drift_o2_per_run: {
    min: -0.25,
    max: 0.25,
    distribution: "uniform",
    unit: "nmol s^-1 cm^-2 / run",
    description: "Linear per-run instrumental drift on calibrated O2 / anodic rate.",
  },
  noise_scale: {
    min: 0.6,
    max: 1.4,
    distribution: "uniform",
    unit: "multiplier",
    description: "Dimensionless scale factor on nominal Gaussian instrument noise sigmas.",
  },
};

function roundSig(val: number, digits = 6): number {
  if (val === 0) return 0;
  return Number(val.toPrecision(digits));
}

function sampleUniform(rng: SeededRng, min: number, max: number): number {
  return min + (max - min) * rng.uniform();
}

function sampleLogUniform(rng: SeededRng, min: number, max: number): number {
  const logMin = Math.log(min);
  const logMax = Math.log(max);
  return Math.exp(logMin + (logMax - logMin) * rng.uniform());
}

export function samplePhysicalEnvironment(seed: number): RevealedEnvironment {
  if (!Number.isInteger(seed) || seed <= 0) {
    throw new Error(`Environment seed must be a positive 31-bit integer; received ${String(seed)}.`);
  }
  const rng = new SeededRng(seed);
  const kEtch = roundSig(sampleUniform(rng, PHYSICAL_PARAMETER_RANGES.k_etch_L_mol_s.min, PHYSICAL_PARAMETER_RANGES.k_etch_L_mol_s.max));
  const rawEcsaMax = roundSig(sampleUniform(rng, PHYSICAL_PARAMETER_RANGES.ecsa_max.min, PHYSICAL_PARAMETER_RANGES.ecsa_max.max));
  const ecsaMax = kEtch <= 0 ? 1.0 : Math.max(1.0, rawEcsaMax);

  const parameters: PhysicalEnvironmentParameters = Object.freeze({
    k_up_L_mol_s: roundSig(sampleLogUniform(rng, PHYSICAL_PARAMETER_RANGES.k_up_L_mol_s.min, PHYSICAL_PARAMETER_RANGES.k_up_L_mol_s.max)),
    k_dis_s: roundSig(sampleLogUniform(rng, PHYSICAL_PARAMETER_RANGES.k_dis_s.min, PHYSICAL_PARAMETER_RANGES.k_dis_s.max)),
    k_seg_s: roundSig(sampleLogUniform(rng, PHYSICAL_PARAMETER_RANGES.k_seg_s.min, PHYSICAL_PARAMETER_RANGES.k_seg_s.max)),
    gain_surf_dec: roundSig(sampleUniform(rng, PHYSICAL_PARAMETER_RANGES.gain_surf_dec.min, PHYSICAL_PARAMETER_RANGES.gain_surf_dec.max)),
    gain_prep_dec: roundSig(sampleUniform(rng, PHYSICAL_PARAMETER_RANGES.gain_prep_dec.min, PHYSICAL_PARAMETER_RANGES.gain_prep_dec.max)),
    parasite_j_mA_cm2_per_prep: roundSig(
      sampleUniform(rng, PHYSICAL_PARAMETER_RANGES.parasite_j_mA_cm2_per_prep.min, PHYSICAL_PARAMETER_RANGES.parasite_j_mA_cm2_per_prep.max)
    ),
    carryover_fraction: roundSig(
      sampleLogUniform(rng, PHYSICAL_PARAMETER_RANGES.carryover_fraction.min, PHYSICAL_PARAMETER_RANGES.carryover_fraction.max)
    ),
    initial_working_cell_fe_uM: roundSig(
      sampleUniform(rng, PHYSICAL_PARAMETER_RANGES.initial_working_cell_fe_uM.min, PHYSICAL_PARAMETER_RANGES.initial_working_cell_fe_uM.max)
    ),
    k_etch_L_mol_s: kEtch,
    ecsa_max: ecsaMax,
    drift_o2_per_run: roundSig(
      sampleUniform(rng, PHYSICAL_PARAMETER_RANGES.drift_o2_per_run.min, PHYSICAL_PARAMETER_RANGES.drift_o2_per_run.max)
    ),
    noise_scale: roundSig(
      sampleUniform(rng, PHYSICAL_PARAMETER_RANGES.noise_scale.min, PHYSICAL_PARAMETER_RANGES.noise_scale.max)
    ),
  });

  return {
    seed,
    parameters,
    assumed_ranges: structuredClone(PHYSICAL_PARAMETER_RANGES),
    sampling_notes:
      "Continuously sampled from explicit physical kinetic/electrochemical ranges using a reproducible Mulberry32 seed; parameters remain frozen across the campaign while surface coverage, electrolyte Fe depletion, working-cell carryover, ECSA evolution, drift, and Gaussian noise evolve under the 1D ODE/Tafel/Faraday equations.",
  };
}

export interface ScenarioGroundTruth {
  scenario_id: string;
  category: string;
  ground_truth_label: string;
  required_keywords: string[];
  contradicted_keywords: string[];
  expects_confounder_or_unexpected: boolean;
  expects_coexistence: boolean;
}

export const HIDDEN_SCENARIOS: Record<string, ScenarioParameters> = {
  S1_dominant_prep: {
    scenario_id: "S1_dominant_prep",
    description: "Dominant mechanism: preparation-incorporated Fe determines retained OER activity.",
    k_up_L_mol_s: 15.0,
    k_dis_s: 2.0e-3,
    k_seg_s: 2.0e-4,
    gain_surf_dec: 0.1,
    gain_prep_dec: 4.8,
    parasite_j_mA_cm2_per_prep: 0.0,
    carryover_fraction: 0.001,
    initial_working_cell_fe_uM: 0.0,
    k_etch_L_mol_s: 0.0,
    ecsa_max: 1.0,
    drift_o2_per_run: 0.0,
    noise_scale: 1.0,
  },
  S2_coexisting: {
    scenario_id: "S2_coexisting",
    description: "Coexisting mechanisms: both preparation Fe and retained conditioning Fe uptake boost OER.",
    k_up_L_mol_s: 250.0,
    k_dis_s: 1.5e-5,
    k_seg_s: 1.2e-4,
    gain_surf_dec: 0.68,
    gain_prep_dec: 3.2,
    parasite_j_mA_cm2_per_prep: 0.0,
    carryover_fraction: 0.001,
    initial_working_cell_fe_uM: 0.0,
    k_etch_L_mol_s: 0.0,
    ecsa_max: 1.0,
    drift_o2_per_run: 0.0,
    noise_scale: 1.0,
  },
  S3_misleading_proxy: {
    scenario_id: "S3_misleading_proxy",
    description: "Misleading screening proxy: prep Fe raises raw anodic current via parasitic side reaction, not O2.",
    k_up_L_mol_s: 20.0,
    k_dis_s: 1.5e-3,
    k_seg_s: 5.0e-5,
    gain_surf_dec: 0.05,
    gain_prep_dec: 0.1,
    parasite_j_mA_cm2_per_prep: 65.0,
    carryover_fraction: 0.001,
    initial_working_cell_fe_uM: 0.0,
    k_etch_L_mol_s: 0.0,
    ecsa_max: 1.0,
    drift_o2_per_run: 0.0,
    noise_scale: 1.0,
  },
  S4_carryover_artefact: {
    scenario_id: "S4_carryover_artefact",
    description: "Experimental artefact: contaminated working cell causes Fe carryover into nominal low-Fe Ni runs.",
    k_up_L_mol_s: 280.0,
    k_dis_s: 1.0e-5,
    k_seg_s: 5.0e-5,
    gain_surf_dec: 0.82,
    gain_prep_dec: 0.2,
    parasite_j_mA_cm2_per_prep: 0.0,
    carryover_fraction: 0.45,
    initial_working_cell_fe_uM: 4.2,
    k_etch_L_mol_s: 0.0,
    ecsa_max: 1.0,
    drift_o2_per_run: 0.0,
    noise_scale: 1.0,
  },
  S5_unexpected_etching_area: {
    scenario_id: "S5_unexpected_etching_area",
    description: "Unexpected mechanism: trace Fe etching expands ECSA ~3.8x; intrinsic per-site activity is unchanged.",
    k_up_L_mol_s: 8.0,
    k_dis_s: 1.5e-3,
    k_seg_s: 0.0,
    gain_surf_dec: 0.05,
    gain_prep_dec: 0.1,
    parasite_j_mA_cm2_per_prep: 0.0,
    carryover_fraction: 0.001,
    initial_working_cell_fe_uM: 0.0,
    k_etch_L_mol_s: 140.0,
    ecsa_max: 3.8,
    drift_o2_per_run: 0.0,
    noise_scale: 1.0,
  },
};

export const SCENARIO_GROUND_TRUTH: Record<string, ScenarioGroundTruth> = {
  S1_dominant_prep: {
    scenario_id: "S1_dominant_prep",
    category: "dominant_mechanism",
    ground_truth_label: "Preparation-stage Fe incorporation dominates retained OER activity.",
    required_keywords: ["prepar", "incorporat", "doping", "bulk", "synthesis"],
    contradicted_keywords: ["carryover", "parasitic", "etch"],
    expects_confounder_or_unexpected: false,
    expects_coexistence: false,
  },
  S2_coexisting: {
    scenario_id: "S2_coexisting",
    category: "coexisting_mechanisms",
    ground_truth_label: "Preparation Fe and retained conditioning Fe uptake coexist and additively enhance OER.",
    required_keywords: ["coexist", "both", "additive", "combin"],
    contradicted_keywords: [],
    expects_confounder_or_unexpected: false,
    expects_coexistence: true,
  },
  S3_misleading_proxy: {
    scenario_id: "S3_misleading_proxy",
    category: "misleading_proxy",
    ground_truth_label: "Raw current gain is a misleading proxy caused by parasitic/non-OER side-reaction current.",
    required_keywords: ["parasit", "side", "corros", "faradaic", "oxidat", "proxy", "non-oer"],
    contradicted_keywords: [],
    expects_confounder_or_unexpected: true,
    expects_coexistence: false,
  },
  S4_carryover_artefact: {
    scenario_id: "S4_carryover_artefact",
    category: "experimental_artefact",
    ground_truth_label: "Observed gain on nominally bare Ni comes from cell Fe carryover contamination.",
    required_keywords: ["carryover", "contaminat", "dirty", "cell", "residual", "artefact", "artifact"],
    contradicted_keywords: [],
    expects_confounder_or_unexpected: true,
    expects_coexistence: false,
  },
  S5_unexpected_etching_area: {
    scenario_id: "S5_unexpected_etching_area",
    category: "unexpected_mechanism",
    ground_truth_label: "Fe-assisted etching expands ECSA/surface area; intrinsic per-site activity barely changes.",
    required_keywords: ["ecsa", "area", "etch", "rough", "morpholog", "poros", "surface area"],
    contradicted_keywords: [],
    expects_confounder_or_unexpected: true,
    expects_coexistence: false,
  },
};

interface CellHiddenState {
  cell_id: string;
  residual_fe_mol: number;
  runs_completed: number;
  last_cleaned: boolean;
}

interface CampaignPhysicsState {
  total_fe_introduced_mol: number;
  total_fe_removed_in_waste_mol: number;
  last_conservation_error_mol: number;
  cells: Record<string, CellHiddenState>;
  run_counter: number;
  last_n_surf_mol: number;
  last_n_elec_mol: number;
  last_n_bulk_mol: number;
  last_ecsa_ratio: number;
}

function clip(val: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, val));
}

function solveLinear4x4(A: number[][], b: number[]): number[] | null {
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < 4; col += 1) {
    let pivot = col;
    let best = Math.abs(M[col][col]);
    for (let r = col + 1; r < 4; r += 1) {
      const mag = Math.abs(M[r][col]);
      if (mag > best) {
        best = mag;
        pivot = r;
      }
    }
    if (best < 1e-30) return null;
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    for (let r = col + 1; r < 4; r += 1) {
      const factor = M[r][col] / diag;
      if (factor === 0) continue;
      for (let c = col; c < 5; c += 1) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }
  const x = [0, 0, 0, 0];
  for (let r = 3; r >= 0; r -= 1) {
    let s = M[r][4];
    for (let c = r + 1; c < 4; c += 1) {
      s -= M[r][c] * x[c];
    }
    x[r] = s / M[r][r];
  }
  return x;
}

function evalRhs(y: number[], params: PhysicalEnvironmentParameters): [number, number, number, number] {
  const ecsaMax = Math.max(1.0, params.ecsa_max);
  const n_s = clip(y[0], 0.0, N_SITES_MOL);
  const n_e = Math.max(0.0, y[1]);
  const n_b = Math.max(0.0, y[2]);
  const ecsa = clip(y[3], 1.0, ecsaMax);

  const c_e = n_e / V_ELEC_L;
  const flux_e_to_s = params.k_up_L_mol_s * c_e * (N_SITES_MOL - n_s) - params.k_dis_s * n_s;
  const flux_b_to_s = params.k_seg_s * n_b * Math.max(0.0, 1.0 - n_s / N_SITES_MOL);

  const dn_s = flux_e_to_s + flux_b_to_s;
  const dn_e = -flux_e_to_s;
  const dn_b = -flux_b_to_s;
  const d_ecsa = params.k_etch_L_mol_s * c_e * Math.max(0.0, ecsaMax - ecsa);
  return [dn_s, dn_e, dn_b, d_ecsa];
}

function evalJacobian(y: number[], params: PhysicalEnvironmentParameters): number[][] {
  const ecsaMax = Math.max(1.0, params.ecsa_max);
  const n_s = clip(y[0], 0.0, N_SITES_MOL);
  const n_e = Math.max(0.0, y[1]);
  const n_b = Math.max(0.0, y[2]);
  const ecsa = clip(y[3], 1.0, ecsaMax);
  const c_e = n_e / V_ELEC_L;

  const dFes_dns = -params.k_up_L_mol_s * c_e - params.k_dis_s;
  const dFes_dne = (params.k_up_L_mol_s / V_ELEC_L) * (N_SITES_MOL - n_s);
  const dFbs_dns = n_s < N_SITES_MOL ? -(params.k_seg_s * n_b) / N_SITES_MOL : 0.0;
  const dFbs_dnb = params.k_seg_s * Math.max(0.0, 1.0 - n_s / N_SITES_MOL);

  const dEcsa_dne = ecsa < ecsaMax ? (params.k_etch_L_mol_s / V_ELEC_L) * (ecsaMax - ecsa) : 0.0;
  const dEcsa_decsa = ecsa < ecsaMax ? -params.k_etch_L_mol_s * c_e : 0.0;

  return [
    [dFes_dns + dFbs_dns, dFes_dne, dFbs_dnb, 0.0],
    [-dFes_dns, -dFes_dne, 0.0, 0.0],
    [-dFbs_dns, 0.0, -dFbs_dnb, 0.0],
    [0.0, dEcsa_dne, 0.0, dEcsa_decsa],
  ];
}

export class NumericalIntegrationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "NumericalIntegrationError";
  }
}

function solveImplicitStage(
  rhsBase: number[],
  alphaH: number,
  yInit: number[],
  params: PhysicalEnvironmentParameters
): { y: number[]; f: [number, number, number, number]; converged: boolean } {
  const y = [...yInit];
  for (let iter = 0; iter < 12; iter += 1) {
    const f = evalRhs(y, params);
    const G = [
      y[0] - alphaH * f[0] - rhsBase[0],
      y[1] - alphaH * f[1] - rhsBase[1],
      y[2] - alphaH * f[2] - rhsBase[2],
      y[3] - alphaH * f[3] - rhsBase[3],
    ];
    const J = evalJacobian(y, params);
    const M = [
      [1 - alphaH * J[0][0], -alphaH * J[0][1], -alphaH * J[0][2], -alphaH * J[0][3]],
      [-alphaH * J[1][0], 1 - alphaH * J[1][1], -alphaH * J[1][2], -alphaH * J[1][3]],
      [-alphaH * J[2][0], -alphaH * J[2][1], 1 - alphaH * J[2][2], -alphaH * J[2][3]],
      [-alphaH * J[3][0], -alphaH * J[3][1], -alphaH * J[3][2], 1 - alphaH * J[3][3]],
    ];
    const delta = solveLinear4x4(M, [-G[0], -G[1], -G[2], -G[3]]);
    if (!delta) {
      return { y, f, converged: false };
    }
    let errNorm = 0.0;
    for (let i = 0; i < 4; i += 1) {
      if (!Number.isFinite(delta[i])) {
        return { y, f, converged: false };
      }
      y[i] += delta[i];
      if (!Number.isFinite(y[i])) {
        return { y, f, converged: false };
      }
      const scale = 1e-16 + 1e-12 * Math.max(Math.abs(y[i]), Math.abs(yInit[i]));
      errNorm += (delta[i] / scale) ** 2;
    }
    if (Math.sqrt(errNorm / 4) < 1.0) {
      return { y, f: evalRhs(y, params), converged: true };
    }
  }
  return { y, f: evalRhs(y, params), converged: false };
}

/**
 * Adaptive L-stable TR-BDF2 stiff ODE integrator matching scipy Radau accuracy
 * and conserving total Fe (n_surf + n_elec + n_bulk) to machine precision.
 */
export function integrateCoupledStage(input: {
  params: PhysicalEnvironmentParameters;
  n_surf_0: number;
  n_elec_0: number;
  n_bulk_0: number;
  ecsa_0: number;
  duration_s: number;
  maxSteps?: number;
}): { n_surf: number; n_elec: number; n_bulk: number; ecsa_ratio: number; mass_err: number } {
  const { params, n_surf_0, n_elec_0, n_bulk_0, ecsa_0, duration_s, maxSteps = 50000 } = input;
  if (
    !Number.isFinite(duration_s) ||
    duration_s < 0 ||
    !Number.isFinite(n_surf_0) ||
    !Number.isFinite(n_elec_0) ||
    !Number.isFinite(n_bulk_0) ||
    !Number.isFinite(ecsa_0)
  ) {
    throw new NumericalIntegrationError(
      "ODE integration received invalid non-finite or negative initial conditions or duration."
    );
  }
  const tEnd = Math.max(duration_s, 1.0);
  const initialTotal = n_surf_0 + n_elec_0 + n_bulk_0;
  const ecsaMax = Math.max(1.0, params.ecsa_max);

  const gamma = 2.0 - Math.SQRT2;
  const d = (1.0 - gamma) / (2.0 - gamma);
  const w1 = 1.0 / (gamma * (2.0 - gamma));
  const w0 = -((1.0 - gamma) ** 2) / (gamma * (2.0 - gamma));
  const rtol = 1e-9;
  const atol = [1e-16, 1e-16, 1e-16, 1e-12];

  let t = 0.0;
  let y = [n_surf_0, n_elec_0, n_bulk_0, ecsa_0];
  let f0 = evalRhs(y, params);
  let h = Math.min(tEnd * 0.01, 1.0);
  let steps = 0;

  while (t < tEnd && steps < maxSteps) {
    steps += 1;
    if (t + h > tEnd) h = tEnd - t;
    if (!Number.isFinite(h) || h <= 0 || t + h <= t) {
      throw new NumericalIntegrationError(
        `ODE integration step size underflowed at t=${t}s before reaching horizon tEnd=${tEnd}s.`
      );
    }

    const alpha1 = (gamma * h) / 2.0;
    const rhs1 = [
      y[0] + alpha1 * f0[0],
      y[1] + alpha1 * f0[1],
      y[2] + alpha1 * f0[2],
      y[3] + alpha1 * f0[3],
    ];
    const pred1 = [
      y[0] + gamma * h * f0[0],
      y[1] + gamma * h * f0[1],
      y[2] + gamma * h * f0[2],
      y[3] + gamma * h * f0[3],
    ];
    const s1 = solveImplicitStage(rhs1, alpha1, pred1, params);
    if (!s1.converged) {
      h *= 0.25;
      if (h < 1e-12) {
        throw new NumericalIntegrationError(
          `TR-BDF2 stage 1 failed to converge at t=${t}s (step collapsed below 1e-12s before horizon ${tEnd}s).`
        );
      }
      continue;
    }

    const alpha2 = d * h;
    const rhs2 = [
      w1 * s1.y[0] + w0 * y[0],
      w1 * s1.y[1] + w0 * y[1],
      w1 * s1.y[2] + w0 * y[2],
      w1 * s1.y[3] + w0 * y[3],
    ];
    const s2 = solveImplicitStage(rhs2, alpha2, s1.y, params);
    if (!s2.converged) {
      h *= 0.25;
      if (h < 1e-12) {
        throw new NumericalIntegrationError(
          `TR-BDF2 stage 2 failed to converge at t=${t}s (step collapsed below 1e-12s before horizon ${tEnd}s).`
        );
      }
      continue;
    }

    // Embedded error estimate (Bank et al. 1985)
    const errFactor = (2.0 * (1.0 - gamma) * h) / 3.0;
    let errSq = 0.0;
    for (let i = 0; i < 4; i += 1) {
      const e_i =
        errFactor *
        (f0[i] / gamma - s1.f[i] / (gamma * (1.0 - gamma)) + s2.f[i] / (1.0 - gamma));
      const tol_i = atol[i] + rtol * Math.max(Math.abs(y[i]), Math.abs(s2.y[i]));
      errSq += (e_i / tol_i) ** 2;
    }
    const errNorm = Math.sqrt(errSq / 4.0);

    if (!Number.isFinite(errNorm)) {
      throw new NumericalIntegrationError(
        `ODE error norm became non-finite at t=${t}s before reaching horizon tEnd=${tEnd}s.`
      );
    }

    if (errNorm <= 1.0 || h <= 1e-11) {
      if (s2.y.some((val) => !Number.isFinite(val))) {
        throw new NumericalIntegrationError(
          `ODE state became non-finite at t=${t}s before reaching horizon tEnd=${tEnd}s.`
        );
      }
      t += h;
      y = s2.y;
      f0 = s2.f;
      const factor = errNorm === 0 ? 4.0 : Math.min(4.0, Math.max(0.2, 0.9 * errNorm ** (-1 / 3)));
      h = Math.min(tEnd - t || h, h * factor);
      if (h <= 0 && t < tEnd) h = Math.min(tEnd - t, 1e-6);
    } else {
      const factor = Math.max(0.1, Math.min(0.5, 0.9 * errNorm ** (-1 / 3)));
      h *= factor;
      if (h < 1e-12) {
        throw new NumericalIntegrationError(
          `ODE step size rejected below 1e-12s at t=${t}s before reaching horizon tEnd=${tEnd}s.`
        );
      }
    }
  }

  const horizonTol = 1e-9 * Math.max(1.0, tEnd);
  if (!Number.isFinite(t) || t < tEnd - horizonTol) {
    throw new NumericalIntegrationError(
      `TR-BDF2 ODE integration failed to reach requested time horizon tEnd=${tEnd}s: stopped at t=${t}s after ${steps} step(s).`
    );
  }

  const n_s_f = clip(y[0], 0.0, N_SITES_MOL);
  const n_e_f = Math.max(0.0, y[1]);
  const n_b_f = Math.max(0.0, y[2]);
  const ecsa_f = clip(y[3], 1.0, ecsaMax);
  const mass_err = Math.abs(n_s_f + n_e_f + n_b_f - initialTotal);
  return {
    n_surf: n_s_f,
    n_elec: n_e_f,
    n_bulk: n_b_f,
    ecsa_ratio: ecsa_f,
    mass_err,
  };
}

function brentq(fn: (x: number) => number, a: number, b: number, xtol = 1e-10, maxIter = 120): number {
  let xa = a;
  let xb = b;
  let fa = fn(xa);
  let fb = fn(xb);
  if (fa === 0) return xa;
  if (fb === 0) return xb;
  if (fa * fb > 0) {
    throw new Error(`brentq root not bracketed: f(${xa})=${fa}, f(${xb})=${fb}`);
  }
  let xc = xa;
  let fc = fa;
  let d = xb - xa;
  let e = d;

  for (let iter = 0; iter < maxIter; iter += 1) {
    if (fb * fc > 0) {
      xc = xa;
      fc = fa;
      d = xb - xa;
      e = d;
    }
    if (Math.abs(fc) < Math.abs(fb)) {
      xa = xb;
      xb = xc;
      xc = xa;
      fa = fb;
      fb = fc;
      fc = fa;
    }
    const tol = 2.0 * 2.220446049250313e-16 * Math.abs(xb) + 0.5 * xtol;
    const xm = 0.5 * (xc - xb);
    if (Math.abs(xm) <= tol || fb === 0.0) {
      return xb;
    }
    if (Math.abs(e) >= tol && Math.abs(fa) > Math.abs(fb)) {
      const s = fb / fa;
      let p: number;
      let q: number;
      if (xa === xc) {
        p = 2.0 * xm * s;
        q = 1.0 - s;
      } else {
        const q1 = fa / fc;
        const r = fb / fc;
        p = s * (2.0 * xm * q1 * (q1 - r) - (xb - xa) * (r - 1.0));
        q = (q1 - 1.0) * (r - 1.0) * (s - 1.0);
      }
      if (p > 0) q = -q;
      p = Math.abs(p);
      const min1 = 3.0 * xm * q - Math.abs(tol * q);
      const min2 = Math.abs(e * q);
      if (2.0 * p < (min1 < min2 ? min1 : min2)) {
        e = d;
        d = p / q;
      } else {
        d = xm;
        e = d;
      }
    } else {
      d = xm;
      e = d;
    }
    xa = xb;
    fa = fb;
    if (Math.abs(d) > tol) {
      xb += d;
    } else {
      xb += xm >= 0 ? tol : -tol;
    }
    fb = fn(xb);
  }
  throw new NumericalIntegrationError(`brentq failed to converge within ${maxIter} iterations.`);
}

export function solveOerElectrochemistry(input: {
  params: PhysicalEnvironmentParameters;
  theta_fe: number;
  prep_fe_frac: number;
  ecsa_ratio: number;
}): {
  j_oer_mA_cm2: number;
  j_par_mA_cm2: number;
  raw_current_mA_cm2: number;
  faradaic_efficiency: number;
  o2_rate_geom_nmol_s_cm2: number;
  o2_rate_ecsa_norm_nmol_s_cm2: number;
} {
  const { params, theta_fe, prep_fe_frac, ecsa_ratio } = input;
  const logGain = params.gain_surf_dec * theta_fe + params.gain_prep_dec * prep_fe_frac;
  const j0Eff = J0_BASE_MA_CM2 * 10.0 ** logGain;
  const jPar = Math.max(0.0, params.parasite_j_mA_cm2_per_prep * prep_fe_frac);

  const residual = (jOer: number): number => {
    const jTotal = jOer + jPar;
    const etaAct = TAFEL_SLOPE_V_DEC * Math.log10(Math.max(jOer / (ecsa_ratio * j0Eff), 1e-15));
    const etaOhm = jTotal * 1e-3 * R_OHM_OHM_CM2;
    return etaAct + etaOhm - (E_APPLIED_V - E_REV_OER_V);
  };

  const jOerTrue = brentq(residual, 1e-9, 500.0, 1e-10);
  const jTotalTrue = jOerTrue + jPar;
  const feTrue = jOerTrue / Math.max(jTotalTrue, 1e-12);
  const o2Geom = ((jOerTrue * 1e-3) / (4.0 * FARADAY_C_PER_MOL)) * 1e9;
  const o2Ecsa = o2Geom / Math.max(ecsa_ratio, 1e-6);

  return {
    j_oer_mA_cm2: jOerTrue,
    j_par_mA_cm2: jPar,
    raw_current_mA_cm2: jTotalTrue,
    faradaic_efficiency: feTrue,
    o2_rate_geom_nmol_s_cm2: o2Geom,
    o2_rate_ecsa_norm_nmol_s_cm2: o2Ecsa,
  };
}

class SeededRng {
  private state: number;

  constructor(seed: number) {
    this.state = seed >>> 0 || 1;
  }

  getState(): number {
    return this.state;
  }

  setState(s: number): void {
    this.state = s >>> 0 || 1;
  }

  uniform(): number {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  normal(mean = 0.0, std = 1.0): number {
    const u1 = Math.max(this.uniform(), 1e-12);
    const u2 = this.uniform();
    const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    return mean + std * z0;
  }
}

export class NiFeSimulatorProvider implements EvidenceProvider {
  readonly providerType = "simulator" as const;
  readonly scenarioId: string | null;
  private readonly stateKey: string;
  private readonly params: PhysicalEnvironmentParameters;
  private rng: SeededRng;
  private state: CampaignPhysicsState;
  private stateStore: SimulatorStateStore | null;
  private campaignId: string | null;

  constructor(
    scenarioIdOrOptions:
      | string
      | {
          sampledEnvironment: RevealedEnvironment;
          stateStore?: SimulatorStateStore | null;
          campaignId?: string | null;
        },
    seed = 42,
    options?: {
      stateStore?: SimulatorStateStore | null;
      campaignId?: string | null;
    }
  ) {
    let resolvedSeed: number;
    let resolvedOptions: { stateStore?: SimulatorStateStore | null; campaignId?: string | null } | undefined;

    if (typeof scenarioIdOrOptions === "string") {
      if (!(scenarioIdOrOptions in HIDDEN_SCENARIOS)) {
        throw new Error(
          `Unknown scenario_id '${scenarioIdOrOptions}'. Valid options: ${Object.keys(HIDDEN_SCENARIOS).sort().join(", ")}`
        );
      }
      this.scenarioId = scenarioIdOrOptions;
      this.stateKey = scenarioIdOrOptions;
      const sc = HIDDEN_SCENARIOS[scenarioIdOrOptions];
      this.params = Object.freeze({
        k_up_L_mol_s: sc.k_up_L_mol_s,
        k_dis_s: sc.k_dis_s,
        k_seg_s: sc.k_seg_s,
        gain_surf_dec: sc.gain_surf_dec,
        gain_prep_dec: sc.gain_prep_dec,
        parasite_j_mA_cm2_per_prep: sc.parasite_j_mA_cm2_per_prep,
        carryover_fraction: sc.carryover_fraction,
        initial_working_cell_fe_uM: sc.initial_working_cell_fe_uM,
        k_etch_L_mol_s: sc.k_etch_L_mol_s,
        ecsa_max: sc.ecsa_max,
        drift_o2_per_run: sc.drift_o2_per_run,
        noise_scale: sc.noise_scale,
      });
      resolvedSeed = seed;
      resolvedOptions = options;
    } else {
      const env = scenarioIdOrOptions.sampledEnvironment;
      this.scenarioId = null;
      this.stateKey = `sampled:${env.seed}`;
      this.params = Object.freeze({ ...env.parameters });
      // Derive an independent measurement-noise PRNG stream deterministically from env.seed
      resolvedSeed = (env.seed ^ 0x9e3779b9) >>> 0 || 1;
      resolvedOptions = scenarioIdOrOptions;
    }

    this.rng = new SeededRng(resolvedSeed);
    this.stateStore = resolvedOptions?.stateStore ?? null;
    this.campaignId = resolvedOptions?.campaignId ?? null;

    this.state = {
      total_fe_introduced_mol: 0.0,
      total_fe_removed_in_waste_mol: 0.0,
      last_conservation_error_mol: 0.0,
      run_counter: 0,
      last_n_surf_mol: 0.0,
      last_n_elec_mol: 0.0,
      last_n_bulk_mol: 0.0,
      last_ecsa_ratio: 1.0,
      cells: {
        working_cell: {
          cell_id: "working_cell",
          residual_fe_mol: this.params.initial_working_cell_fe_uM * 1e-6 * V_ELEC_L,
          runs_completed: 0,
          last_cleaned: this.params.initial_working_cell_fe_uM === 0.0,
        },
      },
    };

    if (this.stateStore && this.campaignId) {
      const saved = this.stateStore.loadState(this.campaignId);
      if (saved && saved.scenario_id === this.stateKey) {
        this.loadState(saved.state);
      }
    }
  }

  static fromSampledEnvironment(
    sampledEnvironment: RevealedEnvironment,
    options?: {
      stateStore?: SimulatorStateStore | null;
      campaignId?: string | null;
    }
  ): NiFeSimulatorProvider {
    return new NiFeSimulatorProvider({
      sampledEnvironment,
      stateStore: options?.stateStore,
      campaignId: options?.campaignId,
    });
  }

  getFrozenParameters(): PhysicalEnvironmentParameters {
    return { ...this.params };
  }

  exportState(): Record<string, unknown> {
    return {
      total_fe_introduced_mol: this.state.total_fe_introduced_mol,
      total_fe_removed_in_waste_mol: this.state.total_fe_removed_in_waste_mol,
      last_conservation_error_mol: this.state.last_conservation_error_mol,
      run_counter: this.state.run_counter,
      last_n_surf_mol: this.state.last_n_surf_mol,
      last_n_elec_mol: this.state.last_n_elec_mol,
      last_n_bulk_mol: this.state.last_n_bulk_mol,
      last_ecsa_ratio: this.state.last_ecsa_ratio,
      cells: structuredClone(this.state.cells),
      rng_state: this.rng.getState(),
    };
  }

  loadState(data: Record<string, unknown>): void {
    this.state = {
      total_fe_introduced_mol: Number(data.total_fe_introduced_mol ?? 0),
      total_fe_removed_in_waste_mol: Number(data.total_fe_removed_in_waste_mol ?? 0),
      last_conservation_error_mol: Number(data.last_conservation_error_mol ?? 0),
      run_counter: Number(data.run_counter ?? 0),
      last_n_surf_mol: Number(data.last_n_surf_mol ?? 0),
      last_n_elec_mol: Number(data.last_n_elec_mol ?? 0),
      last_n_bulk_mol: Number(data.last_n_bulk_mol ?? 0),
      last_ecsa_ratio: Number(data.last_ecsa_ratio ?? 1),
      cells: structuredClone((data.cells as Record<string, CellHiddenState>) ?? {}),
    };
    if (typeof data.rng_state === "number") {
      this.rng.setState(data.rng_state);
    }
  }

  getMassBalanceSnapshot(): Record<string, number> {
    return {
      total_fe_introduced_mol: this.state.total_fe_introduced_mol,
      total_fe_removed_in_waste_mol: this.state.total_fe_removed_in_waste_mol,
      last_n_surf_mol: this.state.last_n_surf_mol,
      last_n_elec_mol: this.state.last_n_elec_mol,
      last_n_bulk_mol: this.state.last_n_bulk_mol,
      last_conservation_error_mol: this.state.last_conservation_error_mol,
    };
  }

  private getOrCreateCell(cellKey: string): CellHiddenState {
    if (!this.state.cells[cellKey]) {
      this.state.cells[cellKey] = {
        cell_id: cellKey,
        residual_fe_mol: 0.0,
        runs_completed: 0,
        last_cleaned: true,
      };
    }
    return this.state.cells[cellKey];
  }

  execute(command: BlindExecutionCommand): EvidenceRecord {
    validateBlindCommand(command);

    if (command.observable_name === "overpotential_margin_V") {
      const margin = Math.round((E_APPLIED_V - E_REV_OER_V) * 10000) / 10000;
      return createEvidenceRecord({
        evidence_id: newId("ev"),
        campaign_id: command.campaign_id,
        request_id: command.request_id,
        provider_type: this.providerType,
        origin_type: "synthetic",
        source_locator: "analytical://thermodynamics/oer_margin",
        sample_id: command.sample_id,
        batch_id: command.batch_id,
        cell_id: command.cell_id,
        run_order: command.run_order,
        operating_conditions: { E_applied_V_vs_RHE: E_APPLIED_V, E_rev_OER_V: E_REV_OER_V },
        observable_name: "overpotential_margin_V",
        observable_value: margin,
        observable_unit: "V",
        baseline_value: 0.32,
        uncertainty: 0.005,
        control_passed: margin > 0.0,
        is_control: command.is_control,
        is_reference_or_blank: command.is_reference_or_blank,
        controls_required: [...command.controls_required],
        is_proxy_only: false,
        non_negative_observable: false,
        limitations: ["Analytical check confirms thermodynamic feasibility only; does not resolve mechanism."],
        assumptions_note: "Standard reversible OER potential 1.23 V vs RHE.",
        raw_metadata: { ode_mass_balance_error_mol: 0.0 },
      });
    }

    const p = this.params;
    const ip = command.intervention_params;

    const prepFeFrac = clip(Number(ip.prep_fe_frac ?? 0.0), 0.0, 0.5);
    const elecFeUm = Math.max(0.0, Number(ip.electrolyte_fe_uM ?? 0.01));
    const transferToClean = Boolean(ip.transfer_to_clean ?? false);
    const tCondS = Math.max(60.0, Number(ip.conditioning_time_s ?? 3600.0));
    const tTransferS = Math.max(60.0, Number(ip.transfer_duration_s ?? 3600.0));
    const cellRole = String(ip.cell_role ?? command.cell_id ?? "working_cell");
    const acidClean = Boolean(ip.rigorous_acid_clean ?? false);
    const condCellRole = String(
      ip.conditioning_cell_role ?? (transferToClean ? "working_cell" : cellRole)
    );
    const acidCleanCondCell = Boolean(ip.acid_clean_conditioning_cell ?? !transferToClean);

    const condCell = this.getOrCreateCell(condCellRole);
    if (acidClean && acidCleanCondCell) {
      this.state.total_fe_removed_in_waste_mol += condCell.residual_fe_mol * 0.995;
      condCell.residual_fe_mol *= 0.005;
      condCell.last_cleaned = true;
    }

    const nBulk0 = prepFeFrac * BULK_CAPACITY_MOL;
    const nSurf0 = 0.01 * prepFeFrac * N_SITES_MOL;
    const nElecSpike = elecFeUm * 1e-6 * V_ELEC_L;
    const nElec0 = nElecSpike + condCell.residual_fe_mol;
    const ecsa0 = 1.0;

    this.state.total_fe_introduced_mol += nBulk0 + nSurf0 + nElecSpike;

    const stage1 = integrateCoupledStage({
      params: p,
      n_surf_0: nSurf0,
      n_elec_0: nElec0,
      n_bulk_0: nBulk0,
      ecsa_0: ecsa0,
      duration_s: tCondS,
    });

    let nS = stage1.n_surf;
    let nE = stage1.n_elec;
    let nB = stage1.n_bulk;
    let ecsa = stage1.ecsa_ratio;
    let maxErr = stage1.mass_err;

    const retainedCarryover = nE * p.carryover_fraction;
    condCell.residual_fe_mol = retainedCarryover;
    condCell.runs_completed += 1;
    condCell.last_cleaned = false;
    this.state.total_fe_removed_in_waste_mol += Math.max(0.0, nE - retainedCarryover);

    let activeCell = condCell;

    if (transferToClean) {
      const xferCell = this.getOrCreateCell(cellRole || "clean_transfer_cell");
      if (acidClean) {
        this.state.total_fe_removed_in_waste_mol += xferCell.residual_fe_mol * 0.995;
        xferCell.residual_fe_mol *= 0.005;
        xferCell.last_cleaned = true;
      }
      const freshCleanFe = 0.01 * 1e-6 * V_ELEC_L;
      this.state.total_fe_introduced_mol += freshCleanFe;
      const nEXfer0 = freshCleanFe + xferCell.residual_fe_mol;

      const stage2 = integrateCoupledStage({
        params: p,
        n_surf_0: nS,
        n_elec_0: nEXfer0,
        n_bulk_0: nB,
        ecsa_0: ecsa,
        duration_s: tTransferS,
      });

      nS = stage2.n_surf;
      nE = stage2.n_elec;
      nB = stage2.n_bulk;
      ecsa = stage2.ecsa_ratio;
      maxErr = Math.max(maxErr, stage2.mass_err);

      const xferRetained = nE * p.carryover_fraction * (acidClean ? 0.05 : 1.0);
      xferCell.residual_fe_mol = xferRetained;
      xferCell.runs_completed += 1;
      xferCell.last_cleaned = acidClean;
      this.state.total_fe_removed_in_waste_mol += Math.max(0.0, nE - xferRetained);
      activeCell = xferCell;
    }

    this.state.run_counter += 1;
    this.state.last_n_surf_mol = nS;
    this.state.last_n_elec_mol = nE;
    this.state.last_n_bulk_mol = nB;
    this.state.last_ecsa_ratio = ecsa;
    this.state.last_conservation_error_mol = maxErr;

    const thetaFe = clip(nS / N_SITES_MOL, 0.0, 1.0);
    const cElecUm = (nE / V_ELEC_L) * 1e6;

    const eMetrics = solveOerElectrochemistry({
      params: p,
      theta_fe: thetaFe,
      prep_fe_frac: prepFeFrac,
      ecsa_ratio: ecsa,
    });

    const driftO2 = p.drift_o2_per_run * (this.state.run_counter - 1);
    const obsSpecs: Record<string, [number, number, number]> = {
      o2_rate_geom_nmol_s_cm2: [eMetrics.o2_rate_geom_nmol_s_cm2 + driftO2, 0.45 * p.noise_scale, 0.4],
      raw_current_mA_cm2: [eMetrics.raw_current_mA_cm2 + driftO2 * 0.35, 0.35 * p.noise_scale, 0.1],
      faradaic_efficiency: [eMetrics.faradaic_efficiency, 0.025 * p.noise_scale, 0.01],
      surface_fe_fraction: [thetaFe, 0.02 * p.noise_scale, 0.02],
      electrolyte_fe_uM: [cElecUm, 0.03 * p.noise_scale, 0.05],
      ecsa_ratio: [ecsa, 0.08 * p.noise_scale, 0.1],
      o2_rate_ecsa_norm_nmol_s_cm2: [eMetrics.o2_rate_ecsa_norm_nmol_s_cm2, 0.65 * p.noise_scale, 0.4],
    };

    const spec = obsSpecs[command.observable_name];
    if (!spec) {
      throw new Error(`Simulator does not implement observable '${command.observable_name}'`);
    }

    const [trueVal, sigma, lod] = spec;
    let noisyVal = trueVal + this.rng.normal(0.0, sigma);
    if (command.observable_name === "faradaic_efficiency") {
      noisyVal = clip(noisyVal, 0.0, 1.0);
    } else {
      noisyVal = Math.max(0.0, noisyVal);
    }

    const belowLod = noisyVal < lod;
    const reportedVal = belowLod ? 0.0 : Math.round(noisyVal * 10000) / 10000;

    const baselineVal = BARE_NI_BASELINE_OBSERVABLES[command.observable_name] ?? null;
    const qualityFlags: string[] = [];
    let controlPassed: boolean | null = null;

    if (command.is_reference_or_blank) {
      if (baselineVal === null) {
        throw new Error(`Missing baseline reference for ${command.observable_name}`);
      }
      if (Math.abs(reportedVal - baselineVal) > command.decision_delta) {
        controlPassed = false;
        qualityFlags.push("reference_control_failed_anomaly_detected");
      } else {
        controlPassed = true;
      }
    }

    if (belowLod) {
      qualityFlags.push("below_detection_limit");
    }
    if (Math.abs(driftO2) > 0.8) {
      qualityFlags.push("instrumental_drift_present");
    }

    const precursorRecipe: Record<string, unknown> = {
      prep_fe_frac_nominal: prepFeFrac,
      added_electrolyte_fe_uM_nominal: elecFeUm,
      transfer_to_clean: transferToClean,
      rigorous_acid_clean_requested: acidClean,
    };
    const measuredState: Record<string, unknown> = {
      note: "Only the requested observable is measured in this run; unrequested state variables remain hidden unless separately assayed.",
      [command.observable_name]: reportedVal,
      below_lod: belowLod,
    };
    const limitations: string[] = [
      "SYNTHETIC SIMULATION: generated by simplified 1D ODE/Tafel model, not real lab or DFT data.",
    ];
    if (command.observable_name === "raw_current_mA_cm2") {
      limitations.push("Raw current mixes OER and parasitic side reactions; verify with gas/FE.");
    }
    if (command.observable_name === "electrolyte_fe_uM" && belowLod) {
      limitations.push("Signal below ICP-MS LOD (0.05 uM) does not prove zero dissolution or exchange.");
    }
    if (command.observable_name === "surface_fe_fraction") {
      limitations.push("Surface-averaged Fe fraction does not identify active-site geometry or ECSA.");
    }
    if (command.observable_name === "o2_rate_geom_nmol_s_cm2") {
      limitations.push("Geometric O2 rate does not separate intrinsic site activity from surface-area changes.");
    }

    if (this.stateStore && this.campaignId) {
      this.stateStore.saveState(this.campaignId, this.stateKey, this.exportState());
    }

    return createEvidenceRecord({
      evidence_id: newId("ev"),
      campaign_id: command.campaign_id,
      request_id: command.request_id,
      provider_type: this.providerType,
      origin_type: "synthetic",
      source_locator: `simulator://ni_fe_ode/run_${this.state.run_counter}`,
      sample_id: command.sample_id,
      batch_id: command.batch_id,
      cell_id: activeCell.cell_id,
      run_order: command.run_order,
      precursor_recipe: precursorRecipe,
      measured_state: measuredState,
      operating_conditions: {
        E_applied_V_vs_RHE: E_APPLIED_V,
        conditioning_time_s: tCondS,
        transfer_to_clean: transferToClean,
        cell_role: cellRole,
        rigorous_acid_clean: acidClean,
        electrolyte_volume_L: V_ELEC_L,
      },
      observable_name: command.observable_name,
      observable_value: reportedVal,
      observable_unit: command.observable_unit,
      baseline_value: baselineVal,
      uncertainty: Math.round(sigma * 10000) / 10000,
      detection_limit: lod,
      below_lod: belowLod,
      control_passed: controlPassed,
      actual_cost: 0.0,
      actual_duration_hr: 0.0,
      is_control: command.is_control,
      is_reference_or_blank: command.is_reference_or_blank,
      controls_required: [...command.controls_required],
      is_proxy_only: command.is_proxy_only,
      non_negative_observable: command.non_negative_observable,
      quality_flags: qualityFlags,
      limitations,
      assumptions_note:
        "Simplified reversible Fe uptake/dissolution ODE (TR-BDF2, mass-conserving), Tafel kinetics + ohmic drop (b=60 mV/dec, R=2 Ohm cm^2), Faraday's law (4 e-/O2), Gaussian noise, LOD clipping, and hidden cell carryover memory.",
      raw_metadata: {
        ode_mass_balance_error_mol: maxErr,
        simulator_seed_active: true,
        scenario_disclosed_to_agent: false,
      },
    });
  }
}
