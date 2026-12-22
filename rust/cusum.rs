#![cfg_attr(not(test), no_std)]
// SPDX-FileCopyrightText: 2026 Collectif LICHEN
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Détection séquentielle par CUSUM auto-modéré sous budget mémoire < 1 Ko RAM.
//!
//! Conception `no_std`-compatible, zéro allocation dynamique, état compact sur pile.
//! Inclut : (1) version flottante `f64`, (2) version virgule fixe `Q16.16` sans FPU,
//! et (3) couplage réfractaire + hystérésis adaptative pour événements de durée variable.

/// Configuration du détecteur CUSUM auto-modéré.
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveCusumConfig {
    /// Taux d'apprentissage nominal EWMA pour la moyenne et la variance de référence.
    pub alpha_base: f64,
    /// Paramètre de dérive (slack) exprimé en écarts-types.
    pub k_drift: f64,
    /// Seuil de décision CUSUM exprimé en écarts-types.
    pub h_threshold: f64,
    /// Plancher d'écart-type pour éviter toute division par zéro.
    pub min_std: f64,
    /// Nombre de pas de modération (cooldown) après une alarme.
    pub cooldown_steps: u32,
    /// Facteur d'auto-modération de la ligne de base face aux valeurs extrêmes.
    pub moderation_gamma: f64,
}

impl Default for AdaptiveCusumConfig {
    fn default() -> Self {
        Self {
            alpha_base: 0.02,
            k_drift: 0.5,
            h_threshold: 5.0,
            min_std: 1e-6,
            cooldown_steps: 8,
            moderation_gamma: 1.0,
        }
    }
}

/// État interne compact du détecteur CUSUM auto-modéré (< 64 octets RAM).
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveCusumState {
    pub mean_est: f64,
    pub var_est: f64,
    pub g_pos: f64,
    pub g_neg: f64,
    pub steps: u64,
    pub cooldown_remaining: u32,
    pub initialized: bool,
}

impl Default for AdaptiveCusumState {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveCusumState {
    pub const fn new() -> Self {
        Self {
            mean_est: 0.0,
            var_est: 1.0,
            g_pos: 0.0,
            g_neg: 0.0,
            steps: 0,
            cooldown_remaining: 0,
            initialized: false,
        }
    }
}

/// Sortie d'un pas séquentiel de CUSUM auto-modéré.
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveCusumOutput {
    pub alarm: bool,
    pub z_score: f64,
    pub g_pos: f64,
    pub g_neg: f64,
}

/// Exécute un pas séquentiel de CUSUM auto-modéré sur l'échantillon `x`.
///
/// L'auto-modération combine :
/// 1. Une pondération inversement proportionnelle à `1 + gamma * z^2` sur la mise à jour
///    de la ligne de base, évitant qu'une anomalie soutenue n'empoisonne la référence.
/// 2. Une fenêtre réfractaire (`cooldown_steps`) après alarme pour éviter les rafales.
pub fn adaptive_cusum_step(
    state: &mut AdaptiveCusumState,
    x: f64,
    cfg: &AdaptiveCusumConfig,
) -> AdaptiveCusumOutput {
    if !x.is_finite() {
        return AdaptiveCusumOutput {
            alarm: false,
            z_score: 0.0,
            g_pos: state.g_pos,
            g_neg: state.g_neg,
        };
    }

    let min_var = cfg.min_std * cfg.min_std;
    if !state.initialized {
        state.mean_est = x;
        state.var_est = min_var.max(1e-12);
        state.initialized = true;
        state.steps = 1;
        return AdaptiveCusumOutput {
            alarm: false,
            z_score: 0.0,
            g_pos: 0.0,
            g_neg: 0.0,
        };
    }

    let std_est = state.var_est.sqrt().max(cfg.min_std);
    let z = (x - state.mean_est) / std_est;

    state.g_pos = (state.g_pos + z - cfg.k_drift).max(0.0);
    state.g_neg = (state.g_neg - z - cfg.k_drift).max(0.0);

    let raw_alarm = state.g_pos > cfg.h_threshold || state.g_neg > cfg.h_threshold;
    let alarm = if state.cooldown_remaining > 0 {
        state.cooldown_remaining -= 1;
        state.g_pos = 0.0;
        state.g_neg = 0.0;
        false
    } else if raw_alarm {
        state.cooldown_remaining = cfg.cooldown_steps;
        state.g_pos = 0.0;
        state.g_neg = 0.0;
        true
    } else {
        false
    };

    // Mise à jour auto-modérée de la ligne de base : les forts z-scores sont atténués.
    let alpha_eff = (cfg.alpha_base / (1.0 + cfg.moderation_gamma * z * z)).clamp(0.0, 1.0);
    let delta = x - state.mean_est;
    state.mean_est += alpha_eff * delta;
    let new_delta = x - state.mean_est;
    state.var_est = ((1.0 - alpha_eff) * state.var_est + alpha_eff * delta * new_delta).max(min_var);
    state.steps = state.steps.saturating_add(1);

    AdaptiveCusumOutput {
        alarm,
        z_score: z,
        g_pos: state.g_pos,
        g_neg: state.g_neg,
    }
}

// ============================================================================
// 2. Quantification virgule fixe Q16.16 (zéro FPU, no_std)
// ============================================================================

pub const Q16_SHIFT: i32 = 16;
pub const Q16_ONE: i32 = 1 << Q16_SHIFT;

#[inline]
pub const fn q16_from_int(v: i32) -> i32 {
    v.saturating_mul(Q16_ONE)
}

#[inline]
pub const fn q16_mul(a: i32, b: i32) -> i32 {
    let prod = (a as i64) * (b as i64);
    let shifted = prod >> Q16_SHIFT;
    if shifted > i32::MAX as i64 {
        i32::MAX
    } else if shifted < i32::MIN as i64 {
        i32::MIN
    } else {
        shifted as i32
    }
}

#[inline]
pub const fn q16_div(a: i32, b: i32) -> i32 {
    if b == 0 {
        return if a >= 0 { i32::MAX } else { i32::MIN };
    }
    let num = (a as i64) << Q16_SHIFT;
    let q = num / (b as i64);
    if q > i32::MAX as i64 {
        i32::MAX
    } else if q < i32::MIN as i64 {
        i32::MIN
    } else {
        q as i32
    }
}

/// Racine carrée entière exacte (floor) sur `u64`, sans aucun flottant.
#[inline]
pub const fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = n;
    let mut y = (x + 1) >> 1;
    while y < x {
        x = y;
        y = (x + n / x) >> 1;
    }
    x
}

/// Racine carrée d'un nombre Q16.16 positif, retournée en Q16.16.
#[inline]
pub const fn q16_sqrt(v: i32) -> i32 {
    if v <= 0 {
        return 0;
    }
    let scaled = (v as u64) << Q16_SHIFT;
    let r = isqrt_u64(scaled);
    if r > i32::MAX as u64 {
        i32::MAX
    } else {
        r as i32
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FixedCusumConfig {
    pub alpha_base_q16: i32,
    pub k_drift_q16: i32,
    pub h_threshold_q16: i32,
    pub min_std_q16: i32,
    pub cooldown_steps: u32,
    pub moderation_gamma_q16: i32,
}

impl Default for FixedCusumConfig {
    fn default() -> Self {
        Self {
            alpha_base_q16: 1311,       // ~0.02 * 65536
            k_drift_q16: 32768,         // 0.5 * 65536
            h_threshold_q16: 5 * 65536, // 5.0
            min_std_q16: 64,            // ~0.001
            cooldown_steps: 8,
            moderation_gamma_q16: Q16_ONE,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FixedCusumState {
    pub mean_q16: i32,
    pub var_q16: i32,
    pub g_pos_q16: i32,
    pub g_neg_q16: i32,
    pub steps: u64,
    pub cooldown_remaining: u32,
    pub initialized: bool,
}

impl Default for FixedCusumState {
    fn default() -> Self {
        Self::new()
    }
}

impl FixedCusumState {
    pub const fn new() -> Self {
        Self {
            mean_q16: 0,
            var_q16: Q16_ONE,
            g_pos_q16: 0,
            g_neg_q16: 0,
            steps: 0,
            cooldown_remaining: 0,
            initialized: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FixedCusumOutput {
    pub alarm: bool,
    pub z_q16: i32,
    pub g_pos_q16: i32,
    pub g_neg_q16: i32,
}

/// Pas séquentiel CUSUM auto-modéré en virgule fixe Q16.16 (zéro FPU).
pub fn fixed_cusum_step(
    state: &mut FixedCusumState,
    x_q16: i32,
    cfg: &FixedCusumConfig,
) -> FixedCusumOutput {
    let min_var_q16 = q16_mul(cfg.min_std_q16, cfg.min_std_q16).max(1);
    if !state.initialized {
        state.mean_q16 = x_q16;
        state.var_q16 = min_var_q16;
        state.initialized = true;
        state.steps = 1;
        return FixedCusumOutput {
            alarm: false,
            z_q16: 0,
            g_pos_q16: 0,
            g_neg_q16: 0,
        };
    }

    let std_q16 = q16_sqrt(state.var_q16).max(cfg.min_std_q16).max(1);
    let z_q16 = q16_div(x_q16.saturating_sub(state.mean_q16), std_q16);

    state.g_pos_q16 = (state.g_pos_q16.saturating_add(z_q16).saturating_sub(cfg.k_drift_q16)).max(0);
    state.g_neg_q16 = (state.g_neg_q16.saturating_sub(z_q16).saturating_sub(cfg.k_drift_q16)).max(0);

    let raw_alarm =
        state.g_pos_q16 > cfg.h_threshold_q16 || state.g_neg_q16 > cfg.h_threshold_q16;
    let alarm = if state.cooldown_remaining > 0 {
        state.cooldown_remaining -= 1;
        state.g_pos_q16 = 0;
        state.g_neg_q16 = 0;
        false
    } else if raw_alarm {
        state.cooldown_remaining = cfg.cooldown_steps;
        state.g_pos_q16 = 0;
        state.g_neg_q16 = 0;
        true
    } else {
        false
    };

    let z2_q16 = q16_mul(z_q16, z_q16);
    let denom_q16 = Q16_ONE.saturating_add(q16_mul(cfg.moderation_gamma_q16, z2_q16)).max(1);
    let alpha_eff_q16 = q16_div(cfg.alpha_base_q16, denom_q16).clamp(0, Q16_ONE);

    let delta_q16 = x_q16.saturating_sub(state.mean_q16);
    state.mean_q16 = state.mean_q16.saturating_add(q16_mul(alpha_eff_q16, delta_q16));
    let new_delta_q16 = x_q16.saturating_sub(state.mean_q16);
    let one_minus_alpha = Q16_ONE.saturating_sub(alpha_eff_q16);
    let var_term1 = q16_mul(one_minus_alpha, state.var_q16);
    let var_term2 = q16_mul(alpha_eff_q16, q16_mul(delta_q16, new_delta_q16));
    state.var_q16 = var_term1.saturating_add(var_term2).max(min_var_q16);
    state.steps = state.steps.saturating_add(1);

    FixedCusumOutput {
        alarm,
        z_q16,
        g_pos_q16: state.g_pos_q16,
        g_neg_q16: state.g_neg_q16,
    }
}

// ============================================================================
// 3. Couplage réfractaire + hystérésis adaptative (durée variable)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct HysteresisCusumConfig {
    pub base: AdaptiveCusumConfig,
    /// Ratio du seuil haut pour le relâchement d'événement (ex: 0.5 * h_threshold).
    pub h_low_ratio: f64,
    pub min_cooldown: u32,
    pub max_cooldown: u32,
}

impl Default for HysteresisCusumConfig {
    fn default() -> Self {
        Self {
            base: AdaptiveCusumConfig::default(),
            h_low_ratio: 0.5,
            min_cooldown: 2,
            max_cooldown: 24,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HysteresisCusumState {
    pub inner: AdaptiveCusumState,
    pub in_event: bool,
    pub event_duration: u32,
}

impl Default for HysteresisCusumState {
    fn default() -> Self {
        Self::new()
    }
}

impl HysteresisCusumState {
    pub const fn new() -> Self {
        Self {
            inner: AdaptiveCusumState::new(),
            in_event: false,
            event_duration: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HysteresisCusumOutput {
    pub alarm_onset: bool,
    pub in_event: bool,
    pub event_duration: u32,
    pub z_score: f64,
}

/// Pas séquentiel couplant hystérésis de relâchement et cooldown adaptatif à la durée.
pub fn hysteresis_cusum_step(
    state: &mut HysteresisCusumState,
    x: f64,
    cfg: &HysteresisCusumConfig,
) -> HysteresisCusumOutput {
    let mut base_cfg = cfg.base;
    // Désactive le reset brutal interne si déjà dans un événement pour suivre la durée réelle.
    if state.in_event {
        base_cfg.cooldown_steps = 0;
    }

    let out = adaptive_cusum_step(&mut state.inner, x, &base_cfg);
    let h_low = (cfg.base.h_threshold * cfg.h_low_ratio).max(0.0);
    let g_max = state.inner.g_pos.max(state.inner.g_neg);

    let mut alarm_onset = false;
    if !state.in_event {
        if out.alarm {
            state.in_event = true;
            state.event_duration = 1;
            alarm_onset = true;
        }
    } else if g_max < h_low && out.z_score.abs() <= cfg.base.k_drift {
        // Fin d'événement : cooldown adaptatif proportionnel à la durée observée.
        let adaptive_cd = state
            .event_duration
            .clamp(cfg.min_cooldown, cfg.max_cooldown);
        state.inner.cooldown_remaining = adaptive_cd;
        state.in_event = false;
        state.event_duration = 0;
    } else {
        state.event_duration = state.event_duration.saturating_add(1);
    }

    HysteresisCusumOutput {
        alarm_onset,
        in_event: state.in_event,
        event_duration: state.event_duration,
        z_score: out.z_score,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn test_cusum_memory_budget_under_1kb() {
        let total_bytes = size_of::<AdaptiveCusumState>() + size_of::<AdaptiveCusumConfig>();
        assert!(
            total_bytes < 1024,
            "Budget mémoire dépassé : {total_bytes} octets (>= 1024)"
        );
    }

    #[test]
    fn test_adaptive_cusum_step_detects_shift_and_moderates() {
        let cfg = AdaptiveCusumConfig {
            alpha_base: 0.05,
            k_drift: 1.0,
            h_threshold: 4.0,
            min_std: 0.05,
            cooldown_steps: 5,
            moderation_gamma: 1.0,
        };
        let mut state = AdaptiveCusumState::new();

        // Phase stationnaire autour de 0.0 avec légère oscillation (< min_std)
        for i in 0..40 {
            let x = if i % 2 == 0 { 0.02 } else { -0.02 };
            let out = adaptive_cusum_step(&mut state, x, &cfg);
            assert!(!out.alarm, "Fausse alarme en régime stationnaire au pas {i}");
        }

        // Saut de moyenne franc (+2.0)
        let mut alarms = Vec::new();
        for i in 0..10 {
            let out = adaptive_cusum_step(&mut state, 2.0, &cfg);
            if out.alarm {
                alarms.push(i);
            }
        }

        assert!(
            !alarms.is_empty(),
            "Le saut de moyenne aurait dû déclencher au moins une alarme"
        );
        // Vérifie que le cooldown empêche deux alarmes consécutives immédiates
        if alarms.len() >= 2 {
            assert!(alarms[1] - alarms[0] > cfg.cooldown_steps as usize);
        }
    }

    #[test]
    fn test_adaptive_cusum_step_ignores_non_finite() {
        let cfg = AdaptiveCusumConfig::default();
        let mut state = AdaptiveCusumState::new();
        adaptive_cusum_step(&mut state, 1.0, &cfg);

        let out_nan = adaptive_cusum_step(&mut state, f64::NAN, &cfg);
        assert!(!out_nan.alarm);
        assert!(state.mean_est.is_finite());
        assert!(state.var_est.is_finite());

        let out_inf = adaptive_cusum_step(&mut state, f64::INFINITY, &cfg);
        assert!(!out_inf.alarm);
        assert!(state.mean_est.is_finite());
    }

    #[test]
    fn test_fixed_q16_memory_and_detection() {
        let total_bytes = size_of::<FixedCusumState>() + size_of::<FixedCusumConfig>();
        assert!(
            total_bytes < 1024,
            "Budget mémoire Q16.16 dépassé : {total_bytes} octets"
        );

        let cfg = FixedCusumConfig {
            alpha_base_q16: 3277, // ~0.05
            k_drift_q16: Q16_ONE, // 1.0
            h_threshold_q16: q16_from_int(4),
            min_std_q16: 3277, // ~0.05
            cooldown_steps: 5,
            moderation_gamma_q16: Q16_ONE,
        };
        let mut state = FixedCusumState::new();

        for i in 0..30 {
            let x = if i % 2 == 0 { 1311 } else { -1311 }; // +-0.02
            let out = fixed_cusum_step(&mut state, x, &cfg);
            assert!(!out.alarm, "Fausse alarme Q16.16 au pas {i}");
        }

        let mut detected = false;
        for _ in 0..10 {
            let out = fixed_cusum_step(&mut state, q16_from_int(2), &cfg);
            if out.alarm {
                detected = true;
                break;
            }
        }
        assert!(detected, "Le saut Q16.16 aurait dû déclencher une alarme");
    }

    #[test]
    fn test_hysteresis_cusum_adaptive_cooldown() {
        let total_bytes = size_of::<HysteresisCusumState>() + size_of::<HysteresisCusumConfig>();
        assert!(total_bytes < 1024);

        let cfg = HysteresisCusumConfig {
            base: AdaptiveCusumConfig {
                alpha_base: 0.05,
                k_drift: 1.0,
                h_threshold: 4.0,
                min_std: 0.05,
                cooldown_steps: 4,
                moderation_gamma: 1.0,
            },
            h_low_ratio: 0.5,
            min_cooldown: 3,
            max_cooldown: 16,
        };
        let mut state = HysteresisCusumState::new();

        for _ in 0..30 {
            let out = hysteresis_cusum_step(&mut state, 0.0, &cfg);
            assert!(!out.alarm_onset);
            assert!(!out.in_event);
        }

        let mut onsets = 0;
        for _ in 0..8 {
            let out = hysteresis_cusum_step(&mut state, 2.0, &cfg);
            if out.alarm_onset {
                onsets += 1;
            }
        }
        assert_eq!(onsets, 1, "Un événement continu ne doit produire qu'un seul onset");
    }
}
