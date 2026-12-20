// SPDX-FileCopyrightText: 2026 Collectif LICHEN
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Détection séquentielle par CUSUM auto-modéré sous budget mémoire < 1 Ko RAM.
//!
//! Conception `no_std`-compatible, zéro allocation dynamique, état compact sur pile.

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

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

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
}
