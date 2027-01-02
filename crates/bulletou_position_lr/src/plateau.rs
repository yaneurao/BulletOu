//! Plateau decisions for validation-guided learning rates.

#[derive(Clone, Debug)]
pub struct PlateauLrState {
    pub current_lr: f32,
    min_lr: f32,
    factor: f32,
    min_delta: f32,
    monitor: PlateauMonitor,
    best: Option<PlateauMetrics>,
    final_min_run: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlateauMetrics {
    pub loss: f32,
    pub accuracy: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlateauAction {
    First { metrics: PlateauMetrics },
    Improved { old_best: PlateauMetrics, new_best: PlateauMetrics },
    Keep { metrics: PlateauMetrics, best: PlateauMetrics },
    Reduced { old_lr: f32, new_lr: f32, metrics: PlateauMetrics, best: PlateauMetrics },
    ScheduledFinal { old_lr: f32, min_lr: f32, metrics: PlateauMetrics, best: PlateauMetrics },
    FinalImproved { old_best: PlateauMetrics, new_best: PlateauMetrics },
    FinalRejected { metrics: PlateauMetrics, best: PlateauMetrics },
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
#[clap(rename_all = "snake_case")]
pub enum PlateauMonitor {
    Loss,
    Accuracy,
    LossOrAccuracy,
}

impl PlateauMonitor {
    pub fn cli_name(self) -> &'static str {
        match self {
            PlateauMonitor::Loss => "loss",
            PlateauMonitor::Accuracy => "accuracy",
            PlateauMonitor::LossOrAccuracy => "loss_or_accuracy",
        }
    }

    fn improved(self, current: PlateauMetrics, best: PlateauMetrics, min_delta: f32) -> bool {
        let loss_improved = current.loss + min_delta < best.loss;
        let accuracy_improved = current.accuracy > best.accuracy;
        match self {
            PlateauMonitor::Loss => loss_improved,
            PlateauMonitor::Accuracy => accuracy_improved,
            PlateauMonitor::LossOrAccuracy => loss_improved || accuracy_improved,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PlateauMonitor::Loss => "validation loss",
            PlateauMonitor::Accuracy => "validation accuracy",
            PlateauMonitor::LossOrAccuracy => "validation loss/accuracy",
        }
    }
}

impl PlateauLrState {
    pub fn new(start_lr: f32, min_lr: f32, factor: f32, min_delta: f32, monitor: PlateauMonitor) -> Self {
        Self { current_lr: start_lr, min_lr, factor, min_delta, monitor, best: None, final_min_run: false }
    }

    pub fn observe(&mut self, metrics: PlateauMetrics) -> PlateauAction {
        if self.final_min_run {
            self.final_min_run = false;
            match self.best {
                Some(best) if self.monitor.improved(metrics, best, self.min_delta) => {
                    self.best = Some(metrics);
                    return PlateauAction::FinalImproved { old_best: best, new_best: metrics };
                }
                Some(best) => {
                    return PlateauAction::FinalRejected { metrics, best };
                }
                None => {
                    self.best = Some(metrics);
                    return PlateauAction::First { metrics };
                }
            }
        }

        match self.best {
            None => {
                self.best = Some(metrics);
                PlateauAction::First { metrics }
            }
            Some(best) if self.monitor.improved(metrics, best, self.min_delta) => {
                self.best = Some(metrics);
                PlateauAction::Improved { old_best: best, new_best: metrics }
            }
            Some(best) => {
                let old_lr = self.current_lr;
                if old_lr <= self.min_lr {
                    return PlateauAction::FinalRejected { metrics, best };
                }

                let new_lr = old_lr * self.factor;
                if new_lr < self.min_lr {
                    self.current_lr = self.min_lr;
                    self.final_min_run = true;
                    PlateauAction::ScheduledFinal { old_lr, min_lr: self.min_lr, metrics, best }
                } else if new_lr < old_lr {
                    self.current_lr = new_lr;
                    PlateauAction::Reduced { old_lr, new_lr, metrics, best }
                } else {
                    PlateauAction::Keep { metrics, best }
                }
            }
        }
    }
}

pub fn plateau_action_retries_teacher(action: PlateauAction) -> bool {
    matches!(action, PlateauAction::Reduced { .. } | PlateauAction::ScheduledFinal { .. })
}

pub fn plateau_action_rejects_update(action: PlateauAction) -> bool {
    matches!(
        action,
        PlateauAction::Reduced { .. } | PlateauAction::ScheduledFinal { .. } | PlateauAction::FinalRejected { .. }
    )
}

pub fn plateau_action_epoch_final_metrics(action: PlateauAction) -> Option<PlateauMetrics> {
    match action {
        PlateauAction::FinalImproved { new_best, .. } => Some(new_best),
        PlateauAction::FinalRejected { best, .. } => Some(best),
        _ => None,
    }
}

pub fn epoch_final_should_stop(
    previous_metrics: Option<PlateauMetrics>,
    current_metrics: PlateauMetrics,
    monitor: PlateauMonitor,
    min_delta: f32,
) -> bool {
    matches!(previous_metrics, Some(previous) if !monitor.improved(current_metrics, previous, min_delta))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pm(loss: f32) -> PlateauMetrics {
        PlateauMetrics { loss, accuracy: 0.50 }
    }

    fn pma(loss: f32, accuracy: f32) -> PlateauMetrics {
        PlateauMetrics { loss, accuracy }
    }

    fn plateau_loss_state() -> PlateauLrState {
        PlateauLrState::new(0.001, 0.0001, 0.5, 0.0, PlateauMonitor::Loss)
    }

    #[test]
    fn plateau_lr_reduces_and_schedules_final_min_run() {
        let mut s = plateau_loss_state();
        assert_eq!(s.observe(pm(0.50)), PlateauAction::First { metrics: pm(0.50) });
        assert_eq!(s.observe(pm(0.49)), PlateauAction::Improved { old_best: pm(0.50), new_best: pm(0.49) });
        assert_eq!(
            s.observe(pm(0.50)),
            PlateauAction::Reduced { old_lr: 0.001, new_lr: 0.0005, metrics: pm(0.50), best: pm(0.49) }
        );
        assert!((s.current_lr - 0.0005).abs() < 1e-12);

        assert_eq!(
            s.observe(pm(0.51)),
            PlateauAction::Reduced { old_lr: 0.0005, new_lr: 0.00025, metrics: pm(0.51), best: pm(0.49) }
        );
        assert_eq!(
            s.observe(pm(0.52)),
            PlateauAction::Reduced { old_lr: 0.00025, new_lr: 0.000125, metrics: pm(0.52), best: pm(0.49) }
        );
        assert_eq!(
            s.observe(pm(0.53)),
            PlateauAction::ScheduledFinal { old_lr: 0.000125, min_lr: 0.0001, metrics: pm(0.53), best: pm(0.49) }
        );
        assert_eq!(s.current_lr, 0.0001);
        assert_eq!(s.observe(pm(0.54)), PlateauAction::FinalRejected { metrics: pm(0.54), best: pm(0.49) });
    }

    #[test]
    fn plateau_lr_accepts_final_min_run_only_when_it_improves() {
        let mut s = plateau_loss_state();
        assert_eq!(s.observe(pm(0.50)), PlateauAction::First { metrics: pm(0.50) });
        assert_eq!(s.observe(pm(0.49)), PlateauAction::Improved { old_best: pm(0.50), new_best: pm(0.49) });
        assert_eq!(
            s.observe(pm(0.50)),
            PlateauAction::Reduced { old_lr: 0.001, new_lr: 0.0005, metrics: pm(0.50), best: pm(0.49) }
        );
        assert_eq!(
            s.observe(pm(0.51)),
            PlateauAction::Reduced { old_lr: 0.0005, new_lr: 0.00025, metrics: pm(0.51), best: pm(0.49) }
        );
        assert_eq!(
            s.observe(pm(0.52)),
            PlateauAction::Reduced { old_lr: 0.00025, new_lr: 0.000125, metrics: pm(0.52), best: pm(0.49) }
        );
        assert_eq!(
            s.observe(pm(0.53)),
            PlateauAction::ScheduledFinal { old_lr: 0.000125, min_lr: 0.0001, metrics: pm(0.53), best: pm(0.49) }
        );
        assert_eq!(s.current_lr, 0.0001);
        assert_eq!(s.observe(pm(0.48)), PlateauAction::FinalImproved { old_best: pm(0.49), new_best: pm(0.48) });
    }

    #[test]
    fn plateau_accuracy_monitor_accepts_accuracy_improvement_even_if_loss_worsens() {
        let mut s = PlateauLrState::new(0.001, 0.0001, 0.5, 0.0, PlateauMonitor::Accuracy);
        assert_eq!(s.observe(pma(0.50, 0.55)), PlateauAction::First { metrics: pma(0.50, 0.55) });
        assert_eq!(
            s.observe(pma(0.60, 0.56)),
            PlateauAction::Improved { old_best: pma(0.50, 0.55), new_best: pma(0.60, 0.56) }
        );
    }

    #[test]
    fn plateau_loss_or_accuracy_monitor_accepts_either_improvement() {
        let mut s = PlateauLrState::new(0.001, 0.0001, 0.5, 0.0, PlateauMonitor::LossOrAccuracy);
        assert_eq!(s.observe(pma(0.50, 0.55)), PlateauAction::First { metrics: pma(0.50, 0.55) });
        assert_eq!(
            s.observe(pma(0.60, 0.56)),
            PlateauAction::Improved { old_best: pma(0.50, 0.55), new_best: pma(0.60, 0.56) }
        );
        assert_eq!(
            s.observe(pma(0.49, 0.54)),
            PlateauAction::Improved { old_best: pma(0.60, 0.56), new_best: pma(0.49, 0.54) }
        );
    }

    #[test]
    fn plateau_retry_actions_rewind_teacher() {
        assert!(plateau_action_retries_teacher(PlateauAction::Reduced {
            old_lr: 0.001,
            new_lr: 0.0005,
            metrics: pm(0.50),
            best: pm(0.49),
        }));
        assert!(plateau_action_retries_teacher(PlateauAction::ScheduledFinal {
            old_lr: 0.000125,
            min_lr: 0.0001,
            metrics: pm(0.53),
            best: pm(0.49),
        }));
        assert!(!plateau_action_retries_teacher(PlateauAction::Improved { old_best: pm(0.50), new_best: pm(0.49) }));
        assert!(!plateau_action_retries_teacher(PlateauAction::FinalRejected { metrics: pm(0.54), best: pm(0.49) }));
    }

    #[test]
    fn plateau_reject_actions_drop_checkpoint() {
        assert!(plateau_action_rejects_update(PlateauAction::Reduced {
            old_lr: 0.001,
            new_lr: 0.0005,
            metrics: pm(0.50),
            best: pm(0.49),
        }));
        assert!(plateau_action_rejects_update(PlateauAction::ScheduledFinal {
            old_lr: 0.000125,
            min_lr: 0.0001,
            metrics: pm(0.53),
            best: pm(0.49),
        }));
        assert!(plateau_action_rejects_update(PlateauAction::FinalRejected { metrics: pm(0.54), best: pm(0.49) }));
        assert!(!plateau_action_rejects_update(PlateauAction::FinalImproved {
            old_best: pm(0.49),
            new_best: pm(0.48),
        }));
    }

    #[test]
    fn plateau_epoch_final_metrics_uses_accepted_metrics() {
        assert_eq!(
            plateau_action_epoch_final_metrics(PlateauAction::FinalImproved { old_best: pm(0.49), new_best: pm(0.48) }),
            Some(pm(0.48))
        );
        assert_eq!(
            plateau_action_epoch_final_metrics(PlateauAction::FinalRejected { metrics: pm(0.54), best: pm(0.49) }),
            Some(pm(0.49))
        );
        assert_eq!(
            plateau_action_epoch_final_metrics(PlateauAction::Reduced {
                old_lr: 0.001,
                new_lr: 0.0005,
                metrics: pm(0.50),
                best: pm(0.49),
            }),
            None
        );
    }

    #[test]
    fn epoch_final_stops_when_monitor_does_not_improve() {
        assert!(!epoch_final_should_stop(None, pm(0.50), PlateauMonitor::Loss, 0.0));
        assert!(!epoch_final_should_stop(Some(pm(0.50)), pm(0.49), PlateauMonitor::Loss, 0.0));
        assert!(epoch_final_should_stop(Some(pm(0.50)), pm(0.50), PlateauMonitor::Loss, 0.0));
        assert!(epoch_final_should_stop(Some(pm(0.50)), pm(0.51), PlateauMonitor::Loss, 0.0));
        assert!(!epoch_final_should_stop(Some(pma(0.50, 0.55)), pma(0.60, 0.56), PlateauMonitor::LossOrAccuracy, 0.0));
        assert!(epoch_final_should_stop(Some(pma(0.50, 0.55)), pma(0.60, 0.55), PlateauMonitor::LossOrAccuracy, 0.0));
    }

}
