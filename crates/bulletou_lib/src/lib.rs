/// Contains common game related code used in both policy
/// and value network traiing (e.g. sparse input types).
pub mod game;

/// 将棋固有のモジュール
pub mod shogi;

/// Contains the Graph API, by which neural networks are created with
/// `NetworkBuilder`, and then compiled into an executable `Graph`
pub mod nn;

/// Contains the `NetworkTrainer` trait and
/// associated structs for its use
pub mod trainer;

/// Contains `ValueTrainer`, the new and improved
/// way to train value networks.
pub mod value;

/// Teacher-path resolution helpers shared by the trainer example binaries.
pub mod teacher_path;

/// Held-out test set validation (sign-agreement accuracy) for trained
/// value networks.
pub mod validate;

/// Scalar reference for the SFNN2 dense network and its gradients.
pub mod sfnn2_reference;
/// Teacher cursor encoding for the experimental SFNN2 checkpoint.
pub mod sfnn2_cursor;
/// Stockfish-style initialization for the experimental SFNN2 trainer.
pub mod sfnn2_init;
/// Reference implementation of the Stockfish 2026 value loss.
pub mod stockfish_2026_loss;
/// SFNN2 v1 inference file interchange.
pub mod sfnn2_file;
/// Threat row and partial-width layout shared by SFNNv20 training and export.
pub mod sfnn2_threat;

// TODO: Remove these re-exports as they are exported in the `trainer` module
pub use trainer::{
    schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
    settings::LocalSettings,
};
