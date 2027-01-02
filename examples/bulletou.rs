#[cfg(not(test))]
fn main() { bulletou_app::main(); }

// Keep existing --example bulletou test commands exercising the application.
#[cfg(test)]
#[path = "../crates/bulletou_app/src/app.rs"]
mod app;
#[cfg(test)]
fn main() { app::main(); }
