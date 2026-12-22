use anyhow::Result;
use ort::environment::init;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::ep::cpu::CPU;

fn main() -> Result<()> {
    let env = init().build()?;
    
    println!("=== temporal_classifier.onnx ===");
    let session = Session::builder(&env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_execution_providers([CPU::default().build()])?
        .commit_from_file("models/temporal_classifier.onnx")?;
    
    println!("Inputs:");
    for (i, input) in session.inputs().iter().enumerate() {
        println!("  [{}] {} (type: {:?})", i, input.name(), input.type_id());
    }
    println!("Outputs:");
    for (i, output) in session.outputs().iter().enumerate() {
        println!("  [{}] {} (type: {:?})", i, output.name(), output.type_id());
    }
    
    Ok(())
}