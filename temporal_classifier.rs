use anyhow::{Context, Result};
use ndarray::Array4;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::ep::cuda::CUDA;
use ort::value::Tensor;
use parking_lot::Mutex;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Temporal Classifier Model (temporal_classifier.onnx)
/// Input: sequence of features [1, seq_len, feature_h, feature_w] 
/// Output: violence probability [1, 2] (non-violence, violence)
pub struct TemporalClassifier {
    session: Session,
    input_name: String,
    seq_len: usize,
    feature_h: usize,
    feature_w: usize,
    preprocess_ms: Arc<Mutex<f32>>,
    inference_ms: Arc<Mutex<f32>>,
    frame_count: Arc<Mutex<u64>>,
    last_fps_time: Arc<Mutex<Instant>>,
    effective_fps: Arc<Mutex<f32>>,
    debug_raw: bool,
    debug_logged_startup: Arc<std::sync::atomic::AtomicBool>,
}

impl TemporalClassifier {
    pub const CLASS_NAME: &'static str = "Temporal";

    fn debug_enabled() -> bool {
        std::env::var("VIOLENCE_RAW_DEBUG")
            .map(|v| v == "1" || v.to_lowercase() == "true")
            .unwrap_or(false)
    }

    pub fn new(
        env: &Environment,
        model_path: &str,
        seq_len: usize,
        feature_h: usize,
        feature_w: usize,
    ) -> Result<Self> {
        let path = Path::new(model_path);
        if !path.exists() {
            anyhow::bail!("Temporal classifier model not found at: {}", model_path);
        }

        let debug_raw = Self::debug_enabled();
        if debug_raw {
            println!("[TemporalClassifier] *** RAW DEBUG MODE ENABLED ***");
        }

        let attempts: Vec<(&str, Vec<ort::ep::ExecutionProviderDispatch>)> = vec![
            ("DirectML (GPU)", vec![ort::ep::DirectML::default().build()]),
            ("CUDA (GPU)", vec![CUDA::default().build()]),
            ("CPU", vec![ort::ep::CPU::default().build()]),
        ];

        let mut last_err = String::new();
        for (name, providers) in attempts {
            println!("[TemporalClassifier] Trying provider: {}...", name);
            let session = match Self::try_load_with_provider(env, model_path, || providers) {
                Ok(s) => s,
                Err(e) => {
                    println!("[TemporalClassifier]   {} failed to build session: {:?}", name, e);
                    last_err = format!("{:?}", e);
                    continue;
                }
            };

            let input_name = session.inputs()[0].name().to_string();
            let output_names: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
            
            // Debug: print input/output info
            println!("[TemporalClassifier][DEBUG] Input names: {:?}", session.inputs().iter().map(|i| i.name()).collect::<Vec<_>>());
            println!("[TemporalClassifier][DEBUG] Output names: {:?}", session.outputs().iter().map(|o| o.name()).collect::<Vec<_>>());

            let mut model = Self {
                session,
                input_name: input_name.clone(),
                seq_len,
                feature_h,
                feature_w,
                preprocess_ms: Arc::new(Mutex::new(0.0)),
                inference_ms: Arc::new(Mutex::new(0.0)),
                frame_count: Arc::new(Mutex::new(0)),
                last_fps_time: Arc::new(Mutex::new(Instant::now())),
                effective_fps: Arc::new(Mutex::new(0.0)),
                debug_raw,
                debug_logged_startup: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            };

                    // Validate with dummy input - model expects [1, seq_len, feature_h, feature_w]
        let dummy = Array4::<f32>::zeros((1, seq_len, feature_h, feature_w));
            match model.predict_raw(dummy) {
                Ok(_) => {
                    println!("[TemporalClassifier] Model loaded successfully on {}!", name);
                    println!("[TemporalClassifier]   Input: {} [1, {}, {}, {}]", input_name, seq_len, feature_h, feature_w);
                    for name in &output_names {
                        println!("[TemporalClassifier]   Output: {}", name);
                    }
                    return Ok(model);
                }
                Err(e) => {
                    println!("[TemporalClassifier]   {} failed validation: {}", name, e);
                    last_err = e.to_string();
                }
            }
        }
        
        anyhow::bail!("[TemporalClassifier] All execution providers failed. Last error: {}", last_err)
    }

    fn try_load_with_provider<F>(env: &Environment, model_path: &str, provider_fn: F) -> Result<Session>
    where
        F: FnOnce() -> Vec<ort::ep::ExecutionProviderDispatch>,
    {
        let mut builder = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("Failed to create session builder: {:?}", e))?;

        builder = builder.with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Failed to set optimization level: {:?}", e))?;

        let providers = provider_fn();
        builder = builder.with_execution_providers(providers)
            .map_err(|e| anyhow::anyhow!("Failed to set execution providers: {:?}", e))?;

        let session = builder.commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("Failed to load model: {:?}", e))?;

        Ok(session)
    }

    /// Predict violence probability from feature sequence
    /// input: [1, seq_len, feature_h, feature_w]
    /// Returns (violence_prob, non_violence_prob)
    pub fn predict(&mut self, feature_sequence: Array4<f32>) -> Result<(f32, f32)> {
        let infer_start = Instant::now();

        // Ensure input is [1, seq_len, feature_h, feature_w]
        let input_shape = feature_sequence.shape().to_vec();
        println!("[TemporalClassifier][DEBUG] Input shape: {:?}", input_shape);
        // Ensure data is contiguous and in correct format
        let data = feature_sequence.into_raw_vec_and_offset().0;
        println!("[TemporalClassifier][DEBUG] Input data len: {}", data.len());
        let input_value = Tensor::from_array((input_shape, data))?;

        let inputs = ort::inputs![self.input_name.as_str() => &input_value];
        let outputs = self.session.run(inputs)
            .map_err(|e| anyhow::anyhow!("Inference failed: {:?}", e))?;

        // Extract output tensors
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for (name, value) in &outputs {
            let (s, d) = value.try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("Failed to extract output tensor: {:?}", e))?;
            tensors.push((name.to_string(), s.iter().map(|&x| x as usize).collect(), d.to_vec()));
        }
        drop(outputs);

        // Debug: log output stats
        if self.debug_raw {
            let frame_count = *self.frame_count.lock();
            let should_log = !self.debug_logged_startup.swap(true, std::sync::atomic::Ordering::SeqCst)
                || (frame_count % 30 == 0);
            if should_log {
                for (name, shape, data) in &tensors {
                    let min = data.iter().fold(f32::INFINITY, |a, &b| a.min(b));
                    let max = data.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let mean = data.iter().sum::<f32>() / data.len() as f32;
                    println!("[TemporalClassifier][DEBUG] Output '{}': shape={:?}, len={}, min={:.6}, max={:.6}, mean={:.6}",
                        name, shape, data.len(), min, max, mean);
                }
            }
        }

        let inference_ms = infer_start.elapsed().as_secs_f32() * 1000.0;
        *self.inference_ms.lock() = inference_ms;

        *self.frame_count.lock() += 1;
        let mut last_fps_time = self.last_fps_time.lock();
        if last_fps_time.elapsed().as_secs() >= 1 {
            *self.effective_fps.lock() = *self.frame_count.lock() as f32;
            *self.frame_count.lock() = 0;
            *last_fps_time = Instant::now();
        }

        // Parse output: typically [1, 2] for (non-violence, violence)
        let output = tensors.iter().find(|(_, shape, _)| shape.len() == 2 && shape[1] == 2)
            .or_else(|| tensors.iter().find(|(_, shape, _)| shape.len() == 1 && shape[0] == 2))
            .context("No valid output tensor found")?;

        let probs = &output.2;
        if probs.len() < 2 {
            anyhow::bail!("Unexpected output shape: expected at least 2 values");
        }

        // Apply softmax to get proper probabilities
        let max_logit = probs[0].max(probs[1]);
        let exp_non_violence = (probs[0] - max_logit).exp();
        let exp_violence = (probs[1] - max_logit).exp();
        let sum_exp = exp_non_violence + exp_violence;
        let non_violence_prob = exp_non_violence / sum_exp;
        let violence_prob = exp_violence / sum_exp;

        if self.debug_raw && *self.frame_count.lock() % 30 == 0 {
            println!("[TemporalClassifier][DEBUG] Non-violence: {:.4}, Violence: {:.4}", non_violence_prob, violence_prob);
        }

        Ok((violence_prob, non_violence_prob))
    }

    fn predict_raw(&mut self, input: Array4<f32>) -> Result<()> {
        let _ = self.predict(input)?;
        Ok(())
    }

    pub fn inference_ms(&self) -> f32 { *self.inference_ms.lock() }
    pub fn effective_fps(&self) -> f32 { *self.effective_fps.lock() }
    pub fn is_debug_raw(&self) -> bool { self.debug_raw }
}