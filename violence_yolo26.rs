use anyhow::Result;
use ndarray::Array4;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::ep::cuda::CUDA;
use ort::value::Tensor;
use parking_lot::Mutex;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Violence Detection Model (best.onnx)
/// Input: 512x512 RGB, Output: single class "Violence" detections
pub struct ViolenceYolo26 {
    session: Session,
    input_name: String,
    input_shape: Vec<usize>,
    output_names: Vec<String>,
    output_shapes: Vec<Vec<usize>>,
    preprocess_ms: Arc<Mutex<f32>>,
    inference_ms: Arc<Mutex<f32>>,
    frame_count: Arc<Mutex<u64>>,
    last_fps_time: Arc<Mutex<Instant>>,
    effective_fps: Arc<Mutex<f32>>,

    // Debouncing configuration - PROFESSIONAL SETTINGS
    confidence_threshold: f32,              // Base threshold for any detection (0.80)
    high_conf_threshold: f32,               // High-confidence threshold for alert (0.90)
    n_of_m_frames: usize,                   // Window size for temporal analysis (8)
    min_high_conf_frames: usize,            // Min frames with high-conf in window (4)
    cooldown_frames: usize,                 // Cooldown after alert (60 = 10s at 6 FPS)
    min_box_area_ratio: f32,                // Min box area as fraction of frame (0.02 = 2%)
    input_height: usize,                    // Model input height
    input_width: usize,                     // Model input width
    recent_detections: Arc<Mutex<Vec<DetectionFrame>>>,
    cooldown_remaining: Arc<Mutex<usize>>,

    // Debug flag - bypasses debouncing and logs raw outputs
    debug_raw: bool,
    debug_logged_startup: Arc<AtomicBool>,
}

/// Per-frame detection info for sophisticated debouncing
#[derive(Clone, Debug)]
struct DetectionFrame {
    has_detection: bool,
    max_confidence: f32,
    max_box_area_ratio: f32,
}

impl ViolenceYolo26 {
    pub const CLASS_NAME: &'static str = "Violence";

    /// Check if raw debug mode is enabled via environment variable
    fn debug_enabled() -> bool {
        std::env::var("VIOLENCE_RAW_DEBUG")
            .map(|v| v == "1" || v.to_lowercase() == "true")
            .unwrap_or(false)
    }

    pub fn new(
        env: &Environment,
        model_path: &str,
        confidence_threshold: f32,
        high_conf_threshold: f32,
        n_of_m_frames: usize,
        min_high_conf_frames: usize,
        cooldown_frames: usize,
        min_box_area_ratio: f32,
        input_height: usize,
        input_width: usize,
    ) -> Result<Self> {
        let path = Path::new(model_path);
        if !path.exists() {
            anyhow::bail!("Violence detection model not found at: {}", model_path);
        }

        let debug_raw = Self::debug_enabled();
        if debug_raw {
            println!("[ViolenceYolo26] *** RAW DEBUG MODE ENABLED ***");
            println!("[ViolenceYolo26]   Bypassing debouncing, logging raw output tensors");
        }

        // Try GPU providers first (DirectML needs no cuDNN), then fall back to CPU.
        let attempts: Vec<(&str, Vec<ort::ep::ExecutionProviderDispatch>)> = vec![
            ("DirectML (GPU)", vec![ort::ep::DirectML::default().build()]),
            ("CUDA (GPU)", vec![CUDA::default().build()]),
            ("CPU", vec![ort::ep::CPU::default().build()]),
        ];

        let mut last_err = String::new();
        for (name, providers) in attempts {
            println!("[ViolenceYolo26] Trying provider: {}...", name);
            let session = match Self::try_load_with_provider(env, model_path, || providers) {
                Ok(s) => s,
                Err(e) => {
                    println!("[ViolenceYolo26]   {} failed to build session: {:?}", name, e);
                    last_err = format!("{:?}", e);
                    continue;
                }
            };

            let input_name = session.inputs()[0].name().to_string();
            let output_names: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
            // In ort 2.0, shapes are not directly accessible from Outlet.
            let input_shape = vec![1, 3, input_height, input_width];
            let output_shapes: Vec<Vec<usize>> = session.outputs().iter()
                .map(|_| vec![])
                .collect();

            let mut model = Self {
                session,
                input_name: input_name.clone(),
                input_shape: input_shape.clone(),
                output_names: output_names.clone(),
                output_shapes: output_shapes.clone(),
                preprocess_ms: Arc::new(Mutex::new(0.0)),
                inference_ms: Arc::new(Mutex::new(0.0)),
                frame_count: Arc::new(Mutex::new(0)),
                last_fps_time: Arc::new(Mutex::new(Instant::now())),
                effective_fps: Arc::new(Mutex::new(0.0)),
                confidence_threshold,
                high_conf_threshold,
                n_of_m_frames,
                min_high_conf_frames,
                cooldown_frames,
                min_box_area_ratio,
                input_height,
                input_width,
                recent_detections: Arc::new(Mutex::new(Vec::new())),
                cooldown_remaining: Arc::new(Mutex::new(0)),
                debug_raw,
                debug_logged_startup: Arc::new(AtomicBool::new(false)),
            };

            // Validate the provider with a dummy inference before trusting it
            let dummy = Array4::<f32>::zeros((1, 3, input_height, input_width));
            match model.detect_raw(dummy) {
                Ok(_) => {
                    println!("[ViolenceYolo26] Model loaded successfully on {}!", name);
                    println!("[ViolenceYolo26]   Input: {} {:?}", input_name, input_shape);
                    for (name, shape) in output_names.iter().zip(output_shapes.iter()) {
                        println!("[ViolenceYolo26]   Output: {} {:?}", name, shape);
                    }
                    println!("[ViolenceYolo26] Debouncing: confidence_threshold={}, n_of_m={}, cooldown_frames={}",
                        confidence_threshold, n_of_m_frames, cooldown_frames);
                    if debug_raw {
                        println!("[ViolenceYolo26] Debug: Will log raw output tensor stats per frame");
                    }
                    return Ok(model);
                }
                Err(e) => {
                    println!("[ViolenceYolo26]   {} failed validation inference: {}", name, e);
                    last_err = e.to_string();
                }
            }
        }

        anyhow::bail!("[ViolenceYolo26] All execution providers failed. Last error: {}", last_err)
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

    /// Run raw detection without debouncing (used for validation)
    fn detect_raw(&mut self, input_tensor: Array4<f32>) -> Result<Vec<ViolenceDetection>> {
        let shape = input_tensor.shape().to_vec();
        let data = input_tensor.into_raw_vec_and_offset().0;
        let input_value = Tensor::from_array((shape, data))?;

        let inputs = ort::inputs![self.input_name.as_str() => &input_value];
        let outputs = self.session.run(inputs)
            .map_err(|e| anyhow::anyhow!("Inference failed: {:?}", e))?;

        // Extract output tensors - try f32 first, then handle other types
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for (name, value) in &outputs {
            // Try to extract as f32
            let extracted = value.try_extract_tensor::<f32>();
            let d: Vec<f32> = match extracted {
                Ok((_, slice)) => slice.to_vec(),
                Err(_) => {
                    // If f32 fails, try to get raw bytes and convert
                    // Get the tensor info to understand the type
                    let shape = value.shape().iter().map(|&x| x as usize).collect::<Vec<_>>();
                    // Try to extract as f64 and convert
                    let extracted_f64 = value.try_extract_tensor::<f64>();
                    if let Ok((_, d)) = extracted_f64 {
                        d.iter().map(|&x| x as f32).collect()
                    } else {
                        // Try i32
                        let extracted_i32 = value.try_extract_tensor::<i32>();
                        if let Ok((_, d)) = extracted_i32 {
                            d.iter().map(|&x| x as f32).collect()
                        } else {
                            // Try i64
                            let extracted_i64 = value.try_extract_tensor::<i64>();
                            if let Ok((_, d)) = extracted_i64 {
                                d.iter().map(|&x| x as f32).collect()
                            } else {
                                // Last resort: try to get raw data
                                anyhow::bail!("Failed to extract output tensor '{}' as f32, f64, i32, or i64. Shape: {:?}", name, shape);
                            }
                        }
                    }
                }
            };
            let s = value.shape().iter().map(|&x| x as usize).collect::<Vec<_>>();
            tensors.push((name.to_string(), s, d));
        }
        drop(outputs);

        // For detect_raw, just return detections (used for validation)
        let detections = self.parse_detections(&tensors)?;
        Ok(detections)
    }

    /// Extract features tensor for temporal classifier
    fn extract_features(&self, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<Vec<f32>> {
        // Find features output - typically named "features" or similar
        let feat_idx = tensors.iter().position(|(name, _, _)| name == "features" || name.contains("feature"));
        if let Some(idx) = feat_idx {
            Ok(tensors[idx].2.clone())
        } else {
            // Fallback: look for output with right shape for features
            // Features are typically [1, feature_dim] or [1, 1, feature_dim]
            let feat_idx = tensors.iter().position(|(_, shape, _)| {
                shape.len() == 2 && shape[0] == 1 && shape[1] > 100 ||  // [1, feature_dim]
                shape.len() == 3 && shape[0] == 1 && shape[1] == 1 && shape[2] > 100  // [1, 1, feature_dim]
            });
            if let Some(idx) = feat_idx {
                Ok(tensors[idx].2.clone())
            } else {
                anyhow::bail!("No features tensor found in outputs. Available: {:?}", 
                    tensors.iter().map(|(n, s, _)| (n, s)).collect::<Vec<_>>())
            }
        }
    }

    /// Run detection with debouncing, returns (ViolenceResult, features)
    pub fn detect(&mut self, input_tensor: Array4<f32>) -> Result<(ViolenceResult, Vec<f32>)> {
        let infer_start = Instant::now();

        let shape = input_tensor.shape().to_vec();
        let data = input_tensor.into_raw_vec_and_offset().0;
        let input_value = Tensor::from_array((shape, data))?;

        let inputs = ort::inputs![self.input_name.as_str() => &input_value];
        let outputs = self.session.run(inputs)
            .map_err(|e| anyhow::anyhow!("Inference failed: {:?}", e))?;

        // Extract output tensors - try f32 first, then handle other types
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for (name, value) in &outputs {
            // Try to extract as f32
            let extracted = value.try_extract_tensor::<f32>();
            let d: Vec<f32> = match extracted {
                Ok((_, slice)) => slice.to_vec(),
                Err(_) => {
                    // If f32 fails, try to get raw bytes and convert
                    // Get the tensor info to understand the type
                    let shape = value.shape().iter().map(|&x| x as usize).collect::<Vec<_>>();
                    // Try to extract as f64 and convert
                    let extracted_f64 = value.try_extract_tensor::<f64>();
                    if let Ok((_, d)) = extracted_f64 {
                        d.iter().map(|&x| x as f32).collect()
                    } else {
                        // Try i32
                        let extracted_i32 = value.try_extract_tensor::<i32>();
                        if let Ok((_, d)) = extracted_i32 {
                            d.iter().map(|&x| x as f32).collect()
                        } else {
                            // Try i64
                            let extracted_i64 = value.try_extract_tensor::<i64>();
                            if let Ok((_, d)) = extracted_i64 {
                                d.iter().map(|&x| x as f32).collect()
                            } else {
                                // Last resort: try to get raw data
                                anyhow::bail!("Failed to extract output tensor '{}' as f32, f64, i32, or i64. Shape: {:?}", name, shape);
                            }
                        }
                    }
                }
            };
            let s = value.shape().iter().map(|&x| x as usize).collect::<Vec<_>>();
            tensors.push((name.to_string(), s, d));
        }
        drop(outputs);

        // DEBUG: Log raw output tensor stats (once at startup, then every 30 frames in debug mode)
        if self.debug_raw {
            let frame_count = *self.frame_count.lock();
            let should_log = !self.debug_logged_startup.swap(true, Ordering::SeqCst)
                || (frame_count % 30 == 0);
            if should_log {
                for (name, shape, data) in &tensors {
                    let min = data.iter().fold(f32::INFINITY, |a, &b| a.min(b));
                    let max = data.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let mean = data.iter().sum::<f32>() / data.len() as f32;
                    println!("[ViolenceYolo26][DEBUG] Output '{}': shape={:?}, len={}, min={:.6}, max={:.6}, mean={:.6}",
                        name, shape, data.len(), min, max, mean);
                    // Log top 10 values if it looks like detections (handles both formats)
                    let is_detection_tensor = shape.len() == 3 && (
                        (shape[2] == 5 || shape[2] == 6 || shape[2] == 7) ||  // [1, N, C]
                        (shape[1] == 5 || shape[1] == 6)                        // [1, C, N]
                    );
                    if is_detection_tensor {
                        let (num_dets, num_channels, is_transposed) = if shape[2] == 5 || shape[2] == 6 || shape[2] == 7 {
                            (shape[1], shape[2], false)
                        } else {
                            (shape[2], shape[1], true)
                        };
                        println!("[ViolenceYolo26][DEBUG]   Detection tensor: format={}, num_dets={}, channels={}", 
                            if is_transposed { "transposed [1,C,N]" } else { "standard [1,N,C]" }, num_dets, num_channels);
                        for i in 0..num_dets.min(10) {
                            let (cx, cy, w, h, conf, class_id) = if is_transposed {
                                let stride = num_dets;
                                if 4 * stride + i >= data.len() { continue; }
                                let cx = data[0 * stride + i];
                                let cy = data[1 * stride + i];
                                let w = data[2 * stride + i];
                                let h = data[3 * stride + i];
                                let conf = data[4 * stride + i];
                                let class_id = if num_channels >= 6 { data[5 * stride + i] as i64 } else { -1 };
                                (cx, cy, w, h, conf, class_id)
                            } else {
                                let base = i * num_channels;
                                if base + 4 >= data.len() { continue; }
                                let cx = data[base + 0];
                                let cy = data[base + 1];
                                let w = data[base + 2];
                                let h = data[base + 3];
                                let conf = data[base + 4];
                                let class_id = if num_channels >= 6 { data[base + 5] as i64 } else { -1 };
                                (cx, cy, w, h, conf, class_id)
                            };
                            let x1 = cx - w / 2.0;
                            let y1 = cy - h / 2.0;
                            let x2 = cx + w / 2.0;
                            let y2 = cy + h / 2.0;
                            println!("[ViolenceYolo26][DEBUG]     det[{}]: cx={:.1}, cy={:.1}, w={:.1}, h={:.1} -> bbox=[{:.1},{:.1},{:.1},{:.1}], conf={:.4}, class={}",
                                i, cx, cy, w, h, x1, y1, x2, y2, conf, class_id);
                        }
                    }
                }
            }
        }

        let detections = self.parse_detections(&tensors)?;
        let features = self.extract_features(&tensors)?;

        let inference_ms = infer_start.elapsed().as_secs_f32() * 1000.0;
        *self.inference_ms.lock() = inference_ms;

        // Update FPS counter
        let mut frame_count = self.frame_count.lock();
        *frame_count += 1;
        let mut last_fps_time = self.last_fps_time.lock();
        if last_fps_time.elapsed().as_secs() >= 1 {
            *self.effective_fps.lock() = *frame_count as f32;
            *frame_count = 0;
            *last_fps_time = Instant::now();
        }

        // Apply temporal debouncing (bypass in debug mode)
        let violence_alert = if self.debug_raw {
            !detections.is_empty() // Any detection triggers alert in debug mode
        } else {
            self.apply_debouncing(&detections)
        };
        let max_confidence = detections.iter().map(|d| d.confidence).fold(0.0f32, f32::max);

        // Debug log detections after threshold
        if self.debug_raw && !detections.is_empty() {
            println!("[ViolenceYolo26][DEBUG] Post-threshold detections ({}):", detections.len());
            for d in &detections {
                println!("[ViolenceYolo26][DEBUG]   bbox=[{:.1},{:.1},{:.1},{:.1}], conf={:.4}",
                    d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3], d.confidence);
            }
        }

        Ok((ViolenceResult {
            detections,
            violence_alert,
            max_confidence,
            inference_ms,
        }, features))
    }

    fn parse_detections(&self, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<Vec<ViolenceDetection>> {
        // Find detection tensor: handles both formats:
        //   Format A (standard): [1, N, 5/6/7] - shape[2] = stride (channels per detection)
        //   Format B (transposed): [1, 5/6, N] - shape[1] = channels, shape[2] = num_dets
        let det_idx = tensors.iter().position(|(_, s, _)| {
            s.len() == 3 && (
                // Format A: [1, N, stride]
                (s[2] == 5 || s[2] == 6 || s[2] == 7) ||
                // Format B: [1, channels, N]
                (s[1] == 5 || s[1] == 6)
            )
        });

        let Some(det_idx) = det_idx else {
            let shapes: Vec<&Vec<usize>> = tensors.iter().map(|(_, s, _)| s).collect();
            if self.debug_raw {
                eprintln!("[ViolenceYolo26][DEBUG] Available output tensors:");
                for (name, shape, data) in tensors {
                    let min = data.iter().fold(f32::INFINITY, |a, &b| a.min(b));
                    let max = data.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    eprintln!("[ViolenceYolo26][DEBUG]   '{}': shape={:?}, len={}, min={:.6}, max={:.6}", name, shape, data.len(), min, max);
                }
            }
            anyhow::bail!("[ViolenceYolo26] Unrecognized model output shapes: {:?}", shapes);
        };

        let (tensor_name, det_shape, det_data) = &tensors[det_idx];
        
        // Determine format and extract dimensions
        let (num_dets, num_channels, is_transposed) = if det_shape[2] == 5 || det_shape[2] == 6 || det_shape[2] == 7 {
            // Format A: [1, N, stride]
            (det_shape[1], det_shape[2], false)
        } else {
            // Format B: [1, channels, N]
            (det_shape[2], det_shape[1], true)
        };
        
        let mut detections = Vec::new();

        if self.debug_raw {
            println!("[ViolenceYolo26][DEBUG] Parsing detection tensor '{}': shape={:?}, format={}, num_dets={}, channels={}, threshold={:.3}",
                tensor_name, det_shape, if is_transposed { "transposed [1,C,N]" } else { "standard [1,N,C]" }, num_dets, num_channels, self.confidence_threshold);
        }

        let mut pre_nms_count = 0;
        for i in 0..num_dets {
            // Extract detection data based on format
            let (cx, cy, w, h, confidence, class_id) = if is_transposed {
                // Transposed: [1, C, N] - channels are contiguous, detections are strided
                let stride = num_dets;
                if 0 * stride + i >= det_data.len() || 4 * stride + i >= det_data.len() {
                    continue;
                }
                let cx = det_data[0 * stride + i];
                let cy = det_data[1 * stride + i];
                let w = det_data[2 * stride + i];
                let h = det_data[3 * stride + i];
                let confidence = det_data[4 * stride + i];
                let class_id = if num_channels >= 6 {
                    det_data[5 * stride + i] as i64
                } else {
                    0
                };
                (cx, cy, w, h, confidence, class_id)
            } else {
                // Standard: [1, N, C] - detections are contiguous
                let base = i * num_channels;
                if base + 4 >= det_data.len() { break; }
                let cx = det_data[base + 0];
                let cy = det_data[base + 1];
                let w = det_data[base + 2];
                let h = det_data[base + 3];
                let confidence = det_data[base + 4];
                let class_id = if num_channels >= 6 {
                    det_data[base + 5] as i64
                } else {
                    0
                };
                (cx, cy, w, h, confidence, class_id)
            };

            // Convert center format (cx, cy, w, h) to corner format (x1, y1, x2, y2)
            let x1 = cx - w / 2.0;
            let y1 = cy - h / 2.0;
            let x2 = cx + w / 2.0;
            let y2 = cy + h / 2.0;

            // Check if box is valid
            let valid_box = x2 > x1 && y2 > y1 && x1 >= 0.0 && y1 >= 0.0 && x2 <= self.input_width as f32 && y2 <= self.input_height as f32;
            let above_threshold = confidence >= self.confidence_threshold;

            if self.debug_raw && (above_threshold || !valid_box) {
                println!("[ViolenceYolo26][DEBUG]   det[{}]: cx={:.1}, cy={:.1}, w={:.1}, h={:.1} -> bbox=[{:.1},{:.1},{:.1},{:.1}], conf={:.4}, class={}, valid_box={}, above_thresh={}",
                    i, cx, cy, w, h, x1, y1, x2, y2, confidence, class_id, valid_box, above_threshold);
            }

            if above_threshold && valid_box {
                pre_nms_count += 1;
                detections.push(ViolenceDetection {
                    class_id,
                    confidence,
                    bbox: [x1, y1, x2, y2],
                });
            }
        }

        if self.debug_raw {
            println!("[ViolenceYolo26][DEBUG]   Pre-NMS detections: {}, threshold={:.3}", pre_nms_count, self.confidence_threshold);
        }

        let nms_result = nms(detections, 0.45);
        if self.debug_raw && !nms_result.is_empty() {
            println!("[ViolenceYolo26][DEBUG]   Post-NMS detections: {}", nms_result.len());
        }

        Ok(nms_result)
    }

    /// Apply PROFESSIONAL temporal debouncing:
    /// - Requires sustained HIGH confidence (>high_conf_threshold) over multiple frames
    /// - Filters by minimum box area (filters noise/small gestures)
    /// - Long cooldown prevents re-alerting on same incident
    fn apply_debouncing(&self, detections: &[ViolenceDetection]) -> bool {
        // Calculate max confidence and max box area ratio for this frame
        let max_confidence = detections.iter().map(|d| d.confidence).fold(0.0f32, f32::max);
        
        // Box area as ratio of model input
        let max_box_area_ratio = detections.iter()
            .map(|d| {
                let w = (d.bbox[2] - d.bbox[0]).max(0.0);
                let h = (d.bbox[3] - d.bbox[1]).max(0.0);
                (w * h) / (self.input_width * self.input_height) as f32
            })
            .fold(0.0f32, f32::max);

        let has_base_detection = max_confidence >= self.confidence_threshold && max_box_area_ratio >= self.min_box_area_ratio;
        let has_high_conf_detection = max_confidence >= self.high_conf_threshold && max_box_area_ratio >= self.min_box_area_ratio;

        let mut recent = self.recent_detections.lock();
        recent.push(DetectionFrame {
            has_detection: has_base_detection,
            max_confidence,
            max_box_area_ratio,
        });
        if recent.len() > self.n_of_m_frames {
            recent.remove(0);
        }

        let mut cooldown = self.cooldown_remaining.lock();
        if *cooldown > 0 {
            *cooldown -= 1;
            if self.debug_raw {
                println!("[ViolenceYolo26][DEBUG] Cooldown active: {} frames remaining", *cooldown);
            }
            return false; // Still in cooldown, suppress alert
        }

        // PROFESSIONAL ALERT CRITERIA:
        // 1. At least min_high_conf_frames in window have high-confidence detections
        // 2. At least half the window has base-level detections (sustained activity)
        // 3. Current frame has high-confidence detection (immediate trigger)
        let high_conf_count = recent.iter().filter(|f| f.max_confidence >= self.high_conf_threshold && f.max_box_area_ratio >= self.min_box_area_ratio).count();
        let base_detection_count = recent.iter().filter(|f| f.has_detection).count();
        let current_has_high_conf = has_high_conf_detection;

        let alert = high_conf_count >= self.min_high_conf_frames
            && base_detection_count >= self.n_of_m_frames / 2
            && current_has_high_conf;

        if self.debug_raw {
            println!("[ViolenceYolo26][DEBUG] Debounce: max_conf={:.3}, max_area={:.3}, high_conf_count={}/{} (need {}), base_count={}/{} (need {}), current_high={}, alert={}",
                max_confidence, max_box_area_ratio,
                high_conf_count, self.n_of_m_frames, self.min_high_conf_frames,
                base_detection_count, self.n_of_m_frames, self.n_of_m_frames / 2,
                current_has_high_conf, alert);
        }

        if alert {
            *cooldown = self.cooldown_frames;
            if self.debug_raw {
                println!("[ViolenceYolo26][DEBUG] *** ALERT TRIGGERED *** Cooldown set to {} frames", self.cooldown_frames);
            }
        }

        alert
    }

    /// Get current preprocessing time in milliseconds
    pub fn preprocess_ms(&self) -> f32 {
        *self.preprocess_ms.lock()
    }

    /// Set preprocessing time in milliseconds
    pub fn set_preprocess_ms(&self, ms: f32) {
        *self.preprocess_ms.lock() = ms;
    }

    /// Get current inference time in milliseconds
    pub fn inference_ms(&self) -> f32 {
        *self.inference_ms.lock()
    }

    /// Get effective FPS
    pub fn effective_fps(&self) -> f32 {
        *self.effective_fps.lock()
    }

    /// Get model input name
    pub fn input_name(&self) -> &str {
        &self.input_name
    }

    /// Get model input shape
    pub fn input_shape(&self) -> &[usize] {
        &self.input_shape
    }

    /// Get model output names
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// Get model output shapes
    pub fn output_shapes(&self) -> &[Vec<usize>] {
        &self.output_shapes
    }

    /// Get debouncing config
    pub fn confidence_threshold(&self) -> f32 {
        self.confidence_threshold
    }

    pub fn n_of_m_frames(&self) -> usize {
        self.n_of_m_frames
    }

    pub fn cooldown_frames(&self) -> usize {
        self.cooldown_frames
    }

    /// Check if currently in cooldown
    pub fn is_in_cooldown(&self) -> bool {
        *self.cooldown_remaining.lock() > 0
    }

    /// Get remaining cooldown frames
    pub fn cooldown_remaining(&self) -> usize {
        *self.cooldown_remaining.lock()
    }

    /// Check if raw debug mode is enabled
    pub fn is_debug_raw(&self) -> bool {
        self.debug_raw
    }
}

/// Raw violence detection (before debouncing)
#[derive(Clone, Debug)]
pub struct ViolenceDetection {
    pub class_id: i64,
    pub confidence: f32,
    pub bbox: [f32; 4], // In model input space (512x512)
}

/// Debounced violence result
#[derive(Clone, Debug)]
pub struct ViolenceResult {
    pub detections: Vec<ViolenceDetection>,
    pub violence_alert: bool,
    pub max_confidence: f32,
    pub inference_ms: f32,
}

fn nms(mut detections: Vec<ViolenceDetection>, iou_threshold: f32) -> Vec<ViolenceDetection> {
    detections.sort_by(|a, b| b.confidence.partial_cmp(&a.confidence).unwrap());
    let mut keep: Vec<ViolenceDetection> = Vec::new();
    while let Some(current) = detections.pop() {
        if !keep.iter().any(|k: &ViolenceDetection| iou(&current.bbox, &k.bbox) > iou_threshold) {
            keep.push(current);
        }
    }
    keep
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    if area_a + area_b - inter <= 0.0 { 0.0 } else { inter / (area_a + area_b - inter) }
}