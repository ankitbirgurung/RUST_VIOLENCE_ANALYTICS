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
use std::time::Instant;

use crate::{Detection, Mask, SEG_INPUT_SIZE as INPUT_SIZE, PERSON_CLASS_ID, PERSON_CONF_THRESHOLD, OTHER_CONF_THRESHOLD, IOU_THRESHOLD, COCO_NAMES};

/// Per-class confidence gates.
fn conf_threshold(class_id: i64) -> f32 {
    if class_id == PERSON_CLASS_ID { PERSON_CONF_THRESHOLD } else { OTHER_CONF_THRESHOLD }
}

fn class_name(id: i64) -> &'static str {
    COCO_NAMES.get(id as usize).copied().unwrap_or("object")
}

/// YOLO Segmentation Model (yolo26x-seg.onnx)
/// Input: 640x640 RGB, Output: detections + mask prototypes
pub struct SegYolo26 {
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
}

impl SegYolo26 {
    pub fn new(env: &Environment, model_path: &str) -> Result<Self> {
        let path = Path::new(model_path);
        if !path.exists() {
            anyhow::bail!("Segmentation model not found at: {}", model_path);
        }

        // Try GPU providers first (DirectML needs no cuDNN), then fall back to CPU.
        let attempts: Vec<(&str, Vec<ort::ep::ExecutionProviderDispatch>)> = vec![
            ("DirectML (GPU)", vec![ort::ep::DirectML::default().build()]),
            ("CUDA (GPU)", vec![CUDA::default().build()]),
            ("CPU", vec![ort::ep::CPU::default().build()]),
        ];

        let mut last_err = String::new();
        for (name, providers) in attempts {
            println!("[SegYolo26] Trying provider: {}...", name);
            let session = match Self::try_load_with_provider(env, model_path, || providers) {
                Ok(s) => s,
                Err(e) => {
                    println!("[SegYolo26]   {} failed to build session: {:?}", name, e);
                    last_err = format!("{:?}", e);
                    continue;
                }
            };

            let input_name = session.inputs()[0].name().to_string();
            let output_names: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
            // In ort 2.0, shapes are not directly accessible from Outlet.
            // We'll use known default shapes for logging.
            let input_shape = vec![1, 3, INPUT_SIZE, INPUT_SIZE];
            let output_shapes: Vec<Vec<usize>> = session.outputs().iter()
                .map(|_| vec![]) // Placeholder - actual shapes discovered at runtime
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
            };

            // Validate the provider with a dummy inference before trusting it
            let dummy = Array4::<f32>::zeros((1, 3, INPUT_SIZE, INPUT_SIZE));
            match model.detect(dummy) {
                Ok(_) => {
                    println!("[SegYolo26] Model loaded successfully on {}!", name);
                    println!("[SegYolo26]   Input: {} {:?}", input_name, input_shape);
                    for (name, shape) in output_names.iter().zip(output_shapes.iter()) {
                        println!("[SegYolo26]   Output: {} {:?}", name, shape);
                    }
                    return Ok(model);
                }
                Err(e) => {
                    println!("[SegYolo26]   {} failed validation inference: {}", name, e);
                    last_err = e.to_string();
                }
            }
        }

        anyhow::bail!("[SegYolo26] All execution providers failed. Last error: {}", last_err)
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

    pub fn detect(&mut self, input_tensor: Array4<f32>) -> Result<Vec<Detection>> {
        let infer_start = Instant::now();

        let shape = input_tensor.shape().to_vec();
        let data = input_tensor.into_raw_vec_and_offset().0;
        let input_value = Tensor::from_array((shape, data))?;

        let inputs = ort::inputs![self.input_name.as_str() => &input_value];
        let outputs = self.session.run(inputs)
            .map_err(|e| anyhow::anyhow!("Inference failed: {:?}", e))?;

        // Extract EVERY output tensor
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for (name, value) in &outputs {
            let (s, d) = value.try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("Failed to extract output tensor: {:?}", e))?;
            tensors.push((name.to_string(), s.iter().map(|&x| x as usize).collect(), d.to_vec()));
        }
        drop(outputs);

        // Classify tensors by shape:
        //   proto:  [1, 32, H, W]  — per-instance mask prototypes (seg models)
        //   dets:   [1, N, 6] / [1, N, 38] (end-to-end) or [1, C, N] (standard)
        //   coeffs: [1, N, 32]     — mask coefficients when not folded into the detection rows
        let proto = tensors.iter().find(|(_, s, _)| s.len() == 4 && s[1] == 32);
        let coeffs = tensors.iter().find(|(_, s, _)| s.len() == 3 && s[2] == 32);
        let det_idx = tensors.iter().position(|(_, s, _)| {
            s.len() == 3 && (s[2] == 6 || s[2] == 38 || s[1] == 84 || s[2] == 84 || s[1] == 116 || s[2] == 116)
        });

        let Some(det_idx) = det_idx else {
            let shapes: Vec<&Vec<usize>> = tensors.iter().map(|(_, s, _)| s).collect();
            anyhow::bail!("[SegYolo26] Unrecognized model output shapes: {:?}", shapes);
        };
        let (_, det_shape, det_data) = &tensors[det_idx];
        let proto_ref = proto.map(|(_, s, d)| (d.as_slice(), s[2], s[3]));
        let coeffs_ref = coeffs.map(|(_, _, d)| d.as_slice());

        let detections = if det_shape.len() == 3 && (det_shape[2] == 6 || det_shape[2] == 38) {
            self.parse_end_to_end(det_data, det_shape, coeffs_ref, proto_ref)
        } else {
            self.parse_standard(det_data, det_shape, proto_ref)
        }?;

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

        Ok(detections)
    }

    fn parse_end_to_end(
        &self,
        data: &[f32],
        shape: &[usize],
        coeffs_sep: Option<&[f32]>,
        proto: Option<(&[f32], usize, usize)>,
    ) -> Result<Vec<Detection>> {
        let num_dets = shape[1];
        let stride = shape[2];
        // Seg rows are [x1,y1,x2,y2,score,class, mask_coeff × 32]
        let fold = stride >= 38;
        let mut detections = Vec::new();

        for i in 0..num_dets {
            let base = i * stride;
            if base + 5 >= data.len() { break; }
            let x1 = data[base + 0];
            let y1 = data[base + 1];
            let x2 = data[base + 2];
            let y2 = data[base + 3];
            let score = data[base + 4];
            let class_id = data[base + 5] as i64;

            if score >= conf_threshold(class_id) {
                let coeffs: Option<Vec<f32>> = if fold && base + 38 <= data.len() {
                    Some(data[base + 6..base + 38].to_vec())
                } else if let Some(cd) = coeffs_sep {
                    cd.get(i * 32..i * 32 + 32).map(|s| s.to_vec())
                } else {
                    None
                };
                let mask = match (coeffs, proto) {
                    (Some(c), Some((p, ph, pw))) => Some(decode_mask(&c, p, ph, pw, [x1, y1, x2, y2])),
                    _ => None,
                };
                detections.push(Detection {
                    class_id,
                    confidence: score,
                    bbox: [x1, y1, x2, y2],
                    mask,
                });
            }
        }
        Ok(detections)
    }

    fn parse_standard(&self, data: &[f32], shape: &[usize], proto: Option<(&[f32], usize, usize)>) -> Result<Vec<Detection>> {
        let (num_classes, num_boxes, is_transposed, mask_offset) = if shape.len() == 3 {
            if shape[1] == 84 && shape[2] == 8400 {
                (80, 8400, false, 0usize)
            } else if shape[1] == 116 && shape[2] == 8400 {
                // seg: 4 box + 80 class + 32 mask-coefficient channels
                (80, 8400, false, 84usize)
            } else if shape[1] == 8400 && shape[2] == 84 {
                (80, 8400, true, 0usize)
            } else if shape[1] == 8400 && shape[2] == 116 {
                (80, 8400, true, 84usize)
            } else if shape[1] > shape[2] {
                ((shape[2].saturating_sub(4)) as usize, shape[1], false, 0usize)
            } else {
                ((shape[1].saturating_sub(4)) as usize, shape[2], true, 0usize)
            }
        } else {
            (80, 8400, false, 0usize)
        };
        // Row length for the transposed layout (box + classes + mask coeffs)
        let row_len = 4 + num_classes + if mask_offset > 0 { 32 } else { 0 };

        let mut detections = Vec::new();

        for i in 0..num_boxes {
            let (cx, cy, w, h) = if is_transposed {
                let base = i * row_len;
                if base + 3 >= data.len() { continue; }
                (data[base + 0], data[base + 1], data[base + 2], data[base + 3])
            } else {
                let stride = num_boxes;
                if i >= stride { continue; }
                if 3 * stride + i >= data.len() { continue; }
                (data[0 * stride + i], data[1 * stride + i], data[2 * stride + i], data[3 * stride + i])
            };

            let mut best_class = 0;
            let mut best_score = 0.0f32;

            for c in 0..num_classes {
                let score = if is_transposed {
                    let base = i * row_len;
                    if base + 4 + c >= data.len() { continue; }
                    data[base + 4 + c]
                } else {
                    let stride = num_boxes;
                    if (4 + c) * stride + i >= data.len() { continue; }
                    data[(4 + c) * stride + i]
                };
                if score > best_score {
                    best_score = score;
                    best_class = c as i64;
                }
            }

            if best_score >= conf_threshold(best_class) {
                let x1 = cx - w / 2.0;
                let y1 = cy - h / 2.0;
                let x2 = cx + w / 2.0;
                let y2 = cy + h / 2.0;
                // Mask coefficients ride along in the 32 extra channels
                let mask = if mask_offset > 0 {
                    if let Some((p, ph, pw)) = proto {
                        let coeffs: Option<Vec<f32>> = if is_transposed {
                            let base = i * row_len;
                            (base + mask_offset + 32 <= data.len())
                                .then(|| data[base + mask_offset..base + mask_offset + 32].to_vec())
                        } else {
                            let stride = num_boxes;
                            Some((0..32).map(|c| *data.get((mask_offset + c) * stride + i).unwrap_or(&0.0)).collect())
                        };
                        coeffs.and_then(|c| Some(decode_mask(&c, p, ph, pw, [x1, y1, x2, y2])))
                    } else {
                        None
                    }
                } else {
                    None
                };
                detections.push(Detection {
                    class_id: best_class,
                    confidence: best_score,
                    bbox: [x1, y1, x2, y2],
                    mask,
                });
            }
        }
        Ok(nms(detections, IOU_THRESHOLD))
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
}

/// Decode one instance mask: sigmoid(Σ coeffs[c] · proto[c]) > 0.5, i.e.
/// Σ > 0, evaluated only inside the detection's box so letterbox padding
/// can't leak into the silhouette. `bbox_input` is in 640×640 model space.
fn decode_mask(coeffs: &[f32], proto: &[f32], ph: usize, pw: usize, bbox_input: [f32; 4]) -> Mask {
    let mut data = vec![0u8; ph * pw];
    let n_ch = coeffs.len().min(32);
    if pw == 0 || ph == 0 || proto.len() < n_ch * ph * pw {
        return Mask { width: pw, height: ph, data };
    }
    // Model-input space → proto grid (160×160 for a 640 input)
    let rx = INPUT_SIZE as f32 / pw as f32;
    let ry = INPUT_SIZE as f32 / ph as f32;
    let x1 = (bbox_input[0] / rx).floor().clamp(0.0, (pw - 1) as f32) as usize;
    let y1 = (bbox_input[1] / ry).floor().clamp(0.0, (ph - 1) as f32) as usize;
    let x2 = (bbox_input[2] / rx).ceil().clamp(1.0, pw as f32) as usize;
    let y2 = (bbox_input[3] / ry).ceil().clamp(1.0, ph as f32) as usize;
    if x2 <= x1 || y2 <= y1 {
        return Mask { width: pw, height: ph, data };
    }
    for y in y1..y2 {
        for x in x1..x2 {
            let i = y * pw + x;
            let mut acc = 0.0f32;
            for c in 0..n_ch {
                acc += coeffs[c] * proto[c * ph * pw + i];
            }
            if acc > 0.0 {
                data[i] = 1;
            }
        }
    }
    Mask { width: pw, height: ph, data }
}

fn nms(mut detections: Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    detections.sort_by(|a, b| b.confidence.partial_cmp(&a.confidence).unwrap());
    let mut keep: Vec<Detection> = Vec::new();
    while let Some(current) = detections.pop() {
        if !keep.iter().any(|k: &Detection| iou(&current.bbox, &k.bbox) > iou_threshold) {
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