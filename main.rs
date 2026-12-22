use anyhow::{Context, Result};
use eframe::egui;
use egui::{
    Color32, Pos2, Rect, Rounding, Stroke, Vec2, ViewportBuilder, Align2, FontId, Id, LayerId,
    Order, RichText, ComboBox,
    Ui, Sense,
};
use image::{ImageBuffer, Rgba};
use ndarray::Array4;
use ort::environment::{init, Environment};
use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use windows::Win32::UI::HiDpi::{SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2};
use windows::Win32::UI::WindowsAndMessaging::{
    FindWindowW, GetCursorPos, SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE,
};
use windows::Win32::Foundation::{CloseHandle, HWND, POINT};
use windows::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_FORMAT, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::core::{PCWSTR, PWSTR};

// ─── Local Modules ────────────────────────────────────────────────────────────
mod vision;
use vision::{SegYolo26, ViolenceYolo26, ViolenceDetection, ViolenceResult, TemporalClassifier};

// ─── Constants ────────────────────────────────────────────────────────────────
const SEG_MODEL_PATH: &str = "twitch_yolo_detector/models/yolo26x-seg.onnx";
const VIOLENCE_MODEL_PATH: &str = "twitch_yolo_detector/models/violence_yolo.onnx";
const SEG_INPUT_SIZE: usize = 640;
const VIOLENCE_INPUT_SIZE: usize = 320; // violence_yolo.onnx expects 320x256
const VIOLENCE_INPUT_WIDTH: usize = 256;
const PERSON_CLASS_ID: i64 = 0;
const PERSON_CONF_THRESHOLD: f32 = 0.50;
const OTHER_CONF_THRESHOLD: f32 = 0.66;
const IOU_THRESHOLD: f32 = 0.45;
const DEFAULT_FPS: u32 = 6;
const MIN_FPS: u32 = 5;
const MAX_FPS: u32 = 30;

// Violence debouncing defaults - ADJUSTED FOR violence_yolo.onnx
// This model outputs very low confidence scores (max ~0.02-0.03) for frame-level detections
// The temporal classifier handles the actual violence classification
const VIOLENCE_CONF_THRESHOLD: f32 = 0.05;        // Base threshold - filter very low conf
const VIOLENCE_HIGH_CONF_THRESHOLD: f32 = 0.10;   // High-confidence threshold for alert
const VIOLENCE_N_OF_M: usize = 8;                 // Need 8-frame window (more stable)
const VIOLENCE_MIN_HIGH_CONF_FRAMES: usize = 4;   // At least 4 frames with high-conf in window
const VIOLENCE_COOLDOWN: usize = 30;              // 5s cooldown at 6 FPS (prevents re-alert on same incident)
const VIOLENCE_STRIDE: usize = 1;                 // Run every frame for responsiveness
const VIOLENCE_MIN_BOX_AREA: f32 = 0.02;          // Min 2% of frame area (filters noise/small gestures)

// Temporal Classifier settings (two-stage pipeline: violence_yolo -> temporal_classifier)
// violence_yolo.onnx outputs features [1, 896, 15] per frame
// Temporal classifier expects sequence of 8 frames: [1, 8, 896, 15]
// Based on Python: TOTAL_TIME_DETECT=2.5, FRAME_PER_DETECT=8
const TEMPORAL_MODEL_PATH: &str = "twitch_yolo_detector/models/temporal_classifier.onnx";
const TEMPORAL_SEQ_LEN: usize = 8;                // Number of frames in temporal window (from Python: FRAME_PER_DETECT=8)
const TEMPORAL_FEATURE_H: usize = 896;            // Feature height from violence_yolo
const TEMPORAL_FEATURE_W: usize = 15;             // Feature width from violence_yolo
const TEMPORAL_VIOLENCE_THRESHOLD: f32 = 0.88;    // Violence probability threshold (88% threshold)
const TEMPORAL_COOLDOWN_SEC: f32 = 20.0;          // 20 second cooldown between temporal alerts (reduces duplicate alerts)



// COCO-80 class names, in YOLO26x output order (class 0 = person)
const COCO_NAMES: [&str; 80] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
];

fn class_name(id: i64) -> &'static str {
    COCO_NAMES.get(id as usize).copied().unwrap_or("object")
}

// ─── Types ────────────────────────────────────────────────────────────────────
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AppState {
    Idle,
    BoxDrawn,
    Detecting,
    Selecting,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CaptureRegion {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
}

/// Binary instance mask in model-input (letterbox) space, row-major.
/// Produced only by segmentation models.
#[derive(Clone, Debug)]
struct Mask {
    width: usize,
    height: usize,
    data: Vec<u8>, // 1 = foreground
}

/// All person masks composited into one RGBA layer (model-input space),
/// painted as a single texture so every cutout shares the same red.
#[derive(Clone, Debug)]
struct MaskOverlay {
    width: usize,
    height: usize,
    pixels: Vec<u8>, // RGBA
}

#[derive(Clone, Debug)]
struct Detection {
    class_id: i64,
    confidence: f32,
    bbox: [f32; 4],
    /// Instance silhouette (seg models only); None → draw a rectangle.
    mask: Option<Mask>,
}

#[derive(Clone, Debug)]
struct CaptureTarget {
    /// Full window title (the HTML <title> for browsers) — used only as a
    /// matching fallback; it changes on every navigation.
    title: String,
    /// Display name for the UI: the app name (e.g. "Brave Browser"),
    /// never the page title.
    label: String,
    is_fullscreen: bool,
    /// Stable window handle (HWND) captured at enumeration time. Browser
    /// tabs change their title constantly, so matching must not rely on it.
    id: Option<u32>,
}

impl CaptureTarget {
    fn fullscreen() -> Self {
        Self {
            title: "Full Screen".to_string(),
            label: "Full Screen".to_string(),
            is_fullscreen: true,
            id: None,
        }
    }

    /// True if `other` refers to the same window: match by stable id when
    /// both sides have one, otherwise fall back to the title.
    fn matches(&self, other: &CaptureTarget) -> bool {
        match (self.id, other.id) {
            (Some(a), Some(b)) => a == b,
            _ => self.title == other.title,
        }
    }
}

/// Frame data from the capture producer thread
#[derive(Clone, Debug)]
struct FrameData {
    image: ImageBuffer<Rgba<u8>, Vec<u8>>,
    timestamp: Instant,
}

/// Persistent violence alert with timestamp - stays in log until dismissed
#[derive(Clone, Debug)]
struct ViolenceAlert {
    timestamp: String,           // Human-readable timestamp
    timestamp_secs: u64,         // Unix timestamp for sorting
    confidence: f32,             // Max confidence that triggered alert
    dismissed: bool,             // User dismissed this alert
}

impl ViolenceAlert {
    fn new(confidence: f32) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        let datetime = chrono::DateTime::<chrono::Local>::from(SystemTime::now());
        let timestamp = datetime.format("%H:%M:%S%.3f").to_string();
        Self {
            timestamp,
            timestamp_secs: now,
            confidence,
            dismissed: false,
        }
    }
}

/// Complete inference result snapshot for GUI
#[derive(Clone, Debug)]
struct InferenceSnapshot {
    // Segmentation results
    detections: Vec<Detection>,
    mask_overlay: Option<MaskOverlay>,
    seg_inference_ms: f32,
    seg_preprocess_ms: f32,
    seg_effective_fps: f32,

    // Violence detection results (frame-level)
    violence_detections: Vec<ViolenceDetection>,
    violence_alert: bool,
    violence_max_confidence: f32,
    violence_inference_ms: f32,
    violence_preprocess_ms: f32,
    violence_effective_fps: f32,
    violence_cooldown_remaining: usize,

    // Temporal classification results (sequence-level)
    temporal_violence_prob: f32,

    // Shared
    capture_ms: f32,
    frame_timestamp: Option<Instant>,
}

impl Default for InferenceSnapshot {
    fn default() -> Self {
        Self {
            detections: Vec::new(),
            mask_overlay: None,
            seg_inference_ms: 0.0,
            seg_preprocess_ms: 0.0,
            seg_effective_fps: 0.0,
            violence_detections: Vec::new(),
            violence_alert: false,
            violence_max_confidence: 0.0,
            violence_inference_ms: 0.0,
            violence_preprocess_ms: 0.0,
            violence_effective_fps: 0.0,
            violence_cooldown_remaining: 0,
            temporal_violence_prob: 0.0,
            capture_ms: 0.0,
            frame_timestamp: None,
        }
    }
}

/// Shared state between UI, capture producer, and inference workers
struct SharedState {
    // Models (loaded on background thread)
    seg_model: Arc<Mutex<Option<SegYolo26>>>,
    violence_model: Arc<Mutex<Option<ViolenceYolo26>>>,
    temporal_model: Arc<Mutex<Option<TemporalClassifier>>>,
    model_loaded: Arc<AtomicBool>,

    // Capture configuration
    capture_region: Arc<Mutex<Option<CaptureRegion>>>,
    capture_target: Arc<Mutex<CaptureTarget>>,
    available_targets: Arc<Mutex<Vec<CaptureTarget>>>,

    // Latest frame slot (bounded, drop stale frames)
    latest_frame: Arc<Mutex<Option<FrameData>>>,
    frame_version: Arc<AtomicU64>,

    // Inference results for GUI
    latest_snapshot: Arc<Mutex<InferenceSnapshot>>,
    snapshot_version: Arc<AtomicU64>,

    // Control
    running: Arc<AtomicBool>,
    selector: Arc<Mutex<RegionSelector>>,
    app_state: Arc<Mutex<AppState>>,
    fps: Arc<AtomicU32>,
    target_fps: Arc<AtomicU32>,
    last_error: Arc<Mutex<Option<String>>>,
    selection_screenshot: Arc<Mutex<Option<ImageBuffer<Rgba<u8>, Vec<u8>>>>>,
    selection_origin: Arc<Mutex<(i32, i32)>>,
    screenshot_version: Arc<AtomicU64>,

    // Diagnostics
    worker_thread_ids: Arc<Mutex<Vec<String>>>,

    // Persistent violence alert log
    violence_alerts: Arc<Mutex<Vec<ViolenceAlert>>>,

    // Temporal pipeline: feature buffer and alerts
    feature_buffer: Arc<Mutex<Vec<Vec<f32>>>>,  // Circular buffer of features
    temporal_alerts: Arc<Mutex<Vec<TemporalAlert>>>,
}

/// Temporal classifier alert with timestamp
#[derive(Clone, Debug)]
struct TemporalAlert {
    timestamp: String,
    violence_prob: f32,
    dismissed: bool,
    frame_timestamp: Instant, // For cooldown tracking
}

impl TemporalAlert {
    fn new(prob: f32) -> Self {
        let datetime = chrono::DateTime::<chrono::Local>::from(SystemTime::now());
        let timestamp = datetime.format("%H:%M:%S%.3f").to_string();
        Self { timestamp, violence_prob: prob, dismissed: false, frame_timestamp: Instant::now() }
    }
}

impl SharedState {
    fn new(env: Environment) -> Self {
        let seg_model = Arc::new(Mutex::new(None));
        let violence_model = Arc::new(Mutex::new(None));
        let temporal_model = Arc::new(Mutex::new(None));
        let model_loaded = Arc::new(AtomicBool::new(false));
        let last_error = Arc::new(Mutex::new(None));

        // Load models in background thread
        let seg_model_clone = seg_model.clone();
        let violence_model_clone = violence_model.clone();
        let temporal_model_clone = temporal_model.clone();
        let model_loaded_clone = model_loaded.clone();
        let last_error_clone = last_error.clone();
        let env_clone = env.clone();

        thread::spawn(move || {
            // Load segmentation model
            match SegYolo26::new(&env_clone, SEG_MODEL_PATH) {
                Ok(m) => {
                    println!("[Main] Segmentation model loaded");
                    *seg_model_clone.lock() = Some(m);
                }
                Err(e) => {
                    let err = format!("[SegYolo26] Failed to load: {}", e);
                    eprintln!("{}", err);
                    *last_error_clone.lock() = Some(err);
                    return;
                }
            }

            // Load violence detection model (feature extractor)
            match ViolenceYolo26::new(
                &env_clone,
                VIOLENCE_MODEL_PATH,
                VIOLENCE_CONF_THRESHOLD,           // 0.80 - base threshold
                VIOLENCE_HIGH_CONF_THRESHOLD,      // 0.90 - high confidence for alert
                VIOLENCE_N_OF_M,                   // 8 - window size
                VIOLENCE_MIN_HIGH_CONF_FRAMES,     // 4 - min high-conf frames in window
                VIOLENCE_COOLDOWN,                 // 30 - cooldown frames (5s at 6 FPS)
                VIOLENCE_MIN_BOX_AREA,             // 0.02 - min box area ratio (2%)
                VIOLENCE_INPUT_SIZE,               // 320 - model input height
                VIOLENCE_INPUT_WIDTH,              // 256 - model input width
            ) {
                Ok(m) => {
                    println!("[Main] Violence feature extractor loaded");
                    *violence_model_clone.lock() = Some(m);
                }
                Err(e) => {
                    let err = format!("[ViolenceYolo26] Failed to load: {}", e);
                    eprintln!("{}", err);
                    *last_error_clone.lock() = Some(err);
                    return;
                }
            }

            // Load temporal classifier model
            match TemporalClassifier::new(
                &env_clone,
                TEMPORAL_MODEL_PATH,
                TEMPORAL_SEQ_LEN,
                TEMPORAL_FEATURE_H,
                TEMPORAL_FEATURE_W,
            ) {
                Ok(m) => {
                    println!("[Main] Temporal classifier loaded");
                    *temporal_model_clone.lock() = Some(m);
                }
                Err(e) => {
                    let err = format!("[TemporalClassifier] Failed to load: {}", e);
                    eprintln!("{}", err);
                    *last_error_clone.lock() = Some(err);
                    return;
                }
            }

            model_loaded_clone.store(true, Ordering::SeqCst);
        });

        let available_targets = enumerate_windows();

        Self {
            seg_model,
            violence_model,
            model_loaded,
            capture_region: Arc::new(Mutex::new(None)),
            capture_target: Arc::new(Mutex::new(CaptureTarget::fullscreen())),
            available_targets: Arc::new(Mutex::new(available_targets)),
            latest_frame: Arc::new(Mutex::new(None)),
            frame_version: Arc::new(AtomicU64::new(0)),
            latest_snapshot: Arc::new(Mutex::new(InferenceSnapshot::default())),
            snapshot_version: Arc::new(AtomicU64::new(0)),
            running: Arc::new(AtomicBool::new(false)),
            selector: Arc::new(Mutex::new(RegionSelector::new())),
            app_state: Arc::new(Mutex::new(AppState::Idle)),
            fps: Arc::new(AtomicU32::new(0)),
            target_fps: Arc::new(AtomicU32::new(DEFAULT_FPS)),
            last_error,
            selection_screenshot: Arc::new(Mutex::new(None)),
            selection_origin: Arc::new(Mutex::new((0, 0))),
            screenshot_version: Arc::new(AtomicU64::new(0)),
            worker_thread_ids: Arc::new(Mutex::new(Vec::new())),
            violence_alerts: Arc::new(Mutex::new(Vec::new())),
            temporal_model,
            feature_buffer: Arc::new(Mutex::new(Vec::new())),
            temporal_alerts: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn start_detection(&self) {
        if self.capture_region.lock().is_some() && !self.running.load(Ordering::SeqCst) {
            self.running.store(true, Ordering::SeqCst);
            *self.app_state.lock() = AppState::Detecting;
            self.clear_error();
            self.spawn_workers();
        }
    }

    fn start_fullscreen_test(&self) {
        if !self.running.load(Ordering::SeqCst) {
            if let Ok(monitors) = xcap::Monitor::all() {
                let monitor = monitors.iter()
                    .find(|m| m.is_primary().unwrap_or(false))
                    .or_else(|| monitors.first());
                if let Some(monitor) = monitor {
                    if let (Ok(x), Ok(y), Ok(w), Ok(h)) = (monitor.x(), monitor.y(), monitor.width(), monitor.height()) {
                        let fullscreen_region = CaptureRegion { x, y, width: w, height: h };
                        *self.capture_region.lock() = Some(fullscreen_region);
                    }
                }
            }
            self.running.store(true, Ordering::SeqCst);
            *self.app_state.lock() = AppState::Detecting;
            self.clear_error();
            self.spawn_workers();
        }
    }

    fn stop_detection(&self) {
        self.running.store(false, Ordering::SeqCst);
        let state = *self.app_state.lock();
        if state != AppState::Selecting {
            *self.app_state.lock() = if self.capture_region.lock().is_some() { AppState::BoxDrawn } else { AppState::Idle };
        }
    }

    fn start_selection(&self) {
        self.stop_detection();
        self.selector.lock().reset();
        match capture_selection_screenshot() {
            Ok((image, origin)) => {
                *self.selection_screenshot.lock() = Some(image);
                *self.selection_origin.lock() = origin;
                self.screenshot_version.fetch_add(1, Ordering::SeqCst);
                self.clear_error();
                *self.app_state.lock() = AppState::Selecting;
            }
            Err(e) => {
                *self.last_error.lock() = Some(format!("Screenshot failed: {}", e));
            }
        }
    }

    fn apply_selection(&self, region: CaptureRegion) {
        self.selector.lock().reset();
        *self.capture_region.lock() = Some(region);
        *self.app_state.lock() = AppState::BoxDrawn;
    }

    fn retry_selection(&self) {
        self.selector.lock().reset();
    }

    fn begin_selection_drag(&self, pos: Pos2) {
        let mut sel = self.selector.lock();
        if !sel.is_selecting() { sel.start(pos); }
    }

    fn cancel_selection(&self) {
        self.selector.lock().cancel();
        let state = *self.app_state.lock();
        if state == AppState::Selecting {
            *self.app_state.lock() = if self.capture_region.lock().is_some() { AppState::BoxDrawn } else { AppState::Idle };
        }
    }

    fn update_selection(&self, pos: Pos2) { self.selector.lock().update(pos); }

    fn set_capture_target(&self, target: CaptureTarget) { *self.capture_target.lock() = target; }

    fn refresh_targets(&self) { *self.available_targets.lock() = enumerate_windows(); }

    fn clear_error(&self) { *self.last_error.lock() = None; }
    fn get_error(&self) -> Option<String> { self.last_error.lock().clone() }

    // Alert management
    fn add_violence_alert(&self, confidence: f32) {
        let mut alerts = self.violence_alerts.lock();
        alerts.push(ViolenceAlert::new(confidence));
        // Keep only last 50 alerts
        let len = alerts.len();
        if len > 50 {
            alerts.drain(0..len - 50);
        }
    }

    fn get_violence_alerts(&self) -> Vec<ViolenceAlert> {
        self.violence_alerts.lock().clone()
    }

    fn dismiss_violence_alert(&self, index: usize) {
        let mut alerts = self.violence_alerts.lock();
        if let Some(alert) = alerts.get_mut(index) {
            alert.dismissed = true;
        }
    }

    fn dismiss_all_violence_alerts(&self) {
        let mut alerts = self.violence_alerts.lock();
        for alert in alerts.iter_mut() {
            alert.dismissed = true;
        }
    }

    fn clear_alert_list(&self) {
        let mut alerts = self.violence_alerts.lock();
        alerts.clear();
    }

    // Temporal alert management
    fn add_temporal_alert(&self, prob: f32) {
        let mut alerts = self.temporal_alerts.lock();
        alerts.push(TemporalAlert::new(prob));
        let len = alerts.len();
        if len > 50 { alerts.drain(0..len - 50); }
    }

    fn get_temporal_alerts(&self) -> Vec<TemporalAlert> {
        self.temporal_alerts.lock().clone()
    }

    fn dismiss_temporal_alert(&self, index: usize) {
        if let Some(alert) = self.temporal_alerts.lock().get_mut(index) {
            alert.dismissed = true;
        }
    }

    fn dismiss_all_temporal_alerts(&self) {
        for alert in self.temporal_alerts.lock().iter_mut() {
            alert.dismissed = true;
        }
    }

    fn clear_temporal_alert_list(&self) {
        self.temporal_alerts.lock().clear();
    }

    // Feature buffer access
    fn push_feature(&self, feature: Vec<f32>) {
        let mut buf = self.feature_buffer.lock();
        buf.push(feature);
        let len = buf.len();
        if len > TEMPORAL_SEQ_LEN { buf.drain(0..len - TEMPORAL_SEQ_LEN); }
    }

    fn get_feature_sequence(&self) -> Option<Vec<Vec<f32>>> {
        let buf = self.feature_buffer.lock();
        if buf.len() >= TEMPORAL_SEQ_LEN {
            Some(buf.iter().cloned().collect())
        } else {
            None
        }
    }

    fn set_target_fps(&self, fps: u32) {
        let fps = fps.clamp(MIN_FPS, MAX_FPS);
        self.target_fps.store(fps, Ordering::SeqCst);
    }

    fn get_target_fps(&self) -> u32 { self.target_fps.load(Ordering::SeqCst) }

    fn get_app_state(&self) -> AppState { *self.app_state.lock() }
    fn is_selecting(&self) -> bool { self.selector.lock().is_selecting() }
    fn get_selection_rect(&self) -> Option<Rect> { self.selector.lock().rect() }

    fn spawn_workers(&self) {
        // Clear previous worker thread IDs
        self.worker_thread_ids.lock().clear();

        // ─── Capture Producer Thread ─────────────────────────────────────────
        let capture_region = self.capture_region.clone();
        let capture_target = self.capture_target.clone();
        let latest_frame = self.latest_frame.clone();
        let frame_version = self.frame_version.clone();
        let running = self.running.clone();
        let last_error = self.last_error.clone();
        let app_state = self.app_state.clone();
        let worker_ids = self.worker_thread_ids.clone();

        thread::spawn(move || {
            worker_ids.lock().push(format!("capture_producer:{:?}", thread::current().id()));
            println!("[CaptureProducer] Started");

            while running.load(Ordering::SeqCst) {
                let frame_start = Instant::now();

                let frame_result = catch_unwind(AssertUnwindSafe(|| {
                    let region_opt = *capture_region.lock();
                    let Some(region) = region_opt else { return; };
                    let target = capture_target.lock().clone();
                    let capture_start = Instant::now();
                    let result = if target.is_fullscreen {
                        capture_screen_region(region)
                    } else {
                        capture_window_region(&target, region)
                    };
                    let _capture_ms = capture_start.elapsed().as_secs_f32() * 1000.0;

                    match result {
                        Ok(frame) => {
                            // Overwrite latest frame (drop stale)
                            *latest_frame.lock() = Some(FrameData {
                                image: frame,
                                timestamp: Instant::now(),
                            });
                            frame_version.fetch_add(1, Ordering::SeqCst);
                        }
                        Err(e) => {
                            let err = format!("Capture error: {}", e);
                            *last_error.lock() = Some(err.clone());
                            eprintln!("[CaptureProducer] {}", err);
                            thread::sleep(Duration::from_millis(100));
                        }
                    }
                }));

                if let Err(payload) = frame_result {
                    let msg = payload.downcast_ref::<String>().cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "unknown panic".to_string());
                    let err = format!("Capture worker crashed: {}", msg);
                    eprintln!("[CaptureProducer] {}", err);
                    *last_error.lock() = Some(err);
                    running.store(false, Ordering::SeqCst);
                    *app_state.lock() = if capture_region.lock().is_some() {
                        AppState::BoxDrawn
                    } else {
                        AppState::Idle
                    };
                    break;
                }

                // Throttle to target FPS
                let target_fps = 30; // Capture runs at max speed, inference workers throttle
                let target_ms = 1000 / target_fps.max(1) as u64;
                let elapsed_ms = frame_start.elapsed().as_millis() as u64;
                if elapsed_ms < target_ms {
                    thread::sleep(Duration::from_millis(target_ms - elapsed_ms));
                }
            }
            println!("[CaptureProducer] Stopped");
        });

        // ─── Segmentation Inference Worker (GUI/overlay path) ───────────────
        let latest_frame_seg = self.latest_frame.clone();
        let frame_version_seg = self.frame_version.clone();
        let seg_model = self.seg_model.clone();
        let latest_snapshot_seg = self.latest_snapshot.clone();
        let snapshot_version_seg = self.snapshot_version.clone();
        let running_seg = self.running.clone();
        let target_fps_seg = self.target_fps.clone();
        let last_error_seg = self.last_error.clone();
        let app_state_seg = self.app_state.clone();
        let capture_region_seg = self.capture_region.clone();
        let worker_ids_seg = self.worker_thread_ids.clone();

        thread::spawn(move || {
            worker_ids_seg.lock().push(format!("seg_inference:{:?}", thread::current().id()));
            println!("[SegInference] Started");
            let mut last_processed_version = 0u64;

            while running_seg.load(Ordering::SeqCst) {
                let frame_start = Instant::now();

                // Wait for new frame
                let frame_data = {
                    let frame_guard = latest_frame_seg.lock();
                    if let Some(frame) = frame_guard.as_ref() {
                        let current_version = frame_version_seg.load(Ordering::SeqCst);
                        if current_version == last_processed_version {
                            drop(frame_guard);
                            thread::sleep(Duration::from_millis(1));
                            continue;
                        }
                        last_processed_version = current_version;
                        frame.clone()
                    } else {
                        drop(frame_guard);
                        thread::sleep(Duration::from_millis(1));
                        continue;
                    }
                };

                let frame_result = catch_unwind(AssertUnwindSafe(|| {
                    let preprocess_start = Instant::now();
                    let input = preprocess_image_seg(&frame_data.image);
                    let preprocess_ms = preprocess_start.elapsed().as_secs_f32() * 1000.0;

                    let detections = {
                        let mut model_guard = seg_model.lock();
                        if let Some(model) = model_guard.as_mut() {
                            model.set_preprocess_ms(preprocess_ms);
                            match model.detect(input) {
                                Ok(d) => d,
                                Err(e) => {
                                    let err = format!("Segmentation inference error: {}", e);
                                    *last_error_seg.lock() = Some(err.clone());
                                    eprintln!("[SegInference] {}", err);
                                    Vec::new()
                                }
                            }
                        } else { Vec::new() }
                    };

                    // Map detections from 640x640 letterboxed input space back to original frame pixel coordinates
                    let (fw, fh) = frame_data.image.dimensions();
                    let detections = map_detections_to_frame(detections, fw, fh);
                    let mask_overlay = build_mask_overlay(&detections);

                    let seg_inference_ms = {
                        let model_guard = seg_model.lock();
                        model_guard.as_ref().map(|m| m.inference_ms()).unwrap_or(0.0)
                    };
                    let seg_effective_fps = {
                        let model_guard = seg_model.lock();
                        model_guard.as_ref().map(|m| m.effective_fps()).unwrap_or(0.0)
                    };

                    // Update snapshot (merge with existing violence results)
                    let mut snapshot = latest_snapshot_seg.lock();
                    snapshot.detections = detections;
                    snapshot.mask_overlay = mask_overlay;
                    snapshot.seg_inference_ms = seg_inference_ms;
                    snapshot.seg_preprocess_ms = preprocess_ms;
                    snapshot.seg_effective_fps = seg_effective_fps;
                    snapshot.capture_ms = frame_start.elapsed().as_secs_f32() * 1000.0; // approximate
                    snapshot.frame_timestamp = Some(frame_data.timestamp);
                    drop(snapshot);
                    snapshot_version_seg.fetch_add(1, Ordering::SeqCst);
                }));

                if let Err(payload) = frame_result {
                    let msg = payload.downcast_ref::<String>().cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "unknown panic".to_string());
                    let err = format!("Seg inference worker crashed: {}", msg);
                    eprintln!("[SegInference] {}", err);
                    *last_error_seg.lock() = Some(err);
                    running_seg.store(false, Ordering::SeqCst);
                    *app_state_seg.lock() = if capture_region_seg.lock().is_some() {
                        AppState::BoxDrawn
                    } else {
                        AppState::Idle
                    };
                    break;
                }

                // Throttle
                let target_fps = target_fps_seg.load(Ordering::SeqCst).max(1);
                let target_ms = 1000 / target_fps as u64;
                let elapsed_ms = frame_start.elapsed().as_millis() as u64;
                if elapsed_ms < target_ms {
                    thread::sleep(Duration::from_millis(target_ms - elapsed_ms));
                }
            }
            println!("[SegInference] Stopped");
        });

        // ─── Violence Detection Worker (separate thread) ─────────────────────
        let latest_frame_vio = self.latest_frame.clone();
        let frame_version_vio = self.frame_version.clone();
        let violence_model = self.violence_model.clone();
        let latest_snapshot_vio = self.latest_snapshot.clone();
        let snapshot_version_vio = self.snapshot_version.clone();
        let running_vio = self.running.clone();
        let last_error_vio = self.last_error.clone();
        let worker_ids_vio = self.worker_thread_ids.clone();
        let violence_alerts_vio = self.violence_alerts.clone();
        let feature_buffer_vio = self.feature_buffer.clone();

        thread::spawn(move || {
            worker_ids_vio.lock().push(format!("violence_inference:{:?}", thread::current().id()));
            println!("[ViolenceInference] Started");
            let mut last_processed_version = 0u64;
            let mut frame_counter = 0u64;

            while running_vio.load(Ordering::SeqCst) {
                let frame_data = {
                    let frame_guard = latest_frame_vio.lock();
                    if let Some(frame) = frame_guard.as_ref() {
                        let current_version = frame_version_vio.load(Ordering::SeqCst);
                        if current_version == last_processed_version {
                            drop(frame_guard);
                            thread::sleep(Duration::from_millis(1));
                            continue;
                        }
                        last_processed_version = current_version;
                        frame.clone()
                    } else {
                        drop(frame_guard);
                        thread::sleep(Duration::from_millis(1));
                        continue;
                    }
                };

                // Stride: only run every N frames
                frame_counter += 1;
                if frame_counter % VIOLENCE_STRIDE as u64 != 0 {
                    continue;
                }

                let frame_result = catch_unwind(AssertUnwindSafe(|| {
                    let preprocess_start = Instant::now();
                    let input = preprocess_image_violence(&frame_data.image);
                    let preprocess_ms = preprocess_start.elapsed().as_secs_f32() * 1000.0;

                    let (violence_result, features) = {
                        let mut model_guard = violence_model.lock();
                        if let Some(model) = model_guard.as_mut() {
                            model.set_preprocess_ms(preprocess_ms);
                            match model.detect(input) {
                                Ok(r) => r,
                                Err(e) => {
                                    let err = format!("Violence inference error: {}", e);
                                    *last_error_vio.lock() = Some(err.clone());
                                    eprintln!("[ViolenceInference] {}", err);
                                    (ViolenceResult {
                                        detections: Vec::new(),
                                        violence_alert: false,
                                        max_confidence: 0.0,
                                        inference_ms: 0.0,
                                    }, vec![])
                                }
                            }
                        } else {
                            (ViolenceResult {
                                detections: Vec::new(),
                                violence_alert: false,
                                max_confidence: 0.0,
                                inference_ms: 0.0,
                            }, vec![])
                        }
                    };

                    // Push features to temporal buffer
                    if !features.is_empty() {
                        let mut buf = feature_buffer_vio.lock();
                        buf.push(features);
                        let len = buf.len();
                        if len > TEMPORAL_SEQ_LEN { buf.drain(0..len - TEMPORAL_SEQ_LEN); }
                    }

                    let violence_inference_ms = {
                        let model_guard = violence_model.lock();
                        model_guard.as_ref().map(|m| m.inference_ms()).unwrap_or(0.0)
                    };
                    let violence_effective_fps = {
                        let model_guard = violence_model.lock();
                        model_guard.as_ref().map(|m| m.effective_fps()).unwrap_or(0.0)
                    };
                    let cooldown_remaining = {
                        let model_guard = violence_model.lock();
                        model_guard.as_ref().map(|m| m.cooldown_remaining()).unwrap_or(0)
                    };

                    // Update snapshot (merge with existing seg results)
                    let mut snapshot = latest_snapshot_vio.lock();
                    let was_alert = snapshot.violence_alert;
                    let now_alert = violence_result.violence_alert;
                    let max_conf = violence_result.max_confidence;
                    snapshot.violence_detections = violence_result.detections;
                    snapshot.violence_alert = now_alert;
                    snapshot.violence_max_confidence = max_conf;
                    snapshot.violence_inference_ms = violence_inference_ms;
                    snapshot.violence_preprocess_ms = preprocess_ms;
                    snapshot.violence_effective_fps = violence_effective_fps;
                    snapshot.violence_cooldown_remaining = cooldown_remaining;
                    drop(snapshot);
                    snapshot_version_vio.fetch_add(1, Ordering::SeqCst);

                    // Add to persistent alert log IMMEDIATELY on NEW alert (not sustained)
                    if now_alert && !was_alert {
                        let mut alerts = violence_alerts_vio.lock();
                        alerts.push(ViolenceAlert::new(max_conf));
                        // Keep only last 50 alerts
                        let len = alerts.len();
                        if len > 50 {
                            alerts.drain(0..len - 50);
                        }
                        // Frame-level alerts are noise; temporal classifier is the real detector
                    }
                }));

                if let Err(payload) = frame_result {
                    let msg = payload.downcast_ref::<String>().cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "unknown panic".to_string());
                    let err = format!("Violence inference worker crashed: {}", msg);
                    eprintln!("[ViolenceInference] {}", err);
                    *last_error_vio.lock() = Some(err);
                    running_vio.store(false, Ordering::SeqCst);
                    break;
                }

                // Small sleep to prevent busy-waiting
                thread::sleep(Duration::from_millis(1));
            }
            println!("[ViolenceInference] Stopped");
        });

        // ─── Temporal Classifier Worker (two-stage pipeline) ──────────────────
        let temporal_model = self.temporal_model.clone();
        let feature_buffer = self.feature_buffer.clone();
        let latest_snapshot_temp = self.latest_snapshot.clone();
        let snapshot_version_temp = self.snapshot_version.clone();
        let running_temp = self.running.clone();
        let last_error_temp = self.last_error.clone();
        let temporal_alerts_temp = self.temporal_alerts.clone();
        let worker_ids_temp = self.worker_thread_ids.clone();

        thread::spawn(move || {
            worker_ids_temp.lock().push(format!("temporal_inference:{:?}", thread::current().id()));
            println!("[TemporalInference] Started");
            let mut frame_counter = 0u64;

            while running_temp.load(Ordering::SeqCst) {
                // Check if we have enough features for temporal classification
                let feature_seq = {
                    let buf = feature_buffer.lock();
                    if buf.len() >= TEMPORAL_SEQ_LEN {
                        Some(buf.iter().cloned().collect::<Vec<_>>())
                    } else {
                        None
                    }
                };

                if let Some(feature_seq) = feature_seq {
                    frame_counter += 1;
                    // Only run temporal classifier every few frames to reduce compute
                    if frame_counter % 2 == 0 {
                        // Build input tensor: [1, seq_len, 896, 15] (from Python: (1, 8, 896, 15))
                        let mut input_data = Vec::with_capacity(TEMPORAL_SEQ_LEN * TEMPORAL_FEATURE_H * TEMPORAL_FEATURE_W);
                        for feat in &feature_seq {
                            // Each feat is [896, 15] = 13440 elements
                            input_data.extend_from_slice(feat);
                        }
                        let input = match Array4::from_shape_vec((1, TEMPORAL_SEQ_LEN, TEMPORAL_FEATURE_H, TEMPORAL_FEATURE_W), input_data) {
                            Ok(t) => t,
                            Err(e) => {
                                eprintln!("[TemporalInference] Failed to create input tensor: {}", e);
                                thread::sleep(Duration::from_millis(50));
                                continue;
                            }
                        };

                        let temporal_result = catch_unwind(AssertUnwindSafe(|| -> f32 {
                            let mut model_guard = temporal_model.lock();
                            if let Some(model) = model_guard.as_mut() {
                                match model.predict(input) {
                                    Ok((violence_prob, _)) => violence_prob,
                                    Err(e) => {
                                        let err = format!("Temporal inference error: {}", e);
                                        *last_error_temp.lock() = Some(err.clone());
                                        eprintln!("[TemporalInference] {}", err);
                                        return 0.0;
                                    }
                                }
                            } else {
                                return 0.0;
                            }
                        }));

                        match temporal_result {
                            Ok(violence_prob) => {
                                let mut snapshot = latest_snapshot_temp.lock();
                                snapshot.temporal_violence_prob = violence_prob;
                                drop(snapshot);
                                snapshot_version_temp.fetch_add(1, Ordering::SeqCst);

                                if violence_prob > TEMPORAL_VIOLENCE_THRESHOLD {
                                    let mut alerts = temporal_alerts_temp.lock();
                                    // Check cooldown: only alert if enough time has passed since last alert
                                    let should_alert = alerts.is_empty() || 
                                        alerts.last().map_or(true, |last| {
                                            last.frame_timestamp.elapsed().as_secs_f32() > TEMPORAL_COOLDOWN_SEC
                                        });
                                    if should_alert {
                                        alerts.push(TemporalAlert::new(violence_prob));
                                        let len = alerts.len();
                                        if len > 50 { alerts.drain(0..len - 50); }
                                        println!("[TemporalAlert] VIOLENCE DETECTED");
                                    }
                                }
                            }
                            Err(e) => {
                                let err = format!("Temporal inference error: {:?}", e);
                                *last_error_temp.lock() = Some(err.clone());
                                eprintln!("[TemporalInference] {}", err);
                            }
                        }
                    }
                }
                // No sleep here - run detection continuously at full speed
                // Cooldown only applies to alerting/reporting, not detection
            }
            println!("[TemporalInference] Stopped");
        });
    }
}

// ─── Preprocessing Functions ─────────────────────────────────────────────────
fn preprocess_image_seg(img: &ImageBuffer<Rgba<u8>, Vec<u8>>) -> Array4<f32> {
    let (w, h) = img.dimensions();
    let mut input = Array4::zeros((1, 3, SEG_INPUT_SIZE, SEG_INPUT_SIZE));
    let scale = (SEG_INPUT_SIZE as f32 / w as f32).min(SEG_INPUT_SIZE as f32 / h as f32);
    let new_w = (w as f32 * scale) as u32;
    let new_h = (h as f32 * scale) as u32;
    let pad_x = ((SEG_INPUT_SIZE as u32 - new_w) / 2) as usize;
    let pad_y = ((SEG_INPUT_SIZE as u32 - new_h) / 2) as usize;
    let resized = image::imageops::resize(img, new_w, new_h, image::imageops::FilterType::Triangle);
    for y in 0..new_h {
        for x in 0..new_w {
            let pixel = resized.get_pixel(x, y);
            let dst_x = x as usize + pad_x;
            let dst_y = y as usize + pad_y;
            if dst_x < SEG_INPUT_SIZE && dst_y < SEG_INPUT_SIZE {
                input[[0, 0, dst_y, dst_x]] = pixel[0] as f32 / 255.0;
                input[[0, 1, dst_y, dst_x]] = pixel[1] as f32 / 255.0;
                input[[0, 2, dst_y, dst_x]] = pixel[2] as f32 / 255.0;
            }
        }
    }
    for c in 0..3 {
        for y in 0..SEG_INPUT_SIZE {
            for x in 0..SEG_INPUT_SIZE {
                if x < pad_x || x >= pad_x + new_w as usize || y < pad_y || y >= pad_y + new_h as usize {
                    input[[0, c, y, x]] = 0.5;
                }
            }
        }
    }
    input
}

fn preprocess_image_violence(img: &ImageBuffer<Rgba<u8>, Vec<u8>>) -> Array4<f32> {
    let (w, h) = img.dimensions();
    // violence_yolo.onnx expects 320x256 (height x width)
    let target_h = VIOLENCE_INPUT_SIZE; // 320
    let target_w = VIOLENCE_INPUT_WIDTH; // 256
    let mut input = Array4::zeros((1, 3, target_h as usize, target_w as usize));
    let scale = (target_w as f32 / w as f32).min(target_h as f32 / h as f32);
    let new_w = (w as f32 * scale) as u32;
    let new_h = (h as f32 * scale) as u32;
    let pad_x = ((target_w as u32 - new_w) / 2) as usize;
    let pad_y = ((target_h as u32 - new_h) / 2) as usize;
    let resized = image::imageops::resize(img, new_w, new_h, image::imageops::FilterType::Triangle);
    for y in 0..new_h {
        for x in 0..new_w {
            let pixel = resized.get_pixel(x, y);
            let dst_x = x as usize + pad_x;
            let dst_y = y as usize + pad_y;
            if dst_x < target_w as usize && dst_y < target_h as usize {
                input[[0, 0, dst_y, dst_x]] = pixel[0] as f32 / 255.0;
                input[[0, 1, dst_y, dst_x]] = pixel[1] as f32 / 255.0;
                input[[0, 2, dst_y, dst_x]] = pixel[2] as f32 / 255.0;
            }
        }
    }
    for c in 0..3 {
        for y in 0..target_h as usize {
            for x in 0..target_w as usize {
                if x < pad_x || x >= pad_x + new_w as usize || y < pad_y || y >= pad_y + new_h as usize {
                    input[[0, c, y, x]] = 0.5;
                }
            }
        }
    }
    input
}

/// Map bounding boxes from the 640x640 letterboxed model input space
/// back to original frame pixel coordinates (inverse of preprocess_image_seg).
fn map_detections_to_frame(mut dets: Vec<Detection>, frame_w: u32, frame_h: u32) -> Vec<Detection> {
    if frame_w == 0 || frame_h == 0 { return dets; }
    let scale = (SEG_INPUT_SIZE as f32 / frame_w as f32).min(SEG_INPUT_SIZE as f32 / frame_h as f32);
    let new_w = (frame_w as f32 * scale) as u32;
    let new_h = (frame_h as f32 * scale) as u32;
    let pad_x = ((SEG_INPUT_SIZE as u32 - new_w) / 2) as f32;
    let pad_y = ((SEG_INPUT_SIZE as u32 - new_h) / 2) as f32;

    for d in dets.iter_mut() {
        let [x1, y1, x2, y2] = d.bbox;
        d.bbox = [
            ((x1 - pad_x) / scale).clamp(0.0, frame_w as f32),
            ((y1 - pad_y) / scale).clamp(0.0, frame_h as f32),
            ((x2 - pad_x) / scale).clamp(0.0, frame_w as f32),
            ((y2 - pad_y) / scale).clamp(0.0, frame_h as f32),
        ];
    }
    dets
}

/// Composite every person mask into one RGBA layer in model-input space.
/// Non-person classes keep their rectangles, so only person masks count.
fn build_mask_overlay(dets: &[Detection]) -> Option<MaskOverlay> {
    let mut w = 0usize;
    let mut h = 0usize;
    for d in dets {
        if d.class_id == PERSON_CLASS_ID {
            if let Some(m) = &d.mask {
                w = w.max(m.width);
                h = h.max(m.height);
            }
        }
    }
    if w == 0 || h == 0 {
        return None;
    }
    let mut pixels = vec![0u8; w * h * 4];
    let mut any = false;
    for d in dets {
        if d.class_id != PERSON_CLASS_ID {
            continue;
        }
        let Some(m) = &d.mask else { continue };
        if m.width != w || m.height != h {
            continue;
        }
        for i in 0..w * h {
            if m.data[i] != 0 && pixels[i * 4] == 0 {
                pixels[i * 4..i * 4 + 4].copy_from_slice(&[255, 0, 0, 35]);
                any = true;
            }
        }
    }
    any.then_some(MaskOverlay { width: w, height: h, pixels })
}

// ─── Screen Capture ───────────────────────────────────────────────────────────
fn capture_screen_region(region: CaptureRegion) -> Result<ImageBuffer<Rgba<u8>, Vec<u8>>> {
    let monitors = xcap::Monitor::all()?;
    let mut best: Option<(i64, xcap::Monitor, i32, i32, u32, u32)> = None;
    for m in monitors {
        let (Ok(mx), Ok(my), Ok(mw), Ok(mh)) = (m.x(), m.y(), m.width(), m.height()) else { continue };
        let ix1 = region.x.max(mx);
        let iy1 = region.y.max(my);
        let ix2 = (region.x + region.width as i32).min(mx + mw as i32);
        let iy2 = (region.y + region.height as i32).min(my + mh as i32);
        if ix2 <= ix1 || iy2 <= iy1 {
            continue;
        }
        let area = (ix2 - ix1) as i64 * (iy2 - iy1) as i64;
        if best.as_ref().map_or(true, |b| area > b.0) {
            best = Some((area, m, mx, my, mw, mh));
        }
    }
    let (_, monitor, mx, my, mw, mh) = best.context("No monitor found covering the capture region")?;

    let x1 = region.x.max(mx);
    let y1 = region.y.max(my);
    let x2 = (region.x + region.width as i32).min(mx + mw as i32);
    let y2 = (region.y + region.height as i32).min(my + mh as i32);
    let cw = (x2 - x1) as u32;
    let ch = (y2 - y1) as u32;
    let image = monitor.capture_region((x1 - mx) as u32, (y1 - my) as u32, cw, ch)?;
    let buffer: Vec<u8> = image.to_vec();
    ImageBuffer::<Rgba<u8>, _>::from_raw(cw, ch, buffer)
        .context("Failed to create image buffer from capture")
}

fn capture_window_region(target: &CaptureTarget, region: CaptureRegion) -> Result<ImageBuffer<Rgba<u8>, Vec<u8>>> {
    if target.is_fullscreen {
        return capture_screen_region(region);
    }
    let windows = xcap::Window::all()?;
    let window = windows.into_iter()
        .find(|w| match (target.id, w.id().ok()) {
            (Some(a), Some(b)) => a == b,
            _ => w.title().ok().map_or(false, |t| t == target.title),
        })
        .context("Target window not found (click 🔄 Refresh if the window was recreated)")?;
    let image = window.capture_image().context("Failed to capture window")?;
    let (img_w, img_h) = image.dimensions();
    let wx = window.x().unwrap_or(0);
    let wy = window.y().unwrap_or(0);

    let x1 = region.x.max(wx);
    let y1 = region.y.max(wy);
    let x2 = (region.x + region.width as i32).min(wx + img_w as i32);
    let y2 = (region.y + region.height as i32).min(wy + img_h as i32);
    if x2 <= x1 || y2 <= y1 {
        return Ok(image);
    }
    let rel_x = (x1 - wx) as u32;
    let rel_y = (y1 - wy) as u32;
    Ok(image::imageops::crop_imm(&image, rel_x, rel_y, (x2 - x1) as u32, (y2 - y1) as u32).to_image())
}

fn capture_selection_screenshot() -> Result<(ImageBuffer<Rgba<u8>, Vec<u8>>, (i32, i32))> {
    let monitors = xcap::Monitor::all().context("Failed to enumerate monitors")?;
    if monitors.is_empty() {
        anyhow::bail!("No monitors found");
    }

    let mut cursor = POINT { x: 0, y: 0 };
    unsafe { let _ = GetCursorPos(&mut cursor); };

    let under_cursor = monitors.iter().find(|m| {
        matches!(
            (m.x(), m.y(), m.width(), m.height()),
            (Ok(mx), Ok(my), Ok(mw), Ok(mh))
                if cursor.x >= mx && cursor.x < mx + mw as i32
                    && cursor.y >= my && cursor.y < my + mh as i32
        )
    });
    let monitor = under_cursor
        .or_else(|| monitors.iter().find(|m| m.is_primary().unwrap_or(false)))
        .unwrap_or(&monitors[0]);

    let image = monitor.capture_image().context("Failed to capture monitor")?;
    let origin = (monitor.x().unwrap_or(0), monitor.y().unwrap_or(0));
    Ok((image, origin))
}

fn enumerate_windows() -> Vec<CaptureTarget> {
    let mut targets = vec![CaptureTarget::fullscreen()];
    if let Ok(windows) = xcap::Window::all() {
        for w in windows {
            if let Ok(title) = w.title() {
                if !title.is_empty() {
                    let label = window_label(w.pid().unwrap_or(0), &title);
                    targets.push(CaptureTarget { title, label, is_fullscreen: false, id: w.id().ok() });
                }
            }
        }
    }
    let labels: Vec<String> = targets.iter().map(|t| t.label.clone()).collect();
    for t in targets.iter_mut() {
        if labels.iter().filter(|l| **l == t.label).count() > 1 {
            let hint: String = t.title.chars().take(24).collect();
            t.label = format!("{} — {}", t.label, hint);
        }
    }
    targets
}

fn window_label(pid: u32, title: &str) -> String {
    if let Some(name) = process_name(pid) {
        if let Some(friendly) = friendly_app_name(&name) {
            return friendly;
        }
        let mut c = name.chars();
        return match c.next() {
            Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
            None => title.to_string(),
        };
    }
    if let Some((_, app)) = title.rsplit_once(" - ").or_else(|| title.rsplit_once(" — ")) {
        let app = app.trim();
        if !app.is_empty() {
            return app.to_string();
        }
    }
    title.to_string()
}

fn process_name(pid: u32) -> Option<String> {
    if pid == 0 { return None; }
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut buf = [0u16; 1024];
        let mut size = buf.len() as u32;
        let result = QueryFullProcessImageNameW(handle, PROCESS_NAME_FORMAT(0), PWSTR(buf.as_mut_ptr()), &mut size);
        let _ = CloseHandle(handle);
        result.ok()?;
        let path = String::from_utf16_lossy(&buf[..size as usize]);
        std::path::Path::new(&path)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
    }
}

fn friendly_app_name(exe: &str) -> Option<String> {
    let name = match exe.to_ascii_lowercase().as_str() {
        "brave" => "Brave Browser",
        "chrome" => "Google Chrome",
        "msedge" => "Microsoft Edge",
        "firefox" => "Mozilla Firefox",
        "opera" => "Opera",
        "vivaldi" => "Vivaldi",
        "chromium" => "Chromium",
        "code" => "Visual Studio Code",
        "spotify" => "Spotify",
        "discord" => "Discord",
        "steam" => "Steam",
        "telegram" => "Telegram",
        "whatsapp" => "WhatsApp",
        "explorer" => "File Explorer",
        "searchhost" | "searchapp" => "Windows Search",
        "twitch_yolo_detector" => "YOLO26x Detector",
        _ => return None,
    };
    Some(name.to_string())
}

// ─── Window Exclusion ────────────────────────────────────────────────────────
fn exclude_window_from_capture(hwnd: HWND) {
    unsafe { let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE); }
}

// ─── Region Selector ─────────────────────────────────────────────────────────
struct RegionSelector {
    start_pos: Option<Pos2>,
    current_pos: Option<Pos2>,
    selecting: bool,
}

impl RegionSelector {
    fn new() -> Self { Self { start_pos: None, current_pos: None, selecting: false } }
    fn start(&mut self, pos: Pos2) { self.start_pos = Some(pos); self.current_pos = Some(pos); self.selecting = true; }
    fn update(&mut self, pos: Pos2) { if self.selecting { self.current_pos = Some(pos); } }
    fn reset(&mut self) { self.selecting = false; self.start_pos = None; self.current_pos = None; }
    fn cancel(&mut self) { self.reset(); }
    fn is_selecting(&self) -> bool { self.selecting }
    fn rect(&self) -> Option<Rect> {
        if let (Some(s), Some(e)) = (self.start_pos, self.current_pos) {
            Some(Rect::from_min_max(Pos2::new(s.x.min(e.x), s.y.min(e.y)), Pos2::new(s.x.max(e.x), s.y.max(e.y))))
        } else { None }
    }
}

// ─── Control Panel ────────────────────────────────────────────────────────────
struct ControlPanel {
    shared: Arc<SharedState>,
    preview_texture: Option<egui::TextureHandle>,
    mask_texture: Option<egui::TextureHandle>,
    preview_size: (u32, u32),
    last_frame_version: u64,
    last_snapshot_version: u64,
}

impl ControlPanel {
    fn new(shared: Arc<SharedState>) -> Self {
        Self { shared, preview_texture: None, mask_texture: None, preview_size: (0, 0), last_frame_version: 0, last_snapshot_version: 0 }
    }

    fn show(&mut self, ctx: &egui::Context) {
        let state = self.shared.get_app_state();
        let model_loaded = self.shared.model_loaded.load(Ordering::SeqCst);
        let targets = self.shared.available_targets.lock().clone();
        let current_target = self.shared.capture_target.lock().clone();
        let error_msg = self.shared.get_error();
        let current_fps = self.shared.fps.load(Ordering::SeqCst);
        let target_fps = self.shared.get_target_fps();

        // Rebuild preview texture when new frame arrives
        let frame_version = self.shared.frame_version.load(Ordering::SeqCst);
        if frame_version != self.last_frame_version {
            self.last_frame_version = frame_version;
            let frame_data = self.shared.latest_frame.lock().clone();
            if let Some(frame_data) = frame_data {
                let (w, h) = frame_data.image.dimensions();
                if w > 0 && h > 0 {
                    let color_image = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], frame_data.image.as_raw());
                    self.preview_texture = Some(ctx.load_texture("preview", color_image, Default::default()));
                    self.preview_size = (w, h);
                }
            }
        }

        // Rebuild overlay textures when new snapshot arrives
        let snapshot_version = self.shared.snapshot_version.load(Ordering::SeqCst);
        if snapshot_version != self.last_snapshot_version {
            self.last_snapshot_version = snapshot_version;
            let snapshot = self.shared.latest_snapshot.lock().clone();

            // Person-silhouette overlay
            self.mask_texture = snapshot.mask_overlay.as_ref().map(|ov| {
                let img = egui::ColorImage::from_rgba_unmultiplied([ov.width, ov.height], &ov.pixels);
                ctx.load_texture("mask_overlay", img, Default::default())
            });

            // Violence detection overlay (red boxes)
            if !snapshot.violence_detections.is_empty() {
                // Create a texture for violence boxes - we'll draw them directly in the preview
                // For now, just note we have violence detections
            }
        }

        // Right-side Alert Panel (fixed width, scrollable, doesn't affect main layout)
        egui::SidePanel::right("alert_panel")
            .resizable(false)
            .default_width(320.0)
            .width_range(280.0..=400.0)
            .show(ctx, |ui| {
                self.render_alert_panel(ui);
            });

        egui::TopBottomPanel::top("control_bar").show(ctx, |ui| {
            self.render_ui(ui, UiZone::Controls, state, model_loaded, &targets, &current_target, &error_msg, current_fps, target_fps);
        });
        egui::TopBottomPanel::bottom("info_bar").exact_height(60.0).show(ctx, |ui| {
            self.render_ui(ui, UiZone::Info, state, model_loaded, &targets, &current_target, &error_msg, current_fps, target_fps);
        });
        egui::CentralPanel::default().show(ctx, |ui| {
            self.render_ui(ui, UiZone::Preview, state, model_loaded, &targets, &current_target, &error_msg, current_fps, target_fps);
        });
    }

    fn render_ui(&mut self, ui: &mut Ui, zone: UiZone, state: AppState, model_loaded: bool, targets: &Vec<CaptureTarget>, current_target: &CaptureTarget, error_msg: &Option<String>, current_fps: u32, target_fps: u32) {
        match zone {
        UiZone::Controls => {
            ui.horizontal(|ui| {
                ui.add_space(8.0);

                ui.label(RichText::new("📹 Source:").size(13.0).strong());
                ComboBox::from_id_salt("capture_target")
                    .selected_text(&current_target.label)
                    .width(170.0)
                    .show_ui(ui, |ui| {
                        for t in targets {
                            if ui.selectable_label(current_target.matches(t), &t.label).clicked() {
                                self.shared.set_capture_target(t.clone());
                            }
                        }
                    });
                if ui.button("🔄").on_hover_text("Refresh window list").clicked() { self.shared.refresh_targets(); }
                ui.separator();

                let draw_btn = egui::Button::new(RichText::new("🎯 Draw Box").size(14.0).strong())
                    .fill(if state == AppState::Selecting { Color32::from_rgb(0, 150, 255) } else { Color32::from_rgb(60, 90, 140) })
                    .min_size([120.0, 36.0].into());
                if ui.add(draw_btn).clicked() { self.shared.start_selection(); }
                ui.add_space(8.0);

                let test_btn = egui::Button::new(RichText::new("🧪 Test Full Screen").size(14.0).strong())
                    .fill(Color32::from_rgb(180, 120, 0))
                    .min_size([140.0, 36.0].into());
                let test_resp = ui.add_enabled(state != AppState::Detecting, test_btn);
                if test_resp.clicked() {
                    self.shared.start_fullscreen_test();
                }
                test_resp.on_hover_text("Capture entire screen and run detection to verify model works");
                ui.add_space(8.0);

                let can_start = self.shared.capture_region.lock().is_some() && state != AppState::Detecting;
                let start_btn = egui::Button::new(RichText::new("▶ Start Detection").size(14.0).strong())
                    .fill(Color32::from_rgb(0, 160, 80))
                    .min_size([130.0, 36.0].into());
                if ui.add_enabled(can_start, start_btn).clicked() { self.shared.start_detection(); }
                ui.add_space(8.0);

                let stop_btn = egui::Button::new(RichText::new("⏹ Stop Detection").size(14.0).strong())
                    .fill(Color32::from_rgb(180, 60, 60))
                    .min_size([120.0, 36.0].into());
                if ui.add_enabled(state == AppState::Detecting, stop_btn).clicked() { self.shared.stop_detection(); }

                ui.add_space(16.0);

                ui.label(RichText::new("Target FPS:").size(12.0));
                let mut fps = target_fps as i32;
                ui.spacing_mut().slider_width = 60.0;
                if ui.add(egui::Slider::new(&mut fps, MIN_FPS as i32..=MAX_FPS as i32)).changed() {
                    self.shared.set_target_fps(fps as u32);
                }
            });
        }

        UiZone::Preview => {
            let avail = ui.available_size();
            let (rect, _) = ui.allocate_exact_size(Vec2::new(avail.x.max(1.0), avail.y.max(1.0)), Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 0.0, Color32::from_rgb(8, 8, 10));

            if state == AppState::Detecting {
                if let Some(texture) = &self.preview_texture {
                    let (w, h) = self.preview_size;
                    if w > 0 && h > 0 {
                        let scale = (rect.width() / w as f32).min(rect.height() / h as f32);
                        let draw_w = w as f32 * scale;
                        let draw_h = h as f32 * scale;
                        let img_rect = Rect::from_center_size(rect.center(), Vec2::new(draw_w, draw_h));

                        painter.image(texture.id(), img_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

                        // Segmentation mask overlay (person silhouettes)
                        if let Some(tex) = &self.mask_texture {
                            let scale_l = (SEG_INPUT_SIZE as f32 / w as f32).min(SEG_INPUT_SIZE as f32 / h as f32);
                            let new_w = (w as f32 * scale_l) as u32;
                            let new_h = (h as f32 * scale_l) as u32;
                            let pad_x = ((SEG_INPUT_SIZE as u32 - new_w) / 2) as f32;
                            let pad_y = ((SEG_INPUT_SIZE as u32 - new_h) / 2) as f32;
                            let uv = Rect::from_min_max(
                                Pos2::new(pad_x / SEG_INPUT_SIZE as f32, pad_y / SEG_INPUT_SIZE as f32),
                                Pos2::new((pad_x + new_w as f32) / SEG_INPUT_SIZE as f32, (pad_y + new_h as f32) / SEG_INPUT_SIZE as f32),
                            );
                            painter.image(tex.id(), img_rect, uv, Color32::WHITE);
                        }

                        // Draw detections
                        let snapshot = self.shared.latest_snapshot.lock().clone();
                        let (img_w, img_h) = (w, h);
                        if img_w > 0 && img_h > 0 {
                            let scale_x = draw_w / img_w as f32;
                            let scale_y = draw_h / img_h as f32;

                            // Segmentation detections
                            for det in &snapshot.detections {
                                let [x1, y1, x2, y2] = det.bbox;
                                let drect = Rect::from_min_max(
                                    Pos2::new(x1 * scale_x, y1 * scale_y) + img_rect.min.to_vec2(),
                                    Pos2::new(x2 * scale_x, y2 * scale_y) + img_rect.min.to_vec2(),
                                );

                                if det.class_id == PERSON_CLASS_ID {
                                    if det.mask.is_none() {
                                        painter.rect_stroke(drect, Rounding::ZERO, Stroke::new(2.0_f32, Color32::RED));
                                    }
                                    let galley = painter.layout_no_wrap("person".to_string(), FontId::proportional(12.0), Color32::BLACK);
                                    let chip_size = galley.size() + Vec2::new(8.0, 5.0);
                                    let above = drect.min.y - 3.0 - chip_size.y;
                                    let cy = if above >= img_rect.min.y { above } else { drect.min.y + 3.0 };
                                    let cx = (drect.min.x + 1.0)
                                        .clamp(img_rect.min.x + 1.0, (img_rect.max.x - chip_size.x - 1.0).max(img_rect.min.x + 1.0));
                                    let chip = Rect::from_min_size(Pos2::new(cx, cy), chip_size);
                                    painter.rect_filled(chip, Rounding::same(3.0), Color32::RED);
                                    painter.galley(chip.min + Vec2::new(4.0, 2.0), galley, Color32::BLACK);
                                } else {
                                    painter.rect_stroke(drect, Rounding::ZERO, Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 0, 80)));
                                    let text = format!("{} {:.2}", class_name(det.class_id), det.confidence);
                                    let galley = painter.layout_no_wrap(text, FontId::proportional(12.0), Color32::from_rgba_unmultiplied(255, 255, 0, 245));
                                    let chip_size = galley.size() + Vec2::new(8.0, 5.0);
                                    let above = drect.min.y - 3.0 - chip_size.y;
                                    let cy = if above >= img_rect.min.y { above } else { drect.min.y + 3.0 };
                                    let cx = (drect.min.x + 1.0)
                                        .clamp(img_rect.min.x + 1.0, (img_rect.max.x - chip_size.x - 1.0).max(img_rect.min.x + 1.0));
                                    let chip = Rect::from_min_size(Pos2::new(cx, cy), chip_size);
                                    painter.rect_filled(chip, Rounding::same(3.0), Color32::from_black_alpha(200));
                                    painter.galley(chip.min + Vec2::new(4.0, 2.0), galley, Color32::WHITE);
                                }
                            }

                        }
                    }
                } else {
                    painter.text(rect.center(), Align2::CENTER_CENTER,
                        "Waiting for first frame...", FontId::proportional(14.0), Color32::GRAY);
                }
            } else {
                painter.text(rect.center(), Align2::CENTER_CENTER,
                    "No active detection — 🎯 Draw Box, then ▶ Start Detection",
                    FontId::proportional(15.0), Color32::GRAY);
            }
        }

        UiZone::Info => {
            ui.horizontal_wrapped(|ui| {
                ui.add_space(8.0);

                // State badge
                let (color, text) = match state {
                    AppState::Idle => (Color32::GRAY, "● Idle"),
                    AppState::BoxDrawn => (Color32::YELLOW, "● Region Ready"),
                    AppState::Detecting => (Color32::GREEN, "● Detecting"),
                    AppState::Selecting => (Color32::BLUE, "● Selecting"),
                };
                ui.colored_label(color, RichText::new(text).size(12.0).strong());
                ui.separator();

                // Model status
                ui.label(RichText::new("🤖 Models:").size(12.0).strong());
                if model_loaded {
                    ui.colored_label(Color32::GREEN, "Loaded ✓");
                } else {
                    ui.colored_label(Color32::YELLOW, "Loading...");
                }
                ui.separator();

                // Region
                if let Some(region) = *self.shared.capture_region.lock() {
                    ui.label(format!("📐 {}×{} @ ({}, {}) px", region.width, region.height, region.x, region.y));
                } else {
                    ui.colored_label(Color32::GRAY, "📐 No region — 🎯 Draw Box to select one");
                }
                ui.separator();

                // Live stats
                if state == AppState::Detecting {
                    let snapshot = self.shared.latest_snapshot.lock();

                    // Segmentation stats
                    ui.label(RichText::new(format!("FPS {:>2} / target {:>2}", current_fps, target_fps)).size(11.0).monospace());
                    ui.separator();
                    ui.label(RichText::new(format!("Detections {:>2}", snapshot.detections.len())).size(11.0).monospace());
                    ui.separator();
                    ui.label(RichText::new(format!("Seg Infer {:>5.1}ms", snapshot.seg_inference_ms)).size(11.0).monospace());
                    ui.separator();
                    ui.label(RichText::new(format!("Seg Pre {:>5.1}ms", snapshot.seg_preprocess_ms)).size(11.0).monospace());
                    ui.separator();
                    ui.label(RichText::new(format!("Seg FPS {:>4.1}", snapshot.seg_effective_fps)).size(11.0).monospace());
                    ui.separator();

                    // Violence stats
                    ui.label(RichText::new(format!("Vio Infer {:>5.1}ms", snapshot.violence_inference_ms)).size(11.0).monospace());
                    ui.separator();
                    ui.label(RichText::new(format!("Vio Pre {:>5.1}ms", snapshot.violence_preprocess_ms)).size(11.0).monospace());
                    ui.separator();
                    ui.label(RichText::new(format!("Vio FPS {:>4.1}", snapshot.violence_effective_fps)).size(11.0).monospace());
                    ui.separator();
                    ui.label(RichText::new(format!("Vio MaxConf {:.2}", snapshot.violence_max_confidence)).size(11.0).monospace());
                    ui.separator();
                    if snapshot.violence_cooldown_remaining > 0 {
                        ui.colored_label(Color32::YELLOW, RichText::new(format!("Cooldown: {}", snapshot.violence_cooldown_remaining)).size(11.0).monospace());
                        ui.separator();
                    }
                    if snapshot.violence_alert {
                        ui.colored_label(Color32::RED, RichText::new("🚨 VIOLENCE ALERT").size(11.0).strong());
                        ui.separator();
                    }

                    ui.separator();
                    ui.label(RichText::new(format!("Cap {:>5.1}ms", snapshot.capture_ms)).size(11.0).monospace());
                }

                // Hotkeys hint
                ui.label(RichText::new("⌨ R draw · S start · T stop · Q quit").size(11.0).weak());

                // Errors
                if let Some(err) = error_msg {
                    ui.colored_label(Color32::RED, RichText::new(format!("⚠ {}", err)).size(11.0).strong());
                }
            });
        }
    }
    }

    /// Render the right-side alert panel (fixed width, scrollable)
    fn render_alert_panel(&mut self, ui: &mut Ui) {
        let state = self.shared.get_app_state();
        if state != AppState::Detecting {
            ui.vertical_centered(|ui| {
                ui.add_space(20.0);
                ui.colored_label(Color32::GRAY, "Start detection to monitor for violence");
            });
            return;
        }

        let alerts = self.shared.get_violence_alerts();
        
        // Header
        ui.horizontal(|ui| {
            ui.strong(RichText::new("⚠ Violence Alerts").size(16.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let active = alerts.iter().filter(|a| !a.dismissed).count();
                if active > 0 {
                    ui.colored_label(Color32::RED, RichText::new(format!("{} active", active)).size(14.0).strong());
                }
            });
        });
        ui.separator();

        if alerts.is_empty() {
            ui.vertical_centered(|ui| {
                ui.add_space(20.0);
                ui.colored_label(Color32::GREEN, "✓ No violence detected");
            });
        } else {
            // Scrollable alert list (most recent first)
            egui::ScrollArea::vertical()
                .max_height(ui.available_height() - 40.0)
                .show(ui, |ui| {
                    for (idx, alert) in alerts.iter().rev().enumerate() {
                        let actual_idx = alerts.len() - 1 - idx;
                        let alert_color = if alert.dismissed { Color32::GRAY } else { Color32::RED };
                        let alert_bg = if alert.dismissed { 
                            Color32::from_gray(35) 
                        } else { 
                            Color32::from_rgba_unmultiplied(90, 10, 10, 220) 
                        };
                        let border_color = if alert.dismissed { 
                            Color32::from_gray(60) 
                        } else { 
                            Color32::from_rgba_unmultiplied(255, 80, 80, 180) 
                        };

                        let frame = egui::Frame::none()
                            .fill(alert_bg)
                            .stroke(Stroke::new(1.5, border_color))
                            .rounding(Rounding::same(6.0))
                            .inner_margin(10.0);

                        frame.show(ui, |ui| {
                            ui.horizontal(|ui| {
                                // Alert indicator
                                if !alert.dismissed {
                                    ui.colored_label(Color32::RED, RichText::new("🔴").size(16.0));
                                } else {
                                    ui.colored_label(Color32::GRAY, RichText::new("⚪").size(16.0));
                                }

                                // Alert content
                                ui.vertical(|ui| {
                                    ui.colored_label(alert_color, 
                                        RichText::new(format!("{}  VIOLENCE DETECTED", alert.timestamp)).size(13.0).monospace());
                                    ui.colored_label(alert_color, 
                                        RichText::new(format!("Confidence: {:.1}%", alert.confidence * 100.0)).size(11.0));
                                });

                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if !alert.dismissed {
                                        if ui.small_button("✕ Dismiss").clicked() {
                                            self.shared.dismiss_violence_alert(actual_idx);
                                        }
                                    } else {
                                        ui.colored_label(Color32::GRAY, RichText::new("✓ Dismissed").size(10.0));
                                    }
                                });
                            });
                        });
                        
                        ui.add_space(6.0);
                    }

                    // Action buttons
                    let active_alerts = alerts.iter().filter(|a| !a.dismissed).count();
                    let total_alerts = alerts.len();
                    if active_alerts > 0 || total_alerts > 0 {
                        ui.add_space(8.0);
                        ui.separator();
                        ui.horizontal(|ui| {
                            if active_alerts > 0 {
                                if ui.add_sized([ui.available_width() / 2.0 - 4.0, 32.0], 
                                    egui::Button::new(RichText::new("✕ Dismiss All").size(13.0).strong())
                                    .fill(Color32::from_rgb(180, 50, 50))
                                ).clicked() {
                                    self.shared.dismiss_all_violence_alerts();
                                }
                            }
                            if total_alerts > 0 {
                                if ui.add_sized([ui.available_width() / 2.0 - 4.0, 32.0], 
                                    egui::Button::new(RichText::new("🗑 Clear List").size(13.0).strong())
                                    .fill(Color32::from_rgb(100, 50, 180))
                                ).clicked() {
                                    self.shared.clear_alert_list();
                                }
                            }
                        });
                    }
                });
        }
    }
}

/// Which slice of the UI to render
#[derive(Clone, Copy, PartialEq)]
enum UiZone {
    Controls,
    Preview,
    Info,
}

// ─── Selection Overlay ───────────────────────────────────────────────────────
struct SelectionOverlay {
    shared: Arc<SharedState>,
    texture: Option<egui::TextureHandle>,
    texture_version: u64,
    img_size: (u32, u32),
}

impl SelectionOverlay {
    fn new(shared: Arc<SharedState>) -> Self {
        Self { shared, texture: None, texture_version: 0, img_size: (0, 0) }
    }

    fn show(&mut self, ctx: &egui::Context) {
        let screen = ctx.screen_rect();
        let painter = ctx.layer_painter(LayerId::new(Order::Foreground, Id::new("selector_overlay")));

        let version = self.shared.screenshot_version.load(Ordering::SeqCst);
        if version != self.texture_version {
            self.texture_version = version;
            self.texture = None;
            if let Some(img) = self.shared.selection_screenshot.lock().as_ref() {
                let (w, h) = img.dimensions();
                if w > 0 && h > 0 {
                    let color = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], img.as_raw());
                    self.texture = Some(ctx.load_texture("selection_screenshot", color, Default::default()));
                    self.img_size = (w, h);
                }
            }
        }

        let Some(tex) = &self.texture else {
            overlay_label(&painter, screen.center(), "Capturing screen…", 18.0, Color32::WHITE);
            return;
        };

        painter.image(tex.id(), screen, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

        if let Some(rect) = self.shared.get_selection_rect() {
            painter.rect_filled(screen, Rounding::ZERO, Color32::from_black_alpha(110));
            let uv = Rect::from_min_max(
                Pos2::new((rect.min.x - screen.min.x) / screen.width().max(1.0),
                          (rect.min.y - screen.min.y) / screen.height().max(1.0)),
                Pos2::new((rect.max.x - screen.min.x) / screen.width().max(1.0),
                          (rect.max.y - screen.min.y) / screen.height().max(1.0)),
            );
            painter.image(tex.id(), rect, uv, Color32::WHITE);
            painter.rect_stroke(rect, Rounding::ZERO, Stroke::new(3.0_f32, Color32::GREEN));

            let kx = self.img_size.0 as f32 / screen.width().max(1.0);
            let ky = self.img_size.1 as f32 / screen.height().max(1.0);
            let dim = format!("{} × {} px",
                (rect.width() * kx).round() as u32,
                (rect.height() * ky).round() as u32);
            overlay_label(&painter, rect.center(), &dim, 16.0, Color32::WHITE);
        } else {
            overlay_label(&painter, screen.center(), "Click and drag to draw the capture box", 18.0, Color32::WHITE);
        }

        overlay_label(&painter,
            screen.center() + Vec2::new(0.0, screen.height() * 0.5 - 30.0),
            "Release to confirm  •  ESC to cancel", 13.0, Color32::from_gray(210));
    }
}

fn overlay_label(painter: &egui::Painter, center: Pos2, text: &str, size: f32, color: Color32) {
    let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(size), color);
    let r = Rect::from_center_size(center, galley.size()).expand(5.0);
    painter.rect_filled(r, Rounding::same(3.0), Color32::from_black_alpha(150));
    painter.galley(center - galley.size() * 0.5, galley, color);
}

// ─── Main App ─────────────────────────────────────────────────────────────────
struct YoloApp {
    shared: Arc<SharedState>,
    control_panel: ControlPanel,
    selection_overlay: SelectionOverlay,
    wda_applied: bool,
    wda_attempts: u32,
}

impl YoloApp {
    fn new(cc: &eframe::CreationContext<'_>, shared: Arc<SharedState>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals {
            window_fill: Color32::from_rgb(18, 18, 24),
            panel_fill: Color32::from_rgb(18, 18, 24),
            ..Default::default()
        });
        Self {
            shared: shared.clone(),
            control_panel: ControlPanel::new(shared.clone()),
            selection_overlay: SelectionOverlay::new(shared),
            wda_applied: false,
            wda_attempts: 0,
        }
    }
}

impl eframe::App for YoloApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let state = self.shared.get_app_state();

        // Exclude our window from screen capture
        if !self.wda_applied && self.wda_attempts < 600 {
            self.wda_attempts += 1;
            let title: Vec<u16> = "YOLO26x Twitch Detector".encode_utf16().chain(std::iter::once(0)).collect();
            if let Ok(hwnd) = unsafe { FindWindowW(None, PCWSTR(title.as_ptr())) } {
                exclude_window_from_capture(hwnd);
                self.wda_applied = true;
            }
        }

        // Hotkeys
        let selecting = state == AppState::Selecting;
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Q) { ctx.send_viewport_cmd(egui::ViewportCommand::Close); }
            if selecting { return; }
            if i.key_pressed(egui::Key::R) { self.shared.start_selection(); }
            if i.key_pressed(egui::Key::S) { if self.shared.capture_region.lock().is_some() { self.shared.start_detection(); } }
            if i.key_pressed(egui::Key::T) { self.shared.stop_detection(); }
        });

        if state == AppState::Selecting {
            let screen = ctx.screen_rect();
            let img_size = self.shared.selection_screenshot.lock().as_ref().map(|i| i.dimensions());
            let origin = *self.shared.selection_origin.lock();

            ctx.input(|i| {
                if i.pointer.button_pressed(egui::PointerButton::Primary) {
                    if let Some(pos) = i.pointer.latest_pos() {
                        self.shared.begin_selection_drag(pos);
                    }
                } else if i.pointer.button_down(egui::PointerButton::Primary) {
                    if let Some(pos) = i.pointer.latest_pos() {
                        self.shared.update_selection(pos);
                    }
                }

                if i.pointer.button_released(egui::PointerButton::Primary) && self.shared.is_selecting() {
                    if let (Some(rect), Some((iw, ih))) = (self.shared.get_selection_rect(), img_size) {
                        let kx = iw as f32 / screen.width().max(1.0);
                        let ky = ih as f32 / screen.height().max(1.0);
                        let x = origin.0 as f32 + (rect.min.x - screen.min.x) * kx;
                        let y = origin.1 as f32 + (rect.min.y - screen.min.y) * ky;
                        let w = rect.width() * kx;
                        let h = rect.height() * ky;
                        if w >= 10.0 && h >= 10.0 {
                            self.shared.apply_selection(CaptureRegion {
                                x: x.round() as i32,
                                y: y.round() as i32,
                                width: w.round() as u32,
                                height: h.round() as u32,
                            });
                        } else {
                            self.shared.retry_selection();
                        }
                    }
                }

                if i.key_pressed(egui::Key::Escape) {
                    self.shared.cancel_selection();
                }
            });

            self.selection_overlay.show(ctx);
        } else {
            self.control_panel.show(ctx);
        }

        ctx.request_repaint();
    }
}

// ─── Entry Point ──────────────────────────────────────────────────────────────
fn main() -> Result<()> {
    unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2).ok(); }
    std::fs::create_dir_all("models")?;

    // Verify model files exist at expected paths
    let seg_path = PathBuf::from(SEG_MODEL_PATH);
    let violence_path = PathBuf::from(VIOLENCE_MODEL_PATH);

    if !seg_path.exists() {
        anyhow::bail!("Segmentation model not found at: {}\nExpected path: {}", SEG_MODEL_PATH, seg_path.canonicalize().unwrap_or(seg_path).display());
    }
    if !violence_path.exists() {
        anyhow::bail!("Violence detection model not found at: {}\nExpected path: {}", VIOLENCE_MODEL_PATH, violence_path.canonicalize().unwrap_or(violence_path).display());
    }

    println!("[Main] Found segmentation model: {} ({} bytes)", SEG_MODEL_PATH, std::fs::metadata(&seg_path)?.len());
    println!("[Main] Found violence model: {} ({} bytes)", VIOLENCE_MODEL_PATH, std::fs::metadata(&violence_path)?.len());

    // Check for violence debug mode
    let violence_debug = std::env::var("VIOLENCE_RAW_DEBUG")
        .map(|v| v == "1" || v.to_lowercase() == "true")
        .unwrap_or(false);
    if violence_debug {
        println!("[Main] VIOLENCE_RAW_DEBUG=1 detected - violence detector will log raw output tensors and bypass debouncing");
        println!("[Main] To disable: unset VIOLENCE_RAW_DEBUG or set to 0");
    }

    let env = init().build().expect("Failed to create ONNX Runtime environment");
    let shared = Arc::new(SharedState::new(env));

    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_title("YOLO26x Twitch Detector")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([1150.0, 500.0])
            .with_decorations(true)
            .with_resizable(true),
        ..Default::default()
    };

    eframe::run_native(
        "YOLO26x Twitch Detector",
        options,
        Box::new(|cc| Ok(Box::new(YoloApp::new(cc, shared)))),
    ).map_err(|e| anyhow::anyhow!("eframe error: {:?}", e))
}