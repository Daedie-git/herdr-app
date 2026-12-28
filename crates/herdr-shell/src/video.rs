//! HERDR: `video(path)`: a local video file played natively.
//!
//! ffprobe reads the stream and ffmpeg decodes it into BGRA frames the size the
//! element is drawn at; the frames are shown on the element's own clock, so a
//! slow script never drops one. Only local files are read: both programs get a
//! `file:` URL and `-protocol_whitelist file`.
//!
//! Ownership: the element's state holds a [`Playback`], which holds a
//! [`Decoder`] handle and nothing that blocks. Dropping it (the element is no
//! longer drawn, the source changed, the video paused) tells the decoder's
//! supervisor thread to stop and returns at once; the supervisor kills and
//! reaps ffprobe and ffmpeg on its own thread. A paused, hidden or unloaded
//! video has no decoder running.
//!
//! At most [`MAX_DECODERS`] decoders run per app. Another video waits, showing
//! its last frame, until one stops.

use std::{
    cell::{Cell, RefCell},
    ffi::OsString,
    io::Read,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    rc::{Rc, Weak},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use gpui::{App, Bounds, Corners, Global, Pixels, RenderImage, Task, Window};
use smallvec::smallvec;

use crate::spec::CallbackId;

/// How many decoders may run at once in one app.
pub const MAX_DECODERS: usize = 4;
/// Frames decoded ahead of the one shown.
const QUEUE_FRAMES: usize = 5;
/// The largest frame decoded, as an area: 1920x1080.
const MAX_AREA: f64 = 1920.0 * 1080.0;
const MAX_FPS: f64 = 60.0;
const UNKNOWN_FPS: f64 = 30.0;
/// `on_time` is reported at most this often while playing.
const TIME_INTERVAL: Duration = Duration::from_millis(250);
/// How long a file may take to open: probing, or a run's first frame.
const STARTUP: Duration = Duration::from_secs(10);
/// A playing decoder giving nothing this long has hung.
const WATCHDOG: Duration = Duration::from_secs(3);
/// A looping run with this little left starts the next run.
const PREFETCH: Duration = Duration::from_millis(750);
/// A resize restarts the decoder once the size has held this long.
const RESIZE_SETTLE: Duration = Duration::from_millis(150);

// ---------------------------------------------------------------------------
// Where files come from
// ---------------------------------------------------------------------------

/// Where `video(path)` reads from, set by the host.
#[derive(Clone)]
struct Sources {
    /// Relative paths resolve here (the application root, like `image`).
    root: PathBuf,
    tools: Tools,
    /// Whether a decoder's wake repaints the view. Off only in tests: GPUI's
    /// test scheduler refuses a wake from another thread.
    wakes: bool,
}

impl Global for Sources {}

#[derive(Clone, Debug)]
struct Tools {
    ffprobe: OsString,
    ffmpeg: OsString,
    /// How long probing, or a decoder run's first frame, may take: a named
    /// pipe with no writer or a stalled drive otherwise holds a slot forever.
    startup: Duration,
}

impl Default for Tools {
    fn default() -> Self {
        Self { ffprobe: "ffprobe".into(), ffmpeg: "ffmpeg".into(), startup: STARTUP }
    }
}

/// Lets `video(path)` play any local file: an absolute path, or one relative
/// to `root`. Only for a host whose scripts may read the user's files anyway:
/// ffprobe and ffmpeg open the file themselves, and whatever else the file
/// names, so nothing confines them to a directory. A host that never calls
/// this has no videos.
pub fn allow_local_files(cx: &mut App, root: PathBuf) {
    let (tools, wakes) = cx.try_global::<Sources>().map_or((Tools::default(), true), |s| (s.tools.clone(), s.wakes));
    cx.set_global(Sources { root, tools, wakes });
}

/// Test hook: the programs run instead of ffprobe and ffmpeg. The test draws
/// by hand: decoders do not wake the view (see `Sources::wakes`).
#[cfg(any(test, feature = "render-test-support"))]
pub fn set_tools(cx: &mut App, ffprobe: impl Into<OsString>, ffmpeg: impl Into<OsString>) {
    let tools = Tools { ffprobe: ffprobe.into(), ffmpeg: ffmpeg.into(), startup: STARTUP };
    let root = cx.try_global::<Sources>().map(|s| s.root.clone()).unwrap_or_default();
    cx.set_global(Sources { root, tools, wakes: false });
}

/// The file a script's path names. Only lexical: this runs in paint. The file
/// itself is opened by ffprobe and ffmpeg, which fail on a missing file or a
/// directory, and which a cancel can kill.
fn resolve(root: &Path, path: &str) -> Result<PathBuf, String> {
    let given = Path::new(path);
    if given.is_absolute() {
        return Ok(given.to_path_buf());
    }
    if root.as_os_str().is_empty() {
        return Err("video is not available in this host".into());
    }
    if given.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        return Err(format!("video `{path}` is outside the application directory"));
    }
    Ok(root.join(given))
}

fn file_url(path: &Path) -> OsString {
    let mut url = OsString::from("file:");
    url.push(path.as_os_str());
    url
}

// ---------------------------------------------------------------------------
// Probing and sizing
// ---------------------------------------------------------------------------

/// What ffprobe said about the video stream.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Probe {
    index: u32,
    width: u32,
    height: u32,
    /// Sample aspect ratio, 1:1 when unknown.
    sar: (u32, u32),
    /// Whether the picture is turned a quarter (90 or 270 degrees).
    quarter_turn: bool,
    /// How the GPU chain shows it as the ordinary one does, or `None` when it
    /// cannot (4:2:2 and other chroma, an odd turn).
    gpu: Option<GpuChain>,
    fps: Option<f64>,
    duration: Option<f64>,
}

/// The GPU chain for one picture.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GpuChain {
    /// The format on the GPU and downloaded: NV12 for 4:2:0 (10-bit becomes
    /// 8-bit there), YUV 4:4:4 to keep full chroma.
    format: &'static str,
    /// The flags for the CPU conversion to BGRA (no resize is left to it).
    /// `fast_bilinear` alone blurs 4:4:4 chroma; with `full_chroma_int` it is
    /// within a level of an exact conversion.
    convert: &'static str,
    /// The turn or flip of the display matrix, applied to the small BGRA
    /// frame: ffmpeg does not apply it to frames on the GPU.
    transform: &'static str,
}

/// A display matrix, read from ffprobe's text.
fn display_matrix(data: &serde_json::Value) -> Option<Vec<i64>> {
    data["displaymatrix"]
        .as_str()?
        .lines()
        .filter_map(|line| line.split_once(':'))
        .flat_map(|(_, row)| row.split_whitespace().map(|n| n.parse::<i64>().ok()))
        .collect::<Option<Vec<_>>>()
        .filter(|numbers| numbers.len() == 9)
}

/// What a display matrix does, decided once: whether ffmpeg's own
/// autorotation turns the picture a quarter (it rounds the angle to within a
/// degree), and the filters for the GPU chain that show it the same way. The
/// GPU chain takes only exact turns and flips; `None` sends anything else
/// (89.9 degrees, a shear) to the ordinary chain, which ffmpeg turns itself.
fn display_transform(matrix: &[i64]) -> (bool, Option<&'static str>) {
    let [m0, m1, m2, m3, m4, m5, m6, m7, m8] = *matrix else { return (false, Some("")) };
    let exact = [m0, m1, m3, m4].iter().all(|m| [0, 65536, -65536].contains(m))
        && [m2, m5, m6, m7] == [0; 4]
        && m8 == 1 << 30;
    let (m0, m1, m3, m4) = (m0 as f64, m1 as f64, m3 as f64, m4 as f64);
    let (s0, s1) = (m0.hypot(m3), m1.hypot(m4));
    if s0 == 0.0 || s1 == 0.0 {
        return (false, None);
    }
    let mut theta = (m1 / s1).atan2(m0 / s0).to_degrees().round();
    theta -= 360.0 * (theta / 360.0 + 0.9 / 360.0).floor();
    let near = |angle: f64| (theta - angle).abs() < 1.0;
    let quarter = near(90.0) || near(270.0);
    if !exact {
        return (quarter, None);
    }
    (quarter, Some(if near(90.0) {
        if m3 > 0.0 { "transpose=cclock_flip" } else { "transpose=clock" }
    } else if near(180.0) {
        match (m0 < 0.0, m4 < 0.0) {
            (true, true) => "hflip,vflip",
            (true, false) => "hflip",
            (false, true) => "vflip",
            (false, false) => "",
        }
    } else if near(270.0) {
        if m3 < 0.0 { "transpose=clock_flip" } else { "transpose=cclock" }
    } else if near(0.0) {
        if m4 < 0.0 { "vflip" } else { "" }
    } else {
        return (false, None);
    }))
}

fn rational(value: Option<&serde_json::Value>, separator: char) -> Option<(f64, f64)> {
    let (n, d) = value?.as_str()?.split_once(separator)?;
    let (n, d) = (n.trim().parse::<f64>().ok()?, d.trim().parse::<f64>().ok()?);
    (n > 0.0 && d > 0.0 && n.is_finite() && d.is_finite()).then_some((n, d))
}

fn seconds(value: Option<&serde_json::Value>) -> Option<f64> {
    let value = value?;
    let n = value.as_f64().or_else(|| value.as_str()?.trim().parse().ok())?;
    (n.is_finite() && n > 0.0).then_some(n)
}

/// Reads `ffprobe -print_format json -show_streams -show_format` output.
pub(crate) fn parse_probe(json: &[u8]) -> Result<Probe, String> {
    let value: serde_json::Value =
        serde_json::from_slice(json).map_err(|error| format!("unreadable ffprobe output: {error}"))?;
    let stream = value["streams"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|stream| {
            stream["codec_type"] == "video" && stream["disposition"]["attached_pic"].as_i64() != Some(1)
        })
        .ok_or("the file has no video stream")?;
    let dimension = |key: &str| stream[key].as_u64().filter(|n| *n > 0 && *n <= 1 << 16).map(|n| n as u32);
    let (Some(width), Some(height)) = (dimension("width"), dimension("height")) else {
        return Err("the video stream has no size".into());
    };
    let sar = rational(stream.get("sample_aspect_ratio"), ':')
        .map(|(n, d)| (n as u32, d as u32))
        .filter(|(n, d)| *n > 0 && *d > 0)
        .unwrap_or((1, 1));
    let rotation = stream["side_data_list"]
        .as_array()
        .into_iter()
        .flatten()
        .find_map(|data| data["rotation"].as_f64())
        .or_else(|| stream["tags"]["rotate"].as_str()?.trim().parse().ok())
        .unwrap_or(0.0);
    // A flip has a rotation of 0: only the whole matrix tells.
    let matrix = stream["side_data_list"].as_array().into_iter().flatten().find_map(display_matrix);
    let (mut quarter_turn, transform) = match &matrix {
        Some(matrix) => display_transform(matrix),
        // Turned with no matrix to say how: the ordinary chain.
        None => ((rotation.round() as i64).rem_euclid(180) == 90, ((rotation.round() as i64).rem_euclid(360) == 0).then_some("")),
    };
    // Frames may carry their own matrix (an H.264 or HEVC orientation SEI),
    // which ffmpeg applies but the GPU chain would not: such a video goes the
    // ordinary way. Frames repeat the stream's own matrix, which is fine.
    const IDENTITY: [i64; 9] = [65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30];
    let index = stream["index"].as_u64();
    let frames_turn = value["frames"].as_array().into_iter().flatten().filter(|frame| frame["stream_index"].as_u64() == index).find_map(|frame| {
        frame["side_data_list"].as_array().into_iter().flatten().filter_map(display_matrix).find(|own| match &matrix {
            Some(matrix) => own != matrix,
            None => *own != IDENTITY,
        })
    });
    // ffmpeg turns those frames by their own matrix: the size follows it.
    if let Some(own) = &frames_turn {
        quarter_turn = display_transform(own).0;
    }
    let transform = transform.filter(|_| frames_turn.is_none());
    let pix_fmt = stream["pix_fmt"].as_str().unwrap_or("");
    let chroma = if pix_fmt.contains("420") || ["nv12", "nv21", "p010le", "p016le"].contains(&pix_fmt) {
        Some(("nv12", "fast_bilinear"))
    } else if pix_fmt.starts_with("yuv444") || pix_fmt.starts_with("yuvj444") {
        Some(("yuv444p", "fast_bilinear+full_chroma_int"))
    } else {
        None
    };
    let gpu = chroma.zip(transform).map(|((format, convert), transform)| GpuChain { format, convert, transform });
    let fps = rational(stream.get("avg_frame_rate"), '/').map(|(n, d)| n / d).filter(|fps| *fps >= 1.0);
    let duration = seconds(stream.get("duration")).or_else(|| seconds(value["format"].get("duration")));
    Ok(Probe {
        index: stream["index"].as_u64().unwrap_or(0) as u32,
        width,
        height,
        sar,
        quarter_turn,
        gpu,
        fps,
        duration,
    })
}

impl Probe {
    /// The picture's size as shown: aspect ratio and rotation applied.
    fn display(&self) -> (f64, f64) {
        let w = self.width as f64 * self.sar.0 as f64 / self.sar.1 as f64;
        let h = self.height as f64;
        if self.quarter_turn { (h, w) } else { (w, h) }
    }

    fn rate(&self) -> f64 {
        self.fps.unwrap_or(UNKNOWN_FPS).min(MAX_FPS)
    }

    /// The frame size to decode for a box of `area` device pixels: the
    /// picture fitted inside it, never larger than the source, at most
    /// [`MAX_AREA`], with even sides. `None` for an empty box.
    pub(crate) fn output_size(&self, area: (u32, u32)) -> Option<(u32, u32)> {
        if area.0 == 0 || area.1 == 0 {
            return None;
        }
        let (dw, dh) = self.display();
        let mut scale = (area.0 as f64 / dw).min(area.1 as f64 / dh).min(1.0);
        let pixels = dw * dh * scale * scale;
        if pixels > MAX_AREA {
            scale *= (MAX_AREA / pixels).sqrt();
        }
        let even = |n: f64| ((n.floor() as u32) & !1).max(2);
        Some((even(dw * scale), even(dh * scale)))
    }
}

/// Only what playback reads, so a file's metadata (tags, chapters) never
/// makes the answer large.
const PROBE_ENTRIES: &str = "stream=index,codec_type,width,height,pix_fmt,sample_aspect_ratio,avg_frame_rate,duration\
    :stream_disposition=attached_pic:stream_side_data=side_data_type,displaymatrix,rotation:stream_tags=rotate\
    :format=duration:frame=stream_index:frame_side_data=displaymatrix";

/// The most a child may write to a file (ffprobe's answer, any child's
/// stderr). ffprobe's answer larger than this is refused, never cut short.
const MAX_OUTPUT_BYTES: u64 = 1024 * 1024;

/// The most ffmpeg may write to any one file when it decodes on the GPU. The
/// limit covers every file the process writes, not only its stderr: the NVIDIA
/// driver keeps the compiled `scale_cuda` program in its cache (one file, 8 MB
/// with driver 610). Refused that, it compiles for seconds, once per resize
/// step, on every start.
const MAX_GPU_FILE_BYTES: u64 = 64 * 1024 * 1024;

fn ffprobe_args(path: &Path) -> Vec<OsString> {
    // Only the first video stream that is not a cover picture (`V:0`), and its
    // first frames, for a matrix of their own (decoding them costs a few
    // milliseconds, some 50 for 4K). Other streams' packets do not count.
    let mut args: Vec<OsString> = ["-v", "error", "-protocol_whitelist", "file", "-print_format", "json", "-select_streams", "V:0", "-read_intervals", "%+#3", "-show_entries", PROBE_ENTRIES]
        .into_iter()
        .map(Into::into)
        .collect();
    args.push(file_url(path));
    args
}

/// The GPU resize to `size`: halving first while the picture is at least
/// twice as large, since one large step on the GPU aliases fine detail.
/// The resize happens before the turn: a quarter-turned picture is resized to
/// the turned output size.
fn gpu_scale(probe: &Probe, size: (u32, u32), format: &str) -> String {
    let size = if probe.quarter_turn { (size.1, size.0) } else { size };
    let (mut w, mut h) = (probe.width, probe.height);
    let mut steps = Vec::new();
    // In ffmpeg 9.0.1 and 9.0.2, scale_cuda can silently produce green frames
    // when only one side shrinks and the other stays fixed. Leave both sides
    // to resize after rounding, using nearest only for unavoidable one-sided shrinks.
    loop {
        let half = ((w / 2) & !1, (h / 2) & !1);
        if half.0 <= size.0 || half.1 <= size.1 {
            break;
        }
        (w, h) = half;
        steps.push(format!("scale_cuda={w}:{h}:format={format}"));
    }
    let shrink_one_side = (w == size.0 && size.1 < h) || (h == size.1 && size.0 < w);
    let interpolation = if shrink_one_side { ":interp_algo=nearest" } else { "" };
    steps.push(format!("scale_cuda={}:{}:format={format}{interpolation}", size.0, size.1));
    steps.join(",")
}

/// How a run decodes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Decode {
    /// NVDEC, resized on the GPU.
    Gpu,
    /// Any hardware decoder ffmpeg picks, resized on the CPU.
    Auto,
    /// No hardware at all: after the GPU failed or hung, `Auto` could pick it
    /// again.
    Software,
}

/// With `Decode::Gpu`, ffmpeg decodes with NVDEC and resizes on the GPU (one thread
/// each: cheaper at these sizes, and fewer GPU surfaces); only the conversion
/// to BGRA is left to the CPU. Otherwise it decodes with any hardware decoder
/// and resizes on the CPU.
fn ffmpeg_args(path: &Path, probe: &Probe, start: f64, size: (u32, u32), fps: f64, decode: Decode) -> Vec<OsString> {
    // Only a picture with a GPU chain decodes on the GPU.
    let gpu = decode == Decode::Gpu && probe.gpu.is_some();
    let mut args: Vec<OsString> = Vec::new();
    let mut push = |s: &str| args.push(s.into());
    push("-nostdin");
    push("-v");
    push("error");
    push("-protocol_whitelist");
    push("file");
    // A decode error fails the run: a damaged file must not look like its end.
    push("-xerror");
    if gpu {
        // The turn is applied by the chain itself, after the download.
        for arg in ["-threads", "1", "-noautorotate", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] {
            push(arg);
        }
    } else {
        push("-hwaccel");
        push(if decode == Decode::Software { "none" } else { "auto" });
    }
    // Seeking to 0 is not starting: some streams (raw H.264) give no frames.
    if start > 0.0 {
        push("-ss");
        push(&format!("{start:.6}"));
    }
    push("-i");
    args.push(file_url(path));
    let mut push = |s: &str| args.push(s.into());
    push("-map");
    push(&format!("0:{}", probe.index));
    push("-an");
    push("-vf");
    if let (true, Some(chain)) = (gpu, &probe.gpu) {
        // Resized on the GPU, then only a conversion on the CPU, then the turn
        // or flip on the small frame (a flip right after the download would
        // ask CUDA to copy into an upside-down buffer, which it refuses).
        let GpuChain { format, convert, transform } = chain;
        let transform = if transform.is_empty() { String::new() } else { format!(",{transform}") };
        push(&format!(
            "{},hwdownload,format={format},scale=flags={convert},setsar=1,format=bgra{transform}",
            gpu_scale(probe, size, format)
        ));
        push("-filter_threads");
        push("1");
    } else {
        push(&format!("scale={}:{}:flags=bilinear,setsar=1,format=bgra", size.0, size.1));
    }
    // The reader reads frames of exactly this size: ffmpeg is made to emit it,
    // whatever the filters before arrive at.
    push("-s");
    push(&format!("{}x{}", size.0, size.1));
    push("-fps_mode");
    push("cfr");
    push("-r");
    push(&format!("{fps}"));
    push("-f");
    push("rawvideo");
    push("pipe:1");
    args
}

// ---------------------------------------------------------------------------
// The decoder
// ---------------------------------------------------------------------------

/// What a decoder sends, in order: frames, then at most one end.
pub(crate) enum Message {
    Frame(VideoFrame),
    /// The file ended cleanly.
    End,
    /// Probing or decoding failed.
    Failed(String),
}

#[derive(Clone)]
pub(crate) struct VideoFrame {
    /// Seconds into the file.
    pts: f64,
    image: Arc<RenderImage>,
}

#[derive(Default)]
pub(crate) struct DecoderShared {
    probe: Mutex<Option<Probe>>,
    /// The frames come from the GPU attempt.
    on_gpu: AtomicBool,
    /// The GPU attempt failed, for whatever reason: the playback decodes in
    /// software from then on.
    gpu_broke: AtomicBool,
    /// The published run's output has ended: its exit status, waited for by
    /// the supervisor within its own deadline, decides how it ends (also at a
    /// loop, which waits for it).
    read_out: AtomicBool,
    /// Set once the supervisor is done and its decoder slot is free; its
    /// children are killed by then, and reaped whenever they exit.
    released: AtomicBool,
}

/// The UI thread's handle on one decoder. Dropping it stops the decoder
/// without waiting for it.
pub(crate) struct Decoder {
    frames: mpsc::Receiver<Message>,
    control: mpsc::Sender<Control>,
    shared: Arc<DecoderShared>,
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // The receiver is dropped right after this, which also frees a reader
        // blocked on a full queue.
        let _ = self.control.send(Control::Cancel);
    }
}

enum Control {
    Cancel,
    /// The reader read a frame it has not sent (shown before, or kept for a
    /// last-frame search): the run is alive. Tagged with the attempt, like the
    /// others: a given-up attempt's reader may still talk.
    Alive(u8),
    /// The reader sent its first frame: the playback has it.
    Published(u8),
    Read(u8, ReadEnd),
}

#[derive(Debug, PartialEq)]
enum ReadEnd {
    /// The pipe closed on a frame boundary.
    Clean,
    /// The pipe closed inside a frame.
    Short,
    /// The UI dropped its receiver.
    Dropped,
}

pub(crate) struct DecodeRequest {
    path: PathBuf,
    probe: Option<Probe>,
    start: f64,
    /// The drawn box, in device pixels.
    area: (u32, u32),
    /// Decode in software: this playback's GPU runs failed or hung, and
    /// `auto` could pick that GPU again. Otherwise [`decode_plan`] decides.
    software: bool,
    /// Frames before this time are not sent: a run going on from the start
    /// after a failure, past what was shown already.
    skip_before: Option<f64>,
    /// Send only the last frame, just before the end: a seek past the end
    /// looking for the last picture. Nothing waits on a full queue meanwhile.
    tail: bool,
}

/// One running decoder's share of [`MAX_DECODERS`]; released when its
/// supervisor is done (its children killed).
struct Slot;

static SLOTS: Mutex<(usize, Vec<async_channel::Sender<()>>)> = Mutex::new((0, Vec::new()));

impl Slot {
    /// A slot, or `None` with `wake` called once one frees up.
    fn acquire(wake: &async_channel::Sender<()>) -> Option<Slot> {
        let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        // A removed video's channel is closed: it waits no more.
        slots.1.retain(|waiting| !waiting.is_closed());
        if slots.0 < MAX_DECODERS {
            slots.0 += 1;
            Some(Slot)
        } else {
            // Asked again on every paint while waiting: wait once.
            if !slots.1.iter().any(|waiting| waiting.same_channel(wake)) {
                slots.1.push(wake.clone());
            }
            None
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let waiting = {
            let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            slots.0 -= 1;
            std::mem::take(&mut slots.1)
        };
        for wake in waiting {
            let _ = wake.try_send(());
        }
    }
}

impl Decoder {
    /// Starts a decoder, or returns `None` while [`MAX_DECODERS`] are running
    /// (`wake` is called when one stops).
    fn spawn(tools: &Tools, request: DecodeRequest, wake: async_channel::Sender<()>) -> Option<Decoder> {
        let slot = Slot::acquire(&wake)?;
        let (frames_tx, frames) = mpsc::sync_channel(QUEUE_FRAMES);
        let (control, control_rx) = mpsc::channel();
        let shared = Arc::new(DecoderShared::default());
        let job = Job {
            tools: tools.clone(),
            request,
            frames: frames_tx,
            control: control.clone(),
            control_rx,
            shared: shared.clone(),
            wake,
        };
        let spawned = std::thread::Builder::new()
            .name("video-decoder".into())
            .spawn(move || {
                let shared = job.shared.clone();
                let leftover = std::cell::RefCell::new(Vec::new());
                supervise(job, &leftover);
                drop(slot);
                shared.released.store(true, Ordering::Release);
                // Only when the reaper could not start: wait here, slot free.
                for mut child in leftover.into_inner() {
                    let _ = child.wait();
                }
            });
        if let Err(error) = spawned {
            tracing::error!("video decoder thread did not start: {error}");
        }
        Some(Decoder { frames, control, shared })
    }

    fn try_recv(&self) -> Option<Message> {
        match self.frames.try_recv() {
            Ok(message) => Some(message),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Message::Failed("the video decoder stopped".into())),
        }
    }
}

struct Job {
    tools: Tools,
    request: DecodeRequest,
    frames: mpsc::SyncSender<Message>,
    control: mpsc::Sender<Control>,
    control_rx: mpsc::Receiver<Control>,
    shared: Arc<DecoderShared>,
    wake: async_channel::Sender<()>,
}

/// Kills a child however the supervisor leaves, without waiting for it: a
/// child stuck on a hung drive must hold no decoder slot. One that has not
/// exited yet goes to the shared reaper, or, when that cannot start, to
/// `leftover` for the supervisor to wait on once its slot is free.
struct Reaped<'a>(Option<Child>, &'a std::cell::RefCell<Vec<Child>>);

impl std::ops::Deref for Reaped<'_> {
    type Target = Child;
    fn deref(&self) -> &Child {
        self.0.as_ref().expect("until dropped")
    }
}

impl std::ops::DerefMut for Reaped<'_> {
    fn deref_mut(&mut self) -> &mut Child {
        self.0.as_mut().expect("until dropped")
    }
}

impl Drop for Reaped<'_> {
    fn drop(&mut self) {
        let Some(mut child) = self.0.take() else { return };
        let _ = child.kill();
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        if let Err(child) = reap_later(child) {
            self.1.borrow_mut().push(child);
        }
    }
}

/// Set when there is no CUDA here at all (no driver, no device): this process
/// does not try the GPU again.
static CUDA_OFF: AtomicBool = AtomicBool::new(false);

/// Until when the GPU is left alone after it ran out of memory.
static GPU_COOLDOWN: Mutex<Option<Instant>> = Mutex::new(None);

/// How long the GPU is left alone after it ran out of memory: other programs
/// may need it a while yet, and retrying on every loop would only fail again.
const COOLDOWN: Duration = Duration::from_secs(60);

fn cool_gpu_down() {
    *GPU_COOLDOWN.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now() + COOLDOWN);
}

fn gpu_cooling() -> bool {
    GPU_COOLDOWN.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|until| Instant::now() < until)
}

/// Why the GPU chain failed, from what ffmpeg said.
#[derive(Debug, PartialEq)]
enum GpuFailure {
    /// No CUDA here at all.
    NoCuda,
    /// Out of GPU memory, or otherwise not now: try again later.
    Busy,
    /// This file (its size, format or codec): only this file goes without.
    File,
}

fn gpu_failure(stderr: &str) -> GpuFailure {
    let said = stderr.to_ascii_lowercase();
    let any = |words: &[&str]| words.iter().any(|word| said.contains(word));
    // A definite cause first: "Device creation failed" also follows a
    // missing device or driver.
    if any(&["libcuda", "cuda_error_no_device", "no cuda-capable device", "cuda_error_not_initialized", "unrecognized hwaccel"]) {
        GpuFailure::NoCuda
    } else if any(&["out_of_memory", "out of memory", "cannot allocate memory", "device creation failed"]) {
        GpuFailure::Busy
    } else {
        GpuFailure::File
    }
}

/// How a run decodes, decided once as it starts from what is known then: the
/// playback's own latch, the GPU's cooldown, whether there is CUDA at all, and
/// whether the GPU chain shows this picture. The first attempt, and after a
/// GPU attempt the one that follows it if the GPU fails before a frame
/// (software: `auto` could pick the GPU that just failed).
fn decode_plan(probe: &Probe, software: bool) -> (Decode, Option<Decode>) {
    if software || gpu_cooling() {
        (Decode::Software, None)
    } else if cfg!(not(target_os = "macos")) && probe.gpu.is_some() && !CUDA_OFF.load(Ordering::Relaxed) {
        (Decode::Gpu, Some(Decode::Software))
    } else {
        (Decode::Auto, None)
    }
}

/// A run attempt's first frame: not yet out, out ([`COMMITTED`]), or never
/// to go out ([`GIVEN_UP`]).
const OPEN: u8 = 0;
const COMMITTED: u8 = 1;
const GIVEN_UP: u8 = 2;

static REAPER: Mutex<Option<mpsc::Sender<Child>>> = Mutex::new(None);

/// Hands a killed child to the one reaper thread, started on first use. The
/// child comes back when that thread cannot start.
fn reap_later(child: Child) -> Result<(), Child> {
    let mut reaper = REAPER.lock().unwrap_or_else(|e| e.into_inner());
    let child = match reaper.as_ref() {
        Some(reaper) => match reaper.send(child) {
            Ok(()) => return Ok(()),
            Err(mpsc::SendError(child)) => child,
        },
        None => child,
    };
    let (sender, children) = mpsc::channel();
    let spawned = std::thread::Builder::new().name("video-reap".into()).spawn(move || reap(children));
    if let Err(error) = spawned {
        tracing::warn!("video reaper did not start: {error}");
        return Err(child);
    }
    let _ = sender.send(child);
    *reaper = Some(sender);
    Ok(())
}

/// Whether a poll shows the child reaped: it exited, or there is no child left
/// to wait for. A transient error (an interrupted call) keeps it.
fn gone(poll: std::io::Result<Option<std::process::ExitStatus>>) -> bool {
    match poll {
        Ok(status) => status.is_some(),
        #[cfg(unix)]
        Err(error) => error.raw_os_error() == Some(libc::ECHILD),
        #[cfg(not(unix))]
        Err(_) => false,
    }
}

/// The reaper: waits on every child it was handed, each as it exits.
fn reap(children: mpsc::Receiver<Child>) {
    let mut pending: Vec<Child> = Vec::new();
    loop {
        let next = if pending.is_empty() {
            children.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        } else {
            children.recv_timeout(Duration::from_millis(100))
        };
        match next {
            Ok(child) => pending.push(child),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) if pending.is_empty() => return,
            Err(mpsc::RecvTimeoutError::Disconnected) => std::thread::sleep(Duration::from_millis(100)),
        }
        pending.retain_mut(|child| !gone(child.try_wait()));
    }
}

/// Where a child's stderr (and ffprobe's stdout) goes: an anonymous file,
/// never a pipe, so nothing waits on it, whatever keeps it open. Read after
/// the child has gone.
struct Capture(std::fs::File);

impl Capture {
    fn new() -> std::io::Result<Capture> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "gpui-shell-video-output-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        // Windows cannot remove an open file: it goes when the last handle closes.
        #[cfg(windows)]
        std::os::windows::fs::OpenOptionsExt::custom_flags(&mut options, 0x0400_0000);
        let file = options.open(&path)?;
        #[cfg(not(windows))]
        let _ = std::fs::remove_file(&path);
        Ok(Capture(file))
    }

    fn stdio(&self) -> Stdio {
        self.0.try_clone().map_or_else(|_| Stdio::null(), Stdio::from)
    }

    /// `length` bytes from `offset`, without moving the offset the child
    /// writes at.
    fn read_at(&self, offset: u64, length: u64) -> std::io::Result<Vec<u8>> {
        let mut bytes = vec![0; length as usize];
        let mut filled = 0;
        while filled < bytes.len() {
            #[cfg(unix)]
            let read = std::os::unix::fs::FileExt::read_at(&self.0, &mut bytes[filled..], offset + filled as u64);
            #[cfg(windows)]
            let read = std::os::windows::fs::FileExt::seek_read(&self.0, &mut bytes[filled..], offset + filled as u64);
            match read {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        bytes.truncate(filled);
        Ok(bytes)
    }

    fn len(&self) -> u64 {
        self.0.metadata().map_or(0, |metadata| metadata.len())
    }

    /// The last 8 KiB a child wrote.
    fn tail_text(&self) -> String {
        let length = self.len();
        let tail = self.read_at(length.saturating_sub(8192), length.min(8192)).unwrap_or_default();
        String::from_utf8_lossy(&tail).into_owned()
    }

    /// The last line a child wrote (from its last 8 KiB), or `fallback`.
    fn last_error(&self, fallback: String) -> String {
        self.tail_text().lines().rev().find(|line| !line.trim().is_empty()).map_or(fallback, str::to_owned)
    }

    /// Everything the child wrote, or an error above `limit` bytes.
    fn all(&self, limit: u64) -> Result<Vec<u8>, String> {
        let length = self.len();
        if length > limit {
            return Err(format!("ffprobe said more than {limit} bytes"));
        }
        self.read_at(0, length).map_err(|error| error.to_string())
    }
}

/// The files a child writes stay bounded: on Unix a write past the limit (one
/// byte more than `max_file`, so going over shows) fails with
/// `EFBIG`; `SIGXFSZ` is ignored, so it is an error, never a killed child or a
/// core dump. An inherited lower limit is kept: limits are only lowered.
/// Frames go through a pipe, which the limit does not touch.
///
/// On Linux the child is also killed when the thread that started it ends
/// (`PR_SET_PDEATHSIG`), and so when Herdr does, however it ends: a decoder
/// hung on the GPU must not outlive it. Children are started by their
/// supervisor, which lives until they have exited or been killed.
fn prepare_child(command: &mut Command, max_file: u64) -> &mut Command {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        #[cfg(target_os = "linux")]
        let parent = std::process::id() as libc::pid_t;
        // SAFETY: only getrlimit, setrlimit, signal, prctl and getppid, all
        // async-signal-safe, between fork and exec.
        unsafe {
            command.pre_exec(move || {
                #[cfg(target_os = "linux")]
                {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    // The parent ended before that took hold.
                    if libc::getppid() != parent {
                        return Err(std::io::Error::other("the parent is gone"));
                    }
                }
                let cap = (max_file + 1) as libc::rlim_t;
                let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
                if libc::getrlimit(libc::RLIMIT_FSIZE, &mut limit) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                limit.rlim_max = limit.rlim_max.min(cap);
                limit.rlim_cur = limit.rlim_cur.min(limit.rlim_max);
                if libc::setrlimit(libc::RLIMIT_FSIZE, &limit) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::signal(libc::SIGXFSZ, libc::SIG_IGN) == libc::SIG_ERR {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    command
}

/// Whether a cancel was sent (or the decoder dropped), passing over the rest.
fn cancelled(control: &mpsc::Receiver<Control>) -> bool {
    loop {
        match control.try_recv() {
            Ok(Control::Cancel) | Err(mpsc::TryRecvError::Disconnected) => return true,
            Ok(_) => {}
            Err(mpsc::TryRecvError::Empty) => return false,
        }
    }
}

/// How waiting for a child ended. Unless it exited, the caller's [`Reaped`]
/// kills it; only a timeout may lead to another attempt.
enum Exit {
    Status(std::io::Result<std::process::ExitStatus>),
    Cancelled,
    TimedOut,
}

/// Waits for `child` to exit, for a cancel, or for `deadline`, still
/// answering a cancel: a child may close its output long before it exits. A
/// cancel already sent wins over a deadline that has passed.
fn exit_or_cancel(child: &mut Child, control: &mpsc::Receiver<Control>, deadline: Option<Instant>, poll: Duration) -> Exit {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Exit::Status(Ok(status)),
            Ok(None) => {}
            Err(error) => return Exit::Status(Err(error)),
        }
        let wait = deadline.map_or(poll, |deadline| deadline.saturating_duration_since(Instant::now()).min(poll));
        match control.recv_timeout(wait) {
            Ok(Control::Cancel) | Err(mpsc::RecvTimeoutError::Disconnected) => return Exit::Cancelled,
            // Everything sent is read before the deadline decides.
            Ok(_) => continue,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            // It may have exited while this waited.
            return match child.try_wait() {
                Ok(Some(status)) => Exit::Status(Ok(status)),
                Ok(None) => Exit::TimedOut,
                Err(error) => Exit::Status(Err(error)),
            };
        }
    }
}

/// Set when the supervisor leaves, for the frame reader: something ffmpeg
/// started may hold the frame pipe open after ffmpeg is gone.
struct Stop(Arc<AtomicBool>);

impl Drop for Stop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Waits until `pipe` can be read (`true`). `false` once `stop` is set, or
/// once ffmpeg has `exited` and nothing more is buffered: something it started
/// may hold the pipe open, so its end never comes.
#[cfg(unix)]
fn readable(pipe: &impl std::os::fd::AsRawFd, stop: &AtomicBool, exited: &AtomicBool) -> bool {
    loop {
        if stop.load(Ordering::Acquire) {
            return false;
        }
        let gone = exited.load(Ordering::Acquire);
        let mut poll = libc::pollfd { fd: pipe.as_raw_fd(), events: libc::POLLIN, revents: 0 };
        // SAFETY: one valid pollfd, for the length given.
        if unsafe { libc::poll(&mut poll, 1, 100) } > 0 {
            return true;
        }
        if gone {
            return false;
        }
    }
}

fn supervise(job: Job, leftover: &std::cell::RefCell<Vec<Child>>) {
    let Job { tools, request, frames, control, control_rx, shared, wake } = job;
    let fail = |message: String| {
        let _ = frames.try_send(Message::Failed(message));
        let _ = wake.try_send(());
    };
    let timed_out = || format!("timed out opening {}", request.path.display());
    let deadline = Instant::now() + tools.startup;


    let probe = match request.probe {
        Some(probe) => probe,
        None => {
            let (stdout, stderr) = match (Capture::new(), Capture::new()) {
                (Ok(stdout), Ok(stderr)) => (stdout, stderr),
                (Err(error), _) | (_, Err(error)) => return fail(format!("cannot run ffprobe: {error}")),
            };
            let child = prepare_child(&mut Command::new(&tools.ffprobe), MAX_OUTPUT_BYTES)
                .args(ffprobe_args(&request.path))
                .stdin(Stdio::null())
                .stdout(stdout.stdio())
                .stderr(stderr.stdio())
                .spawn();
            let mut child = match child {
                Ok(child) => Reaped(Some(child), leftover),
                Err(error) => return fail(format!("cannot run ffprobe: {error}")),
            };
            let status = match exit_or_cancel(&mut *child, &control_rx, Some(deadline), Duration::from_millis(20)) {
                Exit::Status(status) => status,
                Exit::Cancelled => return,
                Exit::TimedOut => return fail(timed_out()),
            };
            let probe = match status {
                Ok(status) if status.success() => stdout.all(MAX_OUTPUT_BYTES).and_then(|out| parse_probe(&out)),
                _ => Err(stderr.last_error("ffprobe failed".into())),
            };
            match probe {
                Ok(probe) => probe,
                Err(error) => return fail(error),
            }
        }
    };
    *shared.probe.lock().unwrap_or_else(|e| e.into_inner()) = Some(probe.clone());

    let Some(size) = probe.output_size(request.area) else { return };
    let fps = probe.rate();
    let (first, fallback) = decode_plan(&probe, request.software);
    for (attempt, decode) in [(0u8, Some(first)), (1u8, fallback)] {
        let Some(decode) = decode else { return };
        // A fallback is for a decoder still wanted: a cancel sent meanwhile
        // (while the attempt before it exited, say) wins.
        if attempt > 0 && cancelled(&control_rx) {
            return;
        }
        let retry = decode == Decode::Gpu;
        shared.on_gpu.store(retry, Ordering::Relaxed);
        let stderr = match Capture::new() {
            Ok(stderr) => stderr,
            Err(error) => return fail(format!("cannot run ffmpeg: {error}")),
        };
        let max_file = if decode == Decode::Gpu { MAX_GPU_FILE_BYTES } else { MAX_OUTPUT_BYTES };
        let child = prepare_child(&mut Command::new(&tools.ffmpeg), max_file)
            .args(ffmpeg_args(&request.path, &probe, request.start, size, fps, decode))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(stderr.stdio())
            .spawn();
        let mut child = match child {
            Ok(child) => Reaped(Some(child), leftover),
            Err(error) => return fail(format!("cannot run ffmpeg: {error}")),
        };
        // Stops this attempt's reader when the attempt is given up, or when the
        // supervisor leaves.
        let stop = Stop(Arc::new(AtomicBool::new(false)));
        let mut stdout = child.stdout.take().expect("piped");
        let reader_frames = frames.clone();
        let reader_wake = wake.clone();
        let start = request.start;
        let tail_only = request.tail;
        let skip_before = request.skip_before;
        let to_supervisor = control.clone();
        let reader_stop = stop.0.clone();
        // The first frame goes out only if this attempt is still the one: the
        // reader commits to it, or the supervisor gives it up (a timeout),
        // whichever comes first. A given-up attempt leaves no frame behind.
        let commit = Arc::new(std::sync::atomic::AtomicU8::new(OPEN));
        let reader_commit = commit.clone();
        let exited = Arc::new(AtomicBool::new(false));
        #[cfg(unix)]
        let reader_exited = exited.clone();
        let _ = std::thread::Builder::new().name("video-reader".into()).spawn(move || {
            let length = size.0 as usize * size.1 as usize * 4;
            let mut index = 0u64;
            let mut newest: Option<(u64, Vec<u8>)> = None;
            let mut published = false;
            let publish = |index: u64, buffer: Vec<u8>| -> Result<(), ()> {
                if reader_commit.compare_exchange(OPEN, COMMITTED, Ordering::AcqRel, Ordering::Acquire) == Err(GIVEN_UP) {
                    return Err(());
                }
                let image = image::RgbaImage::from_raw(size.0, size.1, buffer).ok_or(())?;
                let frame = VideoFrame {
                    pts: start + index as f64 / fps,
                    image: Arc::new(RenderImage::new(smallvec![image::Frame::new(image)])),
                };
                reader_frames.send(Message::Frame(frame)).map_err(|_| ())?;
                let _ = to_supervisor.send(Control::Published(attempt));
                // The first frame wakes the view: it may be paused or starting.
                let _ = reader_wake.try_send(());
                Ok(())
            };
            let end = loop {
                let mut buffer = vec![0u8; length];
                let mut filled = 0;
                while filled < length {
                    #[cfg(unix)]
                    if !readable(&stdout, &reader_stop, &reader_exited) {
                        break;
                    }
                    match stdout.read(&mut buffer[filled..]) {
                        Ok(0) => break,
                        Ok(n) => filled += n,
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(_) => break,
                    }
                }
                if reader_stop.load(Ordering::Acquire) {
                    break ReadEnd::Dropped;
                }
                if filled == 0 {
                    if let Some((index, buffer)) = newest.take()
                        && publish(index, buffer).is_err()
                    {
                        break ReadEnd::Dropped;
                    }
                    break ReadEnd::Clean;
                }
                if filled < length {
                    break ReadEnd::Short;
                }
                let skipped = skip_before.is_some_and(|before| start + (index as f64) / fps < before - 1e-6);
                if skipped || tail_only {
                    // Shown already before a failed run, or kept until the end
                    // of a last-frame search: not sent, but the run is alive.
                    if tail_only && !skipped {
                        newest = Some((index, buffer));
                    }
                    let _ = to_supervisor.send(Control::Alive(attempt));
                } else if !published {
                    if publish(index, buffer).is_err() {
                        break ReadEnd::Dropped;
                    }
                    published = true;
                } else {
                    let Some(image) = image::RgbaImage::from_raw(size.0, size.1, buffer) else {
                        break ReadEnd::Short;
                    };
                    let frame = VideoFrame {
                        pts: start + index as f64 / fps,
                        image: Arc::new(RenderImage::new(smallvec![image::Frame::new(image)])),
                    };
                    if reader_frames.send(Message::Frame(frame)).is_err() {
                        break ReadEnd::Dropped;
                    }
                }
                index += 1;
            };
            let _ = to_supervisor.send(Control::Read(attempt, end));
        });
        // The GPU attempt failed: CUDA missing goes for the process, out of
        // memory cools the GPU down, and the playback decodes in software from
        // now on, whatever the reason.
        let give_up_gpu = |stderr: &Capture| {
            match gpu_failure(&stderr.tail_text()) {
                GpuFailure::NoCuda => CUDA_OFF.store(true, Ordering::Relaxed),
                GpuFailure::Busy => cool_gpu_down(),
                GpuFailure::File => {}
            }
            shared.gpu_broke.store(true, Ordering::Relaxed);
        };
        // One liveness rule until the run's first frame is out: the attempt
        // lives while frames keep being read (skipped, or kept for a last-frame
        // search), each within the startup deadline of the last. Once a frame
        // is out the playback watches the run.
        let mut alive_by = Instant::now() + tools.startup;
        let mut published = false;
        let end = loop {
            let wait = if published { Duration::from_millis(100) } else { alive_by.saturating_duration_since(Instant::now()).min(Duration::from_millis(100)) };
            match control_rx.recv_timeout(wait) {
                Ok(Control::Cancel) | Err(mpsc::RecvTimeoutError::Disconnected) => return,
                Ok(Control::Read(from, end)) if from == attempt => break Some(end),
                Ok(Control::Published(from)) if from == attempt => published = true,
                Ok(Control::Alive(from)) if from == attempt => alive_by = Instant::now() + tools.startup,
                Ok(_) => {}
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // Once ffmpeg exits, the reader takes what is buffered and stops.
                    if matches!(child.try_wait(), Ok(Some(_))) {
                        exited.store(true, Ordering::Release);
                    }
                    if !published && Instant::now() >= alive_by {
                        // The reader may have just committed its first frame.
                        if commit.compare_exchange(OPEN, GIVEN_UP, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                            break None;
                        }
                        published = true;
                    }
                }
            }
        };
        // Waiting for ffmpeg to exit is bounded too: its output may close long
        // before it does. Until a frame is out that is still the liveness
        // deadline; a run that published gets one of its own.
        let exit_by = if published { Instant::now() + tools.startup } else { alive_by };
        if published && end.is_some() {
            shared.read_out.store(true, Ordering::Release);
        }
        let status = match end {
            // Fine-grained: a looping video waits for its run's exit at the
            // loop, which comes some 15 ms after the last frame is read.
            Some(_) => match exit_or_cancel(&mut *child, &control_rx, Some(exit_by), Duration::from_millis(1)) {
                Exit::Status(status) => Some(status),
                Exit::Cancelled => return,
                Exit::TimedOut => None,
            },
            None => None,
        };
        // Only a confirmed clean exit after a whole last frame is the end of
        // the video; anything else (a failure, a short frame, an exit that
        // never came) is a failure, retried without the GPU where it can be.
        let clean = matches!((&end, &status), (Some(ReadEnd::Clean), Some(Ok(status))) if status.success());
        if clean {
            if frames.send(Message::End).is_ok() {
                let _ = wake.try_send(());
            }
            return;
        }
        if end == Some(ReadEnd::Dropped) {
            return;
        }
        if retry {
            give_up_gpu(&stderr);
            if !published {
                continue;
            }
            // Failed on the GPU after its first frames (out of GPU memory, say):
            // the playback goes on without it, see `Playback::drain`.
        }
        let message = match (end, status) {
            // Nothing out, and no exit or frame in time: it never opened.
            (_, None) if !published => timed_out(),
            (Some(ReadEnd::Short), _) => stderr.last_error("the video ended inside a frame".into()),
            (_, Some(Ok(status))) => stderr.last_error(format!("ffmpeg failed ({status})")),
            (_, Some(Err(error))) => stderr.last_error(format!("ffmpeg failed: {error}")),
            (_, None) => stderr.last_error("ffmpeg did not exit".into()),
        };
        if frames.send(Message::Failed(message)).is_ok() {
            let _ = wake.try_send(());
        }
        return;
    }
}

// ---------------------------------------------------------------------------
// Playback
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum State {
    /// Waiting for the first frame of a decoder run.
    Starting,
    Playing,
    Paused,
    Ended,
    Failed,
}

/// What the script asked for in this render.
#[derive(Clone, Debug, Default)]
pub(crate) struct Wanted {
    pub(crate) paused: bool,
    pub(crate) looping: bool,
    pub(crate) seek: Option<(f64, String)>,
    /// The drawn box in device pixels.
    pub(crate) area: (u32, u32),
    /// Whether any of the box is on screen: not clipped away, in a shown window.
    pub(crate) visible: bool,
}

/// What one paint should do.
#[derive(Default)]
pub(crate) struct Step {
    /// The frame to show, if any has been decoded.
    pub(crate) image: Option<Arc<RenderImage>>,
    /// Whether `image` was not shown before.
    pub(crate) fresh: bool,
    /// Paint again next frame.
    pub(crate) animate: bool,
    /// Report `(time, duration)` to `on_time`.
    pub(crate) time: Option<(f64, Option<f64>)>,
    /// Report to `on_error`.
    pub(crate) error: Option<String>,
}

/// Debug counters, kept when `HERDR_VIDEO_STATS` is set.
#[derive(Default)]
struct Stats {
    presented: u64,
    skipped: u64,
    repeated: u64,
    uploads: u64,
    upload_total: Duration,
    upload_max: Duration,
    starved: u64,
    since: Option<Instant>,
}

fn stats_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("HERDR_VIDEO_STATS").is_some_and(|v| !v.is_empty() && v != "0"))
}

static GENERATIONS: AtomicU64 = AtomicU64::new(1);

/// A run that goes on after a failure.
#[derive(Clone, Copy, Debug, Default)]
struct RunPlan {
    /// It goes on from this time: if the file cannot seek there (a raw stream
    /// gives nothing), the next run goes from the start, skipping to it.
    resume_from: Option<f64>,
    /// Its decoder passes over frames before this time: they were shown.
    skip_before: Option<f64>,
}

/// One element's video, kept in its element state across frames.
pub(crate) struct Playback {
    /// The path the script gave; another path is another playback.
    key: String,
    source: Result<PathBuf, String>,
    pub(crate) generation: u64,
    state: State,
    /// Shared with the window's visibility observer, which drops it when the
    /// window is no longer shown.
    decoder: Rc<RefCell<Option<Decoder>>>,
    /// The next loop's run, started from 0 shortly before this one ends so its
    /// first frame is there at the loop point (starting ffmpeg with hardware
    /// decoding takes a fifth of a second). Dropped with `decoder`.
    next: Rc<RefCell<Option<Decoder>>>,
    /// The box `next` was started for.
    next_area: (u32, u32),
    /// The running decoder was `next`, and has not given a frame yet: if it
    /// fails or ends now, the loop is opened once more the ordinary way.
    promoted: bool,
    /// Where the video ended last time: the file's duration may run past its
    /// picture (longer audio).
    end_seen: Option<f64>,
    /// Shown frames went past the expected end: this run does not prefetch.
    end_overrun: bool,
    /// A run of this playback failed on the GPU or hung: every later run
    /// decodes in software, whatever the GPU's state.
    no_gpu: bool,
    /// What the next run is for beyond where it starts: copied to the run
    /// spawned next as its [`Playback::run_plan`], and kept for a respawn
    /// until that run gives a frame. A seek or restart clears both.
    next_plan: RunPlan,
    run_plan: RunPlan,
    /// When the running decoder last gave anything.
    last_progress: Option<Instant>,
    /// The watchdog restarted this playback once already.
    watchdog_tripped: bool,
    /// Where the next decoder run starts.
    start: f64,
    /// The box the running decoder was sized for.
    decoder_area: (u32, u32),
    /// The first decoded frame not yet due.
    pending: Option<VideoFrame>,
    /// The frame on screen: it outlives seeks, resizes and loops.
    last: Option<VideoFrame>,
    /// Frames this decoder run produced.
    run_frames: u64,
    /// `(instant, pts)` the clock runs from: the first presented frame.
    anchor: Option<(Instant, f64)>,
    /// When looping: the clock time the next run's first frame is due, which
    /// is when the last frame has been shown for its whole duration.
    loop_at: Option<f64>,
    /// A seek past the end: this run looks for the last frame, keeping the
    /// newest one until the end.
    tail: Option<Option<VideoFrame>>,
    probe: Option<Probe>,
    seek_token: Option<String>,
    error: Option<String>,
    error_reported: bool,
    reported: Option<(f64, Instant)>,
    resize: Option<((u32, u32), Instant)>,
    wake: async_channel::Sender<()>,
    /// Cancels the task that repaints the view when a decoder wakes it.
    _waker: Option<Task<()>>,
    /// Releases the decoder when the window is no longer shown.
    _hidden: Option<gpui::Subscription>,
    /// Deferred callbacks hold a weak reference and check it, so they never
    /// reach a replaced playback.
    pub(crate) alive: Rc<Cell<u64>>,
    stats: Option<Stats>,
}

impl Playback {
    pub(crate) fn new(key: String, source: Result<PathBuf, String>, wake: async_channel::Sender<()>, waker: Option<Task<()>>) -> Self {
        let generation = GENERATIONS.fetch_add(1, Ordering::Relaxed);
        let (state, error) = match &source {
            Ok(_) => (State::Starting, None),
            Err(error) => (State::Failed, Some(error.clone())),
        };
        Self {
            key,
            source,
            generation,
            state,
            decoder: Rc::new(RefCell::new(None)),
            next: Rc::new(RefCell::new(None)),
            next_area: (0, 0),
            promoted: false,
            end_seen: None,
            end_overrun: false,
            no_gpu: false,
            next_plan: RunPlan::default(),
            run_plan: RunPlan::default(),
            last_progress: None,
            watchdog_tripped: false,
            start: 0.0,
            decoder_area: (0, 0),
            pending: None,
            last: None,
            run_frames: 0,
            anchor: None,
            loop_at: None,
            tail: None,
            probe: None,
            seek_token: None,
            error,
            error_reported: false,
            reported: None,
            resize: None,
            wake,
            _waker: waker,
            _hidden: None,
            alive: Rc::new(Cell::new(generation)),
            stats: stats_enabled().then(Stats::default),
        }
    }

    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    #[cfg(any(test, feature = "render-test-support"))]
    pub(crate) fn state(&self) -> State {
        self.state
    }

    fn rate(&self) -> f64 {
        self.probe.as_ref().map_or(UNKNOWN_FPS, Probe::rate)
    }

    /// The picture's display aspect ratio, once known.
    pub(crate) fn display(&self) -> Option<(f64, f64)> {
        self.probe.as_ref().map(Probe::display)
    }

    fn media_time(&self, now: Instant) -> Option<f64> {
        self.anchor.map(|(at, pts)| pts + now.saturating_duration_since(at).as_secs_f64())
    }

    /// Where the picture is: the shown frame's time, or where the next run
    /// starts.
    fn position(&self) -> f64 {
        self.last.as_ref().map_or(self.start, |frame| frame.pts)
    }

    /// Where playing on continues: the frame after the one shown.
    fn next_position(&self) -> f64 {
        self.last.as_ref().map_or(self.start, |frame| frame.pts + 1.0 / self.rate())
    }

    fn stop_decoder(&mut self) {
        self.decoder.replace(None);
        self.next.replace(None);
        self.promoted = false;
        self.pending = None;
    }

    /// Starts over at `at`, keeping the frame on screen.
    fn restart(&mut self, at: f64) {
        self.stop_decoder();
        self.end_overrun = false;
        self.next_plan = RunPlan::default();
        self.run_plan = RunPlan::default();
        self.last_progress = None;
        self.anchor = None;
        self.loop_at = None;
        self.tail = None;
        self.run_frames = 0;
        self.resize = None;
        self.start = at.max(0.0);
        self.state = State::Starting;
    }

    /// Once more after a failed run (the GPU failed, or the decoder stalled):
    /// the same search for a last frame, the loop's start, or on from the
    /// frame after the one shown.
    fn recover(&mut self) {
        self.no_gpu = true;
        if self.tail.is_some() {
            let start = self.start;
            self.restart(start);
            self.tail = Some(None);
        } else if self.loop_at.is_some() {
            self.restart(0.0);
        } else {
            let at = self.next_position();
            self.restart(at);
            self.next_plan.resume_from = (at > 0.0).then_some(at);
        }
    }

    fn fail(&mut self, message: String) {
        self.stop_decoder();
        self.anchor = None;
        self.loop_at = None;
        self.tail = None;
        self.state = State::Failed;
        self.error = Some(message);
    }

    fn end(&mut self) {
        self.stop_decoder();
        self.anchor = None;
        self.loop_at = None;
        self.tail = None;
        self.state = State::Ended;
    }

    fn present(&mut self, frame: VideoFrame, step: &mut Step) {
        if step.fresh
            && let Some(stats) = &mut self.stats
        {
            stats.skipped += 1;
        }
        self.last = Some(frame);
        step.fresh = true;
    }

    /// Advances the playback to `now` for one paint.
    ///
    /// `spawn` starts a decoder (or answers `None` while none may start).
    pub(crate) fn step(
        &mut self,
        wanted: &Wanted,
        now: Instant,
        spawn: &mut dyn FnMut(DecodeRequest, async_channel::Sender<()>) -> Option<Decoder>,
    ) -> Step {
        let mut step = Step::default();
        let before = self.state;

        if let Some((at, token)) = &wanted.seek
            && self.seek_token.as_ref() != Some(token)
        {
            self.seek_token = Some(token.clone());
            if !matches!(self.state, State::Failed) {
                self.restart(*at);
            }
        }

        match self.state {
            State::Playing if wanted.paused => {
                // Pause latches the frame shown; no decoder runs while paused.
                self.start = self.position();
                self.stop_decoder();
                self.anchor = None;
                self.loop_at = None;
                self.state = State::Paused;
            }
            State::Paused if !wanted.paused => {
                let next = self.next_position();
                self.restart(next);
            }
            _ => {}
        }

        // Nothing on screen (an empty or clipped box), or the window let the
        // decoder go: decode nothing, and go on from here once shown.
        let showing = wanted.visible && wanted.area.0 > 0 && wanted.area.1 > 0;
        let released = self.decoder.borrow().is_none() && self.loop_at.is_none();
        if self.state == State::Playing && (!showing || released) {
            let next = self.next_position();
            self.restart(next);
        }
        if self.state == State::Starting && !showing {
            // Keeps `start`: a seek made meanwhile still applies.
            self.stop_decoder();
        }

        // Looping turned off before the next run showed: stay on the last frame.
        // (The watchdog below runs after `drain`.)
        if self.loop_at.is_some() && !wanted.looping {
            self.end();
        }
        if !wanted.looping {
            self.next.replace(None);
        }

        if matches!(self.state, State::Starting | State::Playing) && showing {
            self.drain(wanted, now, &mut step);
        }

        // A playing decoder that gives nothing (no frame waiting, none coming)
        // has hung: once more without the GPU, then it is an error.
        // Armed once the current decoder gave its own first frame: until then
        // (a loop's next run opening) its startup deadline governs, and once
        // its output ended its exit deadline does.
        if self.state == State::Playing
            && showing
            && self.pending.is_none()
            && self.run_frames > 0
            && self.loop_at.is_none()
            && self.decoder.borrow().as_ref().is_some_and(|d| !d.shared.read_out.load(Ordering::Acquire))
        {
            let since = *self.last_progress.get_or_insert(now);
            if now.duration_since(since) > WATCHDOG {
                if self.watchdog_tripped {
                    self.fail("the video stopped decoding".into());
                } else {
                    self.watchdog_tripped = true;
                    self.recover();
                }
            }
        }

        // A resize restarts the decoder once the new size has held.
        if self.state == State::Playing
            && self.loop_at.is_none()
            && let Some(probe) = &self.probe
        {
            let differs = match (probe.output_size(wanted.area), probe.output_size(self.decoder_area)) {
                (Some(new), Some(old)) => {
                    let off = |a: u32, b: u32| (a as f64 - b as f64).abs() > b as f64 * 0.1;
                    off(new.0, old.0) || off(new.1, old.1)
                }
                _ => false,
            };
            if !differs {
                self.resize = None;
            } else {
                match self.resize {
                    Some((area, since)) if area == wanted.area => {
                        if now.duration_since(since) >= RESIZE_SETTLE {
                            let at = self.media_time(now).unwrap_or_else(|| self.position());
                            self.restart(at);
                        }
                    }
                    _ => self.resize = Some((wanted.area, now)),
                }
            }
        }

        // Shortly before a looping run ends, the next one starts decoding:
        // when the frames shown, not the clock, near the end. A run that stops
        // giving frames holds no second decoder.
        let stalled = self.media_time(now).is_some_and(|time| time - self.position() > 1.0 / self.rate() + PREFETCH.as_secs_f64());
        if stalled && self.loop_at.is_none() {
            self.next.replace(None);
        }
        // The expected end is wrong when frames go on past it: this run stops
        // prefetching, and its real end sets the next loop's.
        let expected_end = self.end_seen.or(self.probe.as_ref().and_then(|p| p.duration));
        if !self.end_overrun
            && self.loop_at.is_none()
            && expected_end.is_some_and(|end| self.position() > end + PREFETCH.as_secs_f64())
        {
            self.end_overrun = true;
            self.next.replace(None);
        }
        if self.state == State::Playing
            && wanted.looping
            && showing
            && !stalled
            && self.loop_at.is_none()
            && self.tail.is_none()
            && self.decoder.borrow().is_some()
            && self.next.borrow().is_none()
            && !self.end_overrun
            && let (Some(end), Ok(path)) = (expected_end, &self.source)
            && end - self.position() < PREFETCH.as_secs_f64()
        {
            // The running decoder's size: a passing resize is not settled.
            let request = DecodeRequest {
                path: path.clone(),
                probe: self.probe.clone(),
                start: 0.0,
                area: self.decoder_area,
                software: self.no_gpu,
                skip_before: None,
                tail: false,
            };
            let next = spawn(request, self.wake.clone());
            self.next_area = self.decoder_area;
            self.next.replace(next);
        }

        let wants_decoder = self.state == State::Starting || (self.state == State::Playing && self.loop_at.is_some());
        if wants_decoder && showing && self.decoder.borrow().is_none()
            && let Ok(path) = &self.source
        {
            let request = DecodeRequest {
                path: path.clone(),
                probe: self.probe.clone(),
                start: self.start,
                area: wanted.area,
                software: self.no_gpu,
                skip_before: self.next_plan.skip_before,
                tail: self.tail.is_some(),
            };
            let decoder = spawn(request, self.wake.clone());
            // The run carries the plan; it stays for a respawn until the run
            // gives a frame (hidden while it opens, the slot taken back).
            if decoder.is_some() {
                self.run_plan = self.next_plan;
            }
            self.decoder.replace(decoder);
            self.decoder_area = wanted.area;
        }

        if self.state == State::Playing {
            step.animate = true;
            if let Some(stats) = &mut self.stats {
                stats.since.get_or_insert(now);
                if !step.fresh {
                    stats.repeated += 1;
                    if self.pending.is_none() {
                        stats.starved += 1;
                    }
                }
            }
        }
        if step.fresh
            && let Some(stats) = &mut self.stats
        {
            stats.presented += 1;
        }

        if let Some(error) = &self.error
            && !self.error_reported
        {
            self.error_reported = true;
            step.error = Some(error.clone());
        }

        // `on_time`: when the time changes, at most every TIME_INTERVAL while
        // playing, and at once when playback stops.
        if self.last.is_some() {
            let time = self.position();
            let due = match self.reported {
                None => true,
                Some((reported, _)) if reported == time => false,
                Some((_, at)) => self.state != State::Playing || before != self.state || now.duration_since(at) >= TIME_INTERVAL,
            };
            if due {
                self.reported = Some((time, now));
                step.time = Some((time, self.probe.as_ref().and_then(|p| p.duration)));
            }
        }

        step.image = self.last.as_ref().map(|frame| frame.image.clone());
        step
    }

    fn drain(&mut self, wanted: &Wanted, now: Instant, step: &mut Step) {
        loop {
            let message = match self.pending.take() {
                Some(frame) => Message::Frame(frame),
                None => {
                    let received = self.decoder.borrow().as_ref().and_then(Decoder::try_recv);
                    match received {
                        Some(message) => {
                            if let Some(decoder) = &*self.decoder.borrow() {
                                if self.probe.is_none() {
                                    self.probe = decoder.shared.probe.lock().unwrap_or_else(|e| e.into_inner()).clone();
                                }
                                // Any GPU failure, also one the decoder got over
                                // itself, keeps this playback off the GPU.
                                self.no_gpu |= decoder.shared.gpu_broke.load(Ordering::Relaxed);
                            }
                            self.last_progress = Some(now);
                            if let Message::Frame(_) = &message {
                                self.run_frames += 1;
                                self.next_plan = RunPlan::default();
                            }
                            message
                        }
                        None => return,
                    }
                }
            };
            match message {
                Message::Frame(frame) if self.tail.is_some() => self.tail = Some(Some(frame)),
                Message::Frame(frame) => match self.media_time(now) {
                    None => {
                        // The clock starts on the first frame shown, so a slow
                        // start never skips the beginning.
                        self.anchor = Some((now, frame.pts));
                        self.present(frame, step);
                        if wanted.paused {
                            self.start = self.position();
                            self.stop_decoder();
                            self.state = State::Paused;
                            return;
                        }
                        self.state = State::Playing;
                    }
                    Some(time) => {
                        let due = match self.loop_at {
                            Some(at) => time >= at,
                            // A millisecond for rounding, no more: a frame
                            // shows from its own time on.
                            None => frame.pts <= time + 0.001,
                        };
                        if !due {
                            self.pending = Some(frame);
                            return;
                        }
                        if self.loop_at.take().is_some() {
                            // The loop's clock starts where its first frame shows.
                            self.anchor = Some((now, frame.pts));
                        }
                        self.present(frame, step);
                    }
                },
                Message::End | Message::Failed(_) if self.promoted && self.run_frames == 0 => {
                    // The prefetched run gave nothing: open the loop once more
                    // the ordinary way (below, in this paint).
                    self.promoted = false;
                    self.decoder.replace(None);
                    return;
                }
                Message::End if self.run_frames == 0 && self.run_plan.resume_from.is_some() => {
                    // The file could not seek where the run went on (a raw
                    // stream): from the start, passing over what was shown.
                    let at = self.run_plan.resume_from;
                    self.restart(0.0);
                    self.next_plan.skip_before = at;
                    return;
                }
                Message::End if self.run_frames == 0 && self.run_plan.skip_before.is_some() => {
                    // Everything left had been shown: this is the end of the
                    // video, and loops like it.
                    if wanted.looping {
                        self.restart(0.0);
                    } else {
                        self.end();
                    }
                    return;
                }
                Message::End => {
                    if let Some(tail) = self.tail.take() {
                        match tail {
                            Some(frame) => {
                                self.present(frame, step);
                                self.end();
                            }
                            // Nothing in the last stretch either: look from the start.
                            None if self.start > 0.0 => {
                                self.restart(0.0);
                                self.tail = Some(None);
                            }
                            None => self.fail("the video has no frames".into()),
                        }
                    } else if wanted.looping && self.run_frames > 0 && self.anchor.is_some() {
                        // The last frame stays for its whole duration; the next
                        // run starts decoding now.
                        let shown_until = self.position() + 1.0 / self.rate();
                        self.end_seen = Some(shown_until);
                        self.end_overrun = false;
                        let next = self.next.replace(None);
                        self.stop_decoder();
                        self.run_frames = 0;
                        self.start = 0.0;
                        self.loop_at = Some(shown_until);
                        if let Some(next) = next {
                            // Prefetched: its first frames may be waiting, and
                            // may be due already.
                            self.decoder.replace(Some(next));
                            self.decoder_area = self.next_area;
                            self.promoted = true;
                            self.last_progress = Some(now);
                            continue;
                        }
                    } else if wanted.looping && self.run_frames == 0 && self.start > 0.0 {
                        // Sought past the end: start over.
                        self.restart(0.0);
                    } else if self.run_frames == 0 && self.start > 0.0 {
                        // Sought past the end, not looping: show the last frame.
                        let from = self.probe.as_ref().and_then(|p| p.duration).map_or(0.0, |d| d.min(self.start) - 1.0);
                        self.restart(from);
                        self.tail = Some(None);
                    } else if self.run_frames == 0 && self.last.is_none() {
                        self.fail("the video has no frames".into());
                    } else {
                        self.end();
                    }
                    return;
                }
                Message::Failed(message) => {
                    let gpu_broke = self.decoder.borrow().as_ref().is_some_and(|d| {
                        d.shared.on_gpu.load(Ordering::Relaxed) && d.shared.gpu_broke.load(Ordering::Relaxed)
                    });
                    if gpu_broke {
                        // The GPU failed this run midway: once more, without it
                        // (the file is `cpu_only`, or the GPU cools down).
                        self.recover();
                        return;
                    }
                    self.fail(message);
                    return;
                }
            }
        }
    }

    pub(crate) fn record_upload(&mut self, took: Duration, now: Instant) {
        let Some(stats) = &mut self.stats else { return };
        stats.uploads += 1;
        stats.upload_total += took;
        stats.upload_max = stats.upload_max.max(took);
        if let Some(since) = stats.since
            && now.duration_since(since) >= Duration::from_secs(2)
        {
            tracing::info!(
                "video {}: presented {} skipped {} repeated {} starved {} upload avg {:?} max {:?} over {:?}",
                self.key,
                stats.presented,
                stats.skipped,
                stats.repeated,
                stats.starved,
                stats.upload_total / stats.uploads.max(1) as u32,
                stats.upload_max,
                now.duration_since(since),
            );
            *stats = Stats { since: Some(now), ..Stats::default() };
        }
    }
}

// ---------------------------------------------------------------------------
// The element
// ---------------------------------------------------------------------------

/// The element `video(path)` materializes to, filling a styled `div` that
/// carries the script's own style (opacity and visibility included).
pub(crate) struct VideoElement {
    pub(crate) id: gpui::ElementId,
    /// Whether the script gave the element an id of its own.
    pub(crate) keyed: bool,
    pub(crate) path: String,
    pub(crate) wanted: Wanted,
    pub(crate) on_time: Option<CallbackId>,
    pub(crate) on_error: Option<CallbackId>,
    pub(crate) runtime: Weak<crate::ShellRuntime>,
}

impl gpui::Element for VideoElement {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<gpui::ElementId> {
        Some(self.id.clone())
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self, _: Option<&gpui::GlobalElementId>, _: Option<&gpui::InspectorElementId>,
        window: &mut Window, cx: &mut App,
    ) -> (gpui::LayoutId, ()) {
        let mut style = gpui::Style::default();
        style.size = gpui::size(gpui::relative(1.0).into(), gpui::relative(1.0).into());
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(
        &mut self, _: Option<&gpui::GlobalElementId>, _: Option<&gpui::InspectorElementId>,
        _: Bounds<Pixels>, _: &mut (), _: &mut Window, _: &mut App,
    ) {
    }

    fn paint(
        &mut self, id: Option<&gpui::GlobalElementId>, _: Option<&gpui::InspectorElementId>,
        bounds: Bounds<Pixels>, _: &mut (), _: &mut (), window: &mut Window, cx: &mut App,
    ) {
        let Some(id) = id else { return };
        let scale = window.scale_factor();
        let area = (
            (f32::from(bounds.size.width) * scale).round().max(0.0) as u32,
            (f32::from(bounds.size.height) * scale).round().max(0.0) as u32,
        );
        self.wanted.area = area;
        let view = window.current_view();
        let (step, alive, generation) = window.with_element_state::<Playback, _>(id, |playback, window| {
            let mut playback = match playback {
                Some(playback) if playback.key() == self.path => playback,
                // Another source under the same id starts from nothing.
                _ => new_playback(&self.path, self.keyed, view, window, cx),
            };
            // Where the picture lands; wholly clipped away (scrolled off,
            // outside an overflow-hidden parent, only its letterbox showing),
            // it decodes nothing and shows nothing.
            let picture = playback.display().map_or(bounds, |display| fit(bounds, display));
            self.wanted.visible = window.is_visible() && !window.content_mask().bounds.intersect(&picture).is_empty();
            let tools = cx.try_global::<Sources>().map(|s| s.tools.clone()).unwrap_or_default();
            let step = playback.step(&self.wanted, Instant::now(), &mut |request, wake| {
                Decoder::spawn(&tools, request, wake)
            });
            if let Some(image) = &step.image {
                let size = image.size(0);
                let display = playback
                    .display()
                    .unwrap_or((f64::from(size.width.0), f64::from(size.height.0)));
                let drawn = fit(bounds, display);
                let started = Instant::now();
                if let Err(error) = window.paint_image(drawn, drawn, Corners::default(), image.clone(), 0, false) {
                    tracing::warn!("video frame not painted: {error}");
                }
                if step.fresh {
                    playback.record_upload(started.elapsed(), Instant::now());
                }
            }
            let out = (step, Rc::downgrade(&playback.alive), playback.generation);
            (out, playback)
        });

        if step.animate {
            window.request_animation_frame();
        }

        let runtime = self.runtime.clone();
        let current = move |alive: &Weak<Cell<u64>>| alive.upgrade().is_some_and(|alive| alive.get() == generation);
        if let Some(message) = step.error {
            match self.on_error {
                Some(callback) => {
                    let (runtime, alive) = (runtime.clone(), alive.clone());
                    window.defer(cx, move |window, cx| {
                        if current(&alive)
                            && let Some(runtime) = runtime.upgrade()
                        {
                            runtime.dispatch_video_error(callback, &message, window, cx);
                        }
                    });
                }
                None => tracing::warn!("video `{}`: {message}", self.path),
            }
        }
        if let (Some((time, duration)), Some(callback)) = (step.time, self.on_time) {
            window.defer(cx, move |window, cx| {
                if current(&alive)
                    && let Some(runtime) = runtime.upgrade()
                {
                    runtime.dispatch_video_time(callback, time, duration, window, cx);
                }
            });
        }
    }
}

/// A picture of `display` aspect fitted inside `bounds`, centered.
fn fit(bounds: Bounds<Pixels>, display: (f64, f64)) -> Bounds<Pixels> {
    let (w, h) = display;
    let (bw, bh) = (f64::from(f32::from(bounds.size.width)), f64::from(f32::from(bounds.size.height)));
    let scale = (bw / w).min(bh / h);
    let drawn = gpui::size(gpui::px((w * scale) as f32), gpui::px((h * scale) as f32));
    let origin = bounds.origin
        + gpui::point((bounds.size.width - drawn.width) / 2.0, (bounds.size.height - drawn.height) / 2.0);
    Bounds::new(origin, drawn)
}

fn new_playback(path: &str, keyed: bool, view: gpui::EntityId, window: &mut Window, cx: &mut App) -> Playback {
    let source = if !keyed {
        Err("video(path) needs .id(name)".to_owned())
    } else {
        match cx.try_global::<Sources>() {
            Some(sources) => resolve(&sources.root, path),
            None => Err("video is not available in this host".to_owned()),
        }
    };
    let (wake, woken) = async_channel::bounded::<()>(1);
    // The first frame (also of a seek, also while paused), the end and a free
    // decoder slot repaint the view, which otherwise waits for its next frame.
    let waker = cx.try_global::<Sources>().is_none_or(|s| s.wakes).then(|| {
        window.spawn(cx, async move |cx| {
            while woken.recv().await.is_ok() {
                if cx.update(|_, cx| cx.notify(view)).is_err() {
                    break;
                }
            }
        })
    });
    let mut playback = Playback::new(path.to_owned(), source, wake, waker);
    // A window that is no longer shown paints nothing, so it lets the decoder
    // go here; shown again, the view paints and playing goes on.
    let (decoder, next) = (Rc::downgrade(&playback.decoder), Rc::downgrade(&playback.next));
    playback._hidden = Some(window.observe_window_visibility(move |visibility, _, cx| {
        if visibility.is_visible() {
            cx.notify(view);
        } else {
            for decoder in [&decoder, &next] {
                if let Some(decoder) = decoder.upgrade() {
                    decoder.replace(None);
                }
            }
        }
    }));
    playback
}

/// The app runs these video checks through `video_checks!` in `src/mods/render_tests.rs`.
#[cfg(any(test, feature = "render-test-support"))]
#[doc(hidden)]
#[allow(clippy::missing_panics_doc)]
pub mod checks {
    use super::*;

    /// A scratch directory, removed on drop.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "gpui-shell-video-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn probe(json: &str) -> Probe {
        parse_probe(json.as_bytes()).unwrap()
    }

    const CLIP: &str = r#"{"streams":[
        {"index":0,"codec_type":"video","width":1280,"height":720,"sample_aspect_ratio":"1:1",
         "avg_frame_rate":"60/1","duration":"2.000000","pix_fmt":"yuv420p","disposition":{"attached_pic":0}}],
        "format":{"duration":"2.1"}}"#;

    pub fn probe_reads_the_first_real_video_stream() {
        let p = probe(r#"{"streams":[
            {"index":0,"codec_type":"audio"},
            {"index":1,"codec_type":"video","width":64,"height":64,"disposition":{"attached_pic":1}},
            {"index":2,"codec_type":"video","width":720,"height":576,"sample_aspect_ratio":"16:15",
             "avg_frame_rate":"0/0","side_data_list":[{"rotation":-90}]}],
            "format":{"duration":"3.5"}}"#);
        assert_eq!(p.index, 2);
        assert_eq!(p.sar, (16, 15));
        assert!(p.quarter_turn);
        assert_eq!(p.fps, None);
        assert_eq!(p.rate(), UNKNOWN_FPS);
        assert_eq!(p.duration, Some(3.5));
        assert_eq!(p.display(), (576.0, 768.0));
        assert!(parse_probe(br#"{"streams":[{"codec_type":"audio"}]}"#).is_err());
        let unknown = probe(r#"{"streams":[{"index":0,"codec_type":"video","width":8,"height":8,"sample_aspect_ratio":"0:1","tags":{"rotate":"180"}}],"format":{}}"#);
        assert_eq!((unknown.sar, unknown.quarter_turn, unknown.duration), ((1, 1), false, None));
    }

    pub fn output_fits_the_box_and_never_grows() {
        let p = probe(CLIP);
        assert_eq!(p.rate(), 60.0);
        assert_eq!(p.output_size((640, 640)), Some((640, 360)));
        assert_eq!(p.output_size((4000, 4000)), Some((1280, 720)));
        assert_eq!(p.output_size((0, 300)), None);
        assert_eq!(p.output_size((333, 1000)), Some((332, 186)));
        let big = Probe { width: 3840, height: 2160, ..p };
        let (w, h) = big.output_size((3840, 2160)).unwrap();
        assert!(w as f64 * h as f64 <= MAX_AREA && w % 2 == 0 && h % 2 == 0, "{w}x{h}");
    }

    pub fn decoding_reads_only_local_files() {
        let p = probe(CLIP);
        let args: Vec<String> = ffmpeg_args(Path::new("/v/a b.mp4"), &p, 1.5, (640, 360), 60.0, Decode::Auto)
            .into_iter()
            .map(|a| a.into_string().unwrap())
            .collect();
        let at = |s: &str| args.iter().position(|a| a == s).unwrap();
        assert_eq!(args[at("-protocol_whitelist") + 1], "file");
        assert!(at("-protocol_whitelist") < at("-i"));
        assert_eq!(args[at("-i") + 1], "file:/v/a b.mp4");
        assert_eq!(args[at("-ss") + 1], "1.500000");
        assert!(at("-xerror") < at("-i"), "a damaged file fails rather than ends");
        let from_start: Vec<_> = ffmpeg_args(Path::new("/v/a.h264"), &p, 0.0, (64, 36), 60.0, Decode::Auto)
            .into_iter()
            .map(|a| a.into_string().unwrap())
            .collect();
        assert!(!from_start.contains(&"-ss".to_owned()), "starting is not seeking to 0");
        assert!(args.contains(&"scale=640:360:flags=bilinear,setsar=1,format=bgra".to_owned()));
        let probe_args: Vec<_> = ffprobe_args(Path::new("/v/x.mp4")).into_iter().map(|a| a.into_string().unwrap()).collect();
        assert_eq!(probe_args.last().unwrap(), "file:/v/x.mp4");
        assert!(probe_args.windows(2).any(|w| w == ["-protocol_whitelist", "file"]));
        assert!(probe_args.windows(2).any(|w| w[0] == "-show_entries" && w[1] == PROBE_ENTRIES), "only what playback reads");
        assert!(args.windows(2).any(|w| w == ["-v", "error"]));
    }

    pub fn paths_are_resolved_lexically() {
        let dir = TempDir::new();
        let root = dir.path().join("app");
        std::fs::create_dir_all(root.join("mods")).unwrap();
        std::fs::write(root.join("mods/a.mp4"), b"x").unwrap();
        let outside = dir.path().join("outside.mp4");
        std::fs::write(&outside, b"x").unwrap();
        assert_eq!(resolve(&root, "mods/a.mp4").unwrap(), root.join("mods/a.mp4"));
        assert!(resolve(&root, "../outside.mp4").is_err());
        assert!(resolve(Path::new(""), "a.mp4").is_err(), "no root, no relative videos");
        assert_eq!(resolve(&root, outside.to_str().unwrap()).unwrap(), outside);
        // Paint never asks the file system: a missing file resolves.
        assert!(resolve(&root, "mods/missing.mp4").is_ok());
    }

    // -- The state machine, with decoders the test feeds by hand. --

    struct Fake {
        frames: mpsc::SyncSender<Message>,
        started: f64,
        area: (u32, u32),
        software: bool,
        skip_before: Option<f64>,
        tail: bool,
        shared: Arc<DecoderShared>,
    }

    fn frame(pts: f64) -> VideoFrame {
        let image = image::RgbaImage::from_raw(2, 2, vec![0; 16]).unwrap();
        VideoFrame { pts, image: Arc::new(RenderImage::new(smallvec![image::Frame::new(image)])) }
    }

    struct Harness {
        playback: Playback,
        fakes: Vec<Fake>,
        probe: Probe,
        wanted: Wanted,
    }

    impl Harness {
        fn new() -> Self {
            let (wake, _) = async_channel::bounded(1);
            let mut probe = probe(CLIP);
            probe.fps = Some(10.0);
            Self {
                playback: Playback::new("a.mp4".into(), Ok("/a.mp4".into()), wake, None),
                fakes: Vec::new(),
                probe,
                wanted: Wanted { looping: true, area: (100, 100), visible: true, ..Wanted::default() },
            }
        }

        fn step(&mut self, now: Instant) -> Step {
            let (fakes, probe) = (&mut self.fakes, self.probe.clone());
            self.playback.step(&self.wanted, now, &mut |request, _| {
                let (frames_tx, frames) = mpsc::sync_channel(64);
                let (control, _) = mpsc::channel();
                let shared = Arc::new(DecoderShared::default());
                *shared.probe.lock().unwrap() = Some(probe.clone());
                fakes.push(Fake {
                    frames: frames_tx,
                    started: request.start,
                    area: request.area,
                    software: request.software,
                    skip_before: request.skip_before,
                    tail: request.tail,
                    shared: shared.clone(),
                });
                Some(Decoder { frames, control, shared })
            })
        }

        fn send(&self, message: Message) {
            let _ = self.fakes.last().unwrap().frames.send(message);
        }

        fn shown(&self) -> Option<f64> {
            self.playback.last.as_ref().map(|f| f.pts)
        }
    }

    pub fn two_frames_play_on_the_clock_from_the_first_frame_shown() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        assert!(h.step(t0).image.is_none());
        assert_eq!(h.fakes.len(), 1);
        // A slow start: the first frame arrives a second later and still shows.
        h.send(Message::Frame(frame(0.0)));
        h.send(Message::Frame(frame(0.1)));
        let t1 = t0 + Duration::from_secs(1);
        let s = h.step(t1);
        assert!(s.fresh && s.animate);
        assert_eq!(h.shown(), Some(0.0));
        assert_eq!(h.playback.state(), State::Playing);
        let s = h.step(t1 + Duration::from_millis(20));
        assert!(!s.fresh, "the second frame is not due yet");
        assert_eq!(h.shown(), Some(0.0));
        let s = h.step(t1 + Duration::from_millis(100));
        assert!(s.fresh);
        assert_eq!(h.shown(), Some(0.1));
    }

    pub fn a_late_paint_shows_the_newest_due_frame() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        for i in 0..4 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0);
        h.step(t0 + Duration::from_millis(310));
        assert_eq!(h.shown(), Some(0.3));
    }

    pub fn pausing_stops_the_decoder_and_resumes_after_the_shown_frame() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::Frame(frame(0.0)));
        h.send(Message::Frame(frame(0.1)));
        h.step(t0);
        h.step(t0 + Duration::from_millis(100));
        h.wanted.paused = true;
        let s = h.step(t0 + Duration::from_millis(500));
        assert_eq!(h.playback.state(), State::Paused);
        assert!(h.playback.decoder.borrow().is_none() && !s.animate);
        assert_eq!(h.shown(), Some(0.1), "the paused frame stays");
        h.wanted.paused = false;
        h.step(t0 + Duration::from_secs(5));
        assert_eq!(h.fakes.len(), 2);
        assert!((h.fakes[1].started - 0.2).abs() < 1e-9);
        assert_eq!(h.shown(), Some(0.1), "still shown until the next frame");
    }

    pub fn a_paused_seek_shows_its_frame_and_stops_decoding() {
        let mut h = Harness::new();
        h.wanted.paused = true;
        h.wanted.seek = Some((1.5, "a".into()));
        let t0 = Instant::now();
        h.step(t0);
        assert_eq!(h.fakes[0].started, 1.5);
        h.send(Message::Frame(frame(1.5)));
        let s = h.step(t0);
        assert!(s.fresh);
        assert_eq!(s.time.map(|t| t.0), Some(1.5));
        assert_eq!(h.playback.state(), State::Paused);
        assert!(h.playback.decoder.borrow().is_none());
        // The same token is not applied twice.
        h.step(t0 + Duration::from_secs(1));
        assert_eq!(h.fakes.len(), 1);
        h.wanted.seek = Some((0.5, "b".into()));
        h.step(t0 + Duration::from_secs(1));
        assert_eq!(h.fakes.len(), 2);
        assert_eq!(h.fakes[1].started, 0.5);
        assert_eq!(h.shown(), Some(1.5), "the old frame shows until the new one");
    }

    pub fn truncated_input_fails_once_and_never_respawns() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::Frame(frame(0.0)));
        h.send(Message::Failed("the video ended inside a frame".into()));
        let s = h.step(t0);
        assert_eq!(s.error.as_deref(), Some("the video ended inside a frame"));
        assert_eq!(h.playback.state(), State::Failed);
        let s = h.step(t0 + Duration::from_secs(1));
        assert!(s.error.is_none() && !s.animate);
        assert!(s.image.is_some(), "the last frame stays");
        assert_eq!(h.fakes.len(), 1);
    }

    pub fn looping_restarts_after_the_tail_and_not_looping_ends() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::Frame(frame(0.0)));
        h.send(Message::Frame(frame(0.1)));
        h.send(Message::End);
        h.step(t0);
        h.step(t0 + Duration::from_millis(30));
        assert_eq!(h.fakes.len(), 1, "the tail frame is not due yet");
        h.step(t0 + Duration::from_millis(100));
        assert_eq!(h.shown(), Some(0.1));
        assert_eq!(h.fakes.len(), 2);
        assert_eq!(h.fakes[1].started, 0.0);

        h.wanted.looping = false;
        h.send(Message::Frame(frame(0.0)));
        h.send(Message::End);
        h.step(t0 + Duration::from_millis(200));
        let s = h.step(t0 + Duration::from_millis(300));
        assert_eq!(h.playback.state(), State::Ended);
        assert!(!s.animate && s.image.is_some());
        assert_eq!(h.fakes.len(), 2);
    }

    pub fn an_empty_looping_file_fails_instead_of_respawning() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::End);
        let s = h.step(t0);
        assert_eq!(h.playback.state(), State::Failed);
        assert!(s.error.is_some());
        assert_eq!(h.fakes.len(), 1);
    }

    pub fn a_seek_past_the_end_loops_to_the_start() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.wanted.seek = Some((9.0, "end".into()));
        h.step(t0);
        h.send(Message::End);
        h.step(t0);
        assert_eq!(h.playback.state(), State::Starting);
        assert_eq!(h.fakes.len(), 2);
        assert_eq!(h.fakes[1].started, 0.0);
    }

    pub fn a_seek_past_the_end_not_looping_shows_the_last_frame() {
        let mut h = Harness::new();
        h.wanted.looping = false;
        h.wanted.seek = Some((9.0, "end".into()));
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::End);
        let s = h.step(t0);
        assert!(s.image.is_none() && s.error.is_none());
        // The clip lasts 2 s: the last second is searched for its last frame.
        assert_eq!(h.fakes.len(), 2);
        assert_eq!(h.fakes[1].started, 1.0);
        h.send(Message::Frame(frame(1.0)));
        h.send(Message::Frame(frame(1.9)));
        h.send(Message::End);
        let s = h.step(t0);
        assert_eq!(h.playback.state(), State::Ended);
        assert!(s.image.is_some() && s.fresh && s.error.is_none());
        assert_eq!(h.shown(), Some(1.9));
        assert_eq!(s.time, Some((1.9, Some(2.0))));
        // Nothing in the last second either: from the start, then give up.
        let mut h = Harness::new();
        h.wanted.looping = false;
        h.wanted.seek = Some((9.0, "end".into()));
        h.step(t0);
        h.send(Message::End);
        h.step(t0);
        h.send(Message::End);
        h.step(t0);
        assert_eq!(h.fakes.last().unwrap().started, 0.0);
        h.send(Message::End);
        let s = h.step(t0);
        assert_eq!(h.playback.state(), State::Failed);
        assert!(s.error.is_some());
        assert_eq!(h.fakes.len(), 3);
    }

    pub fn a_seek_made_while_hidden_applies_once_shown() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::Frame(frame(0.0)));
        h.step(t0);
        for hide in [|w: &mut Wanted| w.area = (0, 0), |w: &mut Wanted| w.visible = false] {
            hide(&mut h.wanted);
            h.wanted.seek = Some((1.5, format!("{:?}", Instant::now())));
            h.step(t0);
            assert!(h.playback.decoder.borrow().is_none());
            h.step(t0 + Duration::from_millis(50));
            h.wanted.area = (100, 100);
            h.wanted.visible = true;
            h.step(t0 + Duration::from_millis(100));
            assert_eq!(h.fakes.last().unwrap().started, 1.5);
        }
    }

    pub fn a_hidden_video_decodes_nothing_and_goes_on_once_shown() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.wanted.visible = false;
        let s = h.step(t0);
        assert!(h.fakes.is_empty() && !s.animate);
        h.wanted.visible = true;
        h.step(t0);
        h.send(Message::Frame(frame(0.0)));
        h.send(Message::Frame(frame(0.1)));
        h.step(t0);
        h.step(t0 + Duration::from_millis(100));
        h.wanted.visible = false;
        let s = h.step(t0 + Duration::from_millis(500));
        assert!(h.playback.decoder.borrow().is_none());
        assert!(!s.fresh && !s.animate, "a clipped frame is not presented");
        h.wanted.visible = true;
        h.step(t0 + Duration::from_secs(5));
        assert_eq!(h.fakes.len(), 2);
        assert!((h.fakes[1].started - 0.2).abs() < 1e-9);
        // The window let the decoder go: shown again, it goes on from there.
        h.send(Message::Frame(frame(0.2)));
        h.step(t0 + Duration::from_secs(5));
        h.playback.decoder.replace(None);
        h.step(t0 + Duration::from_secs(6));
        assert_eq!(h.fakes.len(), 3);
        assert!((h.fakes[2].started - 0.3).abs() < 1e-9);
    }

    pub fn the_last_frame_shows_its_whole_duration_before_a_loop() {
        let mut h = Harness::new();
        h.probe.fps = Some(1.0);
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::Frame(frame(0.0)));
        h.send(Message::Frame(frame(1.0)));
        h.send(Message::End);
        h.step(t0);
        h.step(t0 + Duration::from_millis(500));
        assert_eq!(h.shown(), Some(0.0), "a frame never shows early");
        h.step(t0 + Duration::from_millis(1000));
        assert_eq!(h.shown(), Some(1.0));
        assert_eq!(h.fakes.len(), 2, "the next run decodes ahead");
        h.send(Message::Frame(frame(0.0)));
        h.step(t0 + Duration::from_millis(1500));
        assert_eq!(h.shown(), Some(1.0), "the last frame holds for its second");
        let s = h.step(t0 + Duration::from_millis(2000));
        assert!(s.fresh);
        assert_eq!(h.shown(), Some(0.0));
        // The loop's clock starts on its first frame.
        h.send(Message::Frame(frame(1.0)));
        h.step(t0 + Duration::from_millis(2900));
        assert_eq!(h.shown(), Some(0.0));
        h.step(t0 + Duration::from_millis(3000));
        assert_eq!(h.shown(), Some(1.0));
    }

    pub fn a_resize_restarts_the_decoder_once_the_size_holds() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        for i in 0..20 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0);
        // Within 10%: never restarts.
        h.wanted.area = (95, 95);
        h.step(t0 + Duration::from_millis(10));
        h.step(t0 + Duration::from_millis(400));
        assert_eq!(h.fakes.len(), 1);
        h.wanted.area = (50, 50);
        h.step(t0 + Duration::from_millis(500));
        h.step(t0 + Duration::from_millis(600));
        assert_eq!(h.fakes.len(), 1, "not before the size has held");
        h.step(t0 + Duration::from_millis(700));
        assert_eq!(h.fakes.len(), 2);
        assert!((h.fakes[1].started - 0.7).abs() < 0.01, "{}", h.fakes[1].started);
        assert!(h.playback.last.is_some(), "the old frame shows meanwhile");
    }

    pub fn time_reports_are_throttled_and_deduplicated() {
        let mut h = Harness::new();
        h.probe.fps = Some(60.0);
        let t0 = Instant::now();
        h.step(t0);
        for i in 0..30 {
            h.send(Message::Frame(frame(i as f64 / 60.0)));
        }
        let mut reports = 0;
        for ms in (0..=480).step_by(16) {
            reports += h.step(t0 + Duration::from_millis(ms)).time.is_some() as u32;
        }
        assert!((2..=3).contains(&reports), "{reports}");
        h.wanted.paused = true;
        assert!(h.step(t0 + Duration::from_millis(500)).time.is_some(), "pausing reports at once");
        let quiet = (0..5).filter(|i| h.step(t0 + Duration::from_secs(1 + i)).time.is_some()).count();
        assert_eq!(quiet, 0, "a paused video does not report the same time again");
    }

    // -- Real threads, with shell scripts standing in for ffprobe and ffmpeg. --

    #[cfg(unix)]
    fn script(dir: &Path, name: &str, body: &str) -> OsString {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.into_os_string()
    }

    #[cfg(unix)]
    fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
        let until = Instant::now() + Duration::from_secs(5);
        while !done() {
            assert!(Instant::now() < until, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A decoder, once one of [`MAX_DECODERS`] is free: other tests in this
    /// process may hold them.
    #[cfg(unix)]
    fn spawn_waiting(tools: &Tools, request: impl Fn() -> DecodeRequest, wake: async_channel::Sender<()>) -> Decoder {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(decoder) = Decoder::spawn(tools, request(), wake.clone()) {
                return decoder;
            }
            assert!(Instant::now() < until, "no decoder slot came free");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[cfg(unix)]
    fn alive(pid: &str) -> bool {
        // A zombie still has a /proc entry; it counts as alive until reaped.
        Path::new(&format!("/proc/{pid}")).exists()
    }

    #[cfg(target_os = "linux")]
    pub fn dropping_a_decoder_with_a_full_queue_returns_at_once_and_reaps_ffmpeg() {
        let dir = TempDir::new();
        let pids = dir.path().join("pid");
        let tools = Tools {
            ffprobe: script(dir.path(), "ffprobe", &format!("echo '{}'", CLIP.replace('\n', " "))),
            ffmpeg: script(dir.path(), "ffmpeg", &format!("echo $$ > {}\nexec cat /dev/zero", pids.display())),
            startup: STARTUP,
        };
        let (wake, _woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: None, start: 0.0, area: (64, 36), software: true, skip_before: None, tail: false };
        let decoder = spawn_waiting(&tools, request, wake);
        wait_for("a frame", || match decoder.frames.try_recv() {
            Ok(Message::Frame(_)) => true,
            Ok(Message::Failed(message)) => panic!("{message}"),
            _ => false,
        });
        let shared = decoder.shared.clone();
        wait_for("ffmpeg's pid", || std::fs::read_to_string(&pids).is_ok_and(|s| s.ends_with('\n')));
        let pid = std::fs::read_to_string(&pids).unwrap().trim().to_owned();
        // Let the queue fill so the reader blocks on it.
        std::thread::sleep(Duration::from_millis(50));
        let started = Instant::now();
        drop(decoder);
        // Not waiting on the reader or the child, which would take seconds.
        assert!(started.elapsed() < Duration::from_millis(300), "{:?}", started.elapsed());
        wait_for("the slot to be released", || shared.released.load(Ordering::Acquire));
        wait_for("ffmpeg to be reaped", || !alive(&pid));
    }

    #[cfg(target_os = "linux")]
    pub fn dropping_a_decoder_while_probing_reaps_ffprobe() {
        let dir = TempDir::new();
        let pids = dir.path().join("pid");
        let tools = Tools {
            ffprobe: script(dir.path(), "ffprobe", &format!("echo $$ > {}\nexec sleep 30", pids.display())),
            ffmpeg: script(dir.path(), "ffmpeg", "exit 1"),
            startup: STARTUP,
        };
        let (wake, _woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: None, start: 0.0, area: (64, 36), software: true, skip_before: None, tail: false };
        let decoder = spawn_waiting(&tools, request, wake);
        let shared = decoder.shared.clone();
        wait_for("ffprobe's pid", || std::fs::read_to_string(&pids).is_ok_and(|s| s.ends_with('\n')));
        let pid = std::fs::read_to_string(&pids).unwrap().trim().to_owned();
        let started = Instant::now();
        drop(decoder);
        assert!(started.elapsed() < Duration::from_millis(300), "{:?}", started.elapsed());
        wait_for("the slot to be released", || shared.released.load(Ordering::Acquire));
        wait_for("ffprobe to be reaped", || !alive(&pid));
    }

    #[cfg(unix)]
    pub fn a_clean_end_and_a_short_read_are_told_apart() {
        let dir = TempDir::new();
        let frame_bytes = 64 * 36 * 4;
        let run = |ffmpeg: OsString| {
            let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup: STARTUP };
            let (wake, woken) = async_channel::bounded(1);
            let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software: true, skip_before: None, tail: false };
            let decoder = spawn_waiting(&tools, request, wake);
            let mut frames = 0;
            loop {
                match decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message") {
                    Message::Frame(_) => {
                        if frames == 0 {
                            wait_for("the first frame's wake", || woken.try_recv().is_ok());
                        }
                        frames += 1;
                    }
                    Message::End => return (frames, None),
                    Message::Failed(message) => return (frames, Some(message)),
                }
            }
        };
        let clean = script(dir.path(), "clean", &format!("head -c {} /dev/zero", frame_bytes * 2));
        assert_eq!(run(clean), (2, None));
        let short = script(dir.path(), "short", &format!("head -c {} /dev/zero", frame_bytes * 2 + 10));
        assert_eq!(run(short).0, 2);
        let failing = script(dir.path(), "failing", &format!("head -c {frame_bytes} /dev/zero; echo 'bad input' >&2; exit 1"));
        assert_eq!(run(failing), (1, Some("bad input".to_owned())));
    }

    pub fn removed_waiting_videos_leave_the_wait_list() {
        let (holder, _held) = async_channel::bounded(1);
        let mut held = Vec::new();
        while let Some(slot) = Slot::acquire(&holder) {
            held.push(slot);
        }
        for _ in 0..1000 {
            let (wake, woken) = async_channel::bounded::<()>(1);
            let _ = Slot::acquire(&wake);
            drop(woken);
        }
        let closed = SLOTS.lock().unwrap().1.iter().filter(|w| w.is_closed()).count();
        drop(held);
        assert!(closed <= 1, "{closed} removed videos still wait");
    }

    #[cfg(target_os = "linux")]
    pub fn a_cancel_is_heard_after_a_child_closes_its_output() {
        let dir = TempDir::new();
        let pids = dir.path().join("pid");
        let child = script(dir.path(), "child", &format!("echo $$ > {}\nexec 1>&-\nexec sleep 30", pids.display()));
        for probing in [true, false] {
            let _ = std::fs::remove_file(&pids);
            let tools = Tools { ffprobe: child.clone(), ffmpeg: child.clone(), startup: STARTUP };
            let (wake, _woken) = async_channel::bounded(1);
            let file = dir.path().join("x.mp4");
            std::fs::write(&file, b"x").unwrap();
            let request = || DecodeRequest {
                path: file.clone(),
                probe: (!probing).then(|| probe(CLIP)),
                start: 0.0,
                area: (64, 36),
                software: true,
                skip_before: None,
                tail: false,
            };
            let decoder = spawn_waiting(&tools, request, wake);
            let shared = decoder.shared.clone();
            wait_for("the child's pid", || std::fs::read_to_string(&pids).is_ok_and(|s| s.ends_with('\n')));
            let pid = std::fs::read_to_string(&pids).unwrap().trim().to_owned();
            // Let the supervisor see the closed output and start waiting.
            std::thread::sleep(Duration::from_millis(100));
            drop(decoder);
            let until = Instant::now() + Duration::from_secs(1);
            while !shared.released.load(Ordering::Acquire) {
                assert!(Instant::now() < until, "probing={probing}: a cancel went unheard");
                std::thread::sleep(Duration::from_millis(5));
            }
            wait_for("the child to be reaped", || !alive(&pid));
        }
    }

    /// Real ffmpeg, when installed: a truncated MP4 fails instead of ending,
    /// and a raw H.264 stream plays from its start.
    #[cfg(unix)]
    pub fn real_files_fail_when_damaged_and_play_from_their_start() {
        // Real decoders share the GPU: one such check at a time.
        let _serial = GPU_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(status) = Command::new("ffmpeg").arg("-version").stdout(Stdio::null()).status() else {
            eprintln!("skipped: no ffmpeg");
            return;
        };
        assert!(status.success());
        let dir = TempDir::new();
        let clip = dir.path().join("clip.mp4");
        let made = Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30", "-t", "4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
            .arg(&clip)
            .status()
            .unwrap();
        assert!(made.success());
        let raw = dir.path().join("clip.h264");
        let extracted = Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-i"])
            .arg(&clip)
            .args(["-t", "1", "-c:v", "copy", "-bsf:v", "h264_mp4toannexb", "-f", "h264"])
            .arg(&raw)
            .status()
            .unwrap();
        assert!(extracted.success());
        // Metadata far larger than what playback reads.
        let meta = dir.path().join("meta.txt");
        std::fs::write(&meta, format!(";FFMETADATA1\ncomment={}\n", "x".repeat(1_100_000))).unwrap();
        let tagged = dir.path().join("tagged.mkv");
        let made = Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-i"])
            .arg(&clip)
            .arg("-i")
            .arg(&meta)
            .args(["-map_metadata", "1", "-c", "copy"])
            .arg(&tagged)
            .status()
            .unwrap();
        assert!(made.success());
        let bytes = std::fs::read(&clip).unwrap();
        let partial = dir.path().join("partial.mp4");
        std::fs::write(&partial, &bytes[..bytes.len() * 2 / 3]).unwrap();

        let run = |path: &Path| {
            let (wake, _woken) = async_channel::bounded(1);
            let request = || DecodeRequest { path: path.to_path_buf(), probe: None, start: 0.0, area: (64, 48), software: true, skip_before: None, tail: false };
            let decoder = spawn_waiting(&Tools::default(), request, wake);
            let mut frames = 0;
            loop {
                match decoder.frames.recv_timeout(Duration::from_secs(30)).expect("a message") {
                    Message::Frame(_) => frames += 1,
                    Message::End => return (frames, None),
                    Message::Failed(message) => return (frames, Some(message)),
                }
            }
        };
        let (frames, error) = run(&partial);
        assert!(error.is_some(), "a truncated MP4 ended cleanly after {frames} frames");
        let (frames, error) = run(&raw);
        assert!(error.is_none() && frames > 0, "raw H.264: {frames} frames, {error:?}");
        let (frames, error) = run(&tagged);
        assert!(error.is_none() && frames > 0, "1 MB of tags: {frames} frames, {error:?}");
        // ffprobe refuses what is not a video file: no check of our own.
        assert!(run(&dir.path().join("missing.mp4")).1.is_some_and(|e| e.contains("No such file")));
        assert!(run(dir.path()).1.is_some(), "a directory");
    }

    /// A seek past the end, from many queuefuls before it: the worker sends
    /// the last frame alone, with a wake, and nothing waits for a paint.
    #[cfg(unix)]
    pub fn a_tail_search_sends_only_the_last_frame() {
        let dir = TempDir::new();
        let frame_bytes = 64 * 36 * 4;
        let ffmpeg = script(dir.path(), "ffmpeg", &format!("head -c {} /dev/zero", frame_bytes * (QUEUE_FRAMES * 4)));
        let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup: STARTUP };
        let (wake, woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 1.0, area: (64, 36), software: true, skip_before: None, tail: true };
        let decoder = spawn_waiting(&tools, request, wake);
        // No one drains until the end has come.
        wait_for("the wake", || woken.try_recv().is_ok());
        let mut messages = Vec::new();
        while !matches!(messages.last(), Some(Message::End | Message::Failed(_))) {
            messages.push(decoder.frames.recv_timeout(Duration::from_secs(5)).expect("the end"));
        }
        assert_eq!(messages.len(), 2, "one frame and the end");
        let Message::Frame(last) = &messages[0] else { panic!("not a frame") };
        assert!((last.pts - (1.0 + (QUEUE_FRAMES * 4 - 1) as f64 / 60.0)).abs() < 1e-9, "{}", last.pts);
        assert!(matches!(messages[1], Message::End));
    }

    /// The window let a run go (unmapped) after it failed: the failure is not
    /// applied when shown again; a fresh run starts instead.
    pub fn a_result_from_a_released_run_is_discarded() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::Failed("No such file or directory".into()));
        // What the window's visibility observer does on hide.
        h.playback.decoder.replace(None);
        let s = h.step(t0 + Duration::from_secs(2));
        assert!(s.error.is_none());
        assert_ne!(h.playback.state(), State::Failed);
        assert_eq!(h.fakes.len(), 2, "a fresh run");
        h.send(Message::Frame(frame(0.0)));
        assert!(h.step(t0 + Duration::from_secs(2)).fresh);
    }

    /// A playing looping run near its end, with the next run prefetched:
    /// frames 0.0..=1.9 at 10 fps of a 2 s clip, at 1.3 s.
    fn near_the_loop() -> (Harness, Instant) {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        for i in 0..20 {
            let _ = h.fakes[0].frames.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0);
        h.step(t0 + Duration::from_millis(1200));
        assert_eq!(h.fakes.len(), 1, "0.8 s left: not yet");
        h.step(t0 + Duration::from_millis(1300));
        assert_eq!(h.fakes.len(), 2, "0.7 s left: the next run starts");
        assert_eq!(h.fakes[1].started, 0.0);
        (h, t0)
    }

    pub fn a_prefetched_loop_shows_its_first_frame_on_time() {
        let (mut h, t0) = near_the_loop();
        let _ = h.fakes[1].frames.send(Message::Frame(frame(0.0)));
        let _ = h.fakes[1].frames.send(Message::Frame(frame(0.1)));
        let _ = h.fakes[0].frames.send(Message::End);
        h.step(t0 + Duration::from_millis(1900));
        assert_eq!(h.shown(), Some(1.9));
        h.step(t0 + Duration::from_millis(1950));
        assert_eq!(h.shown(), Some(1.9), "the last frame holds for its whole duration");
        let s = h.step(t0 + Duration::from_millis(2000));
        assert!(s.fresh, "the loop's first frame was waiting at the loop point");
        assert_eq!(h.shown(), Some(0.0));
        assert!(h.playback.pending.is_some(), "and the one after it: no stall");
        assert_eq!(h.fakes.len(), 2, "no run started at the loop point");
        let s = h.step(t0 + Duration::from_millis(2100));
        assert!(s.fresh);
        assert_eq!(h.shown(), Some(0.1));
    }

    pub fn a_prefetched_loop_is_dropped_when_it_will_not_play() {
        // Paused, sought, hidden, or looping turned off: the next run goes.
        let (mut h, t0) = near_the_loop();
        h.wanted.paused = true;
        h.step(t0 + Duration::from_millis(1400));
        assert!(h.playback.next.borrow().is_none());

        let (mut h, t0) = near_the_loop();
        h.wanted.seek = Some((0.5, "s".into()));
        h.step(t0 + Duration::from_millis(1400));
        assert!(h.playback.next.borrow().is_none());
        assert_eq!(h.fakes.last().unwrap().started, 0.5);

        let (mut h, t0) = near_the_loop();
        h.wanted.visible = false;
        h.step(t0 + Duration::from_millis(1400));
        assert!(h.playback.next.borrow().is_none() && h.playback.decoder.borrow().is_none());

        let (mut h, t0) = near_the_loop();
        h.wanted.looping = false;
        h.step(t0 + Duration::from_millis(1400));
        assert!(h.playback.next.borrow().is_none());
        let _ = h.fakes[0].frames.send(Message::End);
        h.step(t0 + Duration::from_millis(1900));
        let s = h.step(t0 + Duration::from_millis(2500));
        assert_eq!(h.playback.state(), State::Ended);
        assert_eq!(h.shown(), Some(1.9));
        assert!(!s.animate);
        assert_eq!(h.fakes.len(), 2);
    }

    /// The prefetched run failed (the file was briefly gone): the loop opens
    /// once more the ordinary way, and fails only if that fails too.
    pub fn a_failed_prefetch_opens_the_loop_again() {
        for second_fails in [false, true] {
            let (mut h, t0) = near_the_loop();
            let _ = h.fakes[1].frames.send(Message::Failed("could not open".into()));
            let _ = h.fakes[0].frames.send(Message::End);
            let s = h.step(t0 + Duration::from_millis(1900));
            assert!(s.error.is_none());
            assert_eq!(h.fakes.len(), 3, "an ordinary run at the loop point");
            assert_eq!(h.fakes[2].started, 0.0);
            if second_fails {
                let _ = h.fakes[2].frames.send(Message::Failed("still gone".into()));
                let s = h.step(t0 + Duration::from_millis(2000));
                assert_eq!(s.error.as_deref(), Some("still gone"));
                assert_eq!(h.playback.state(), State::Failed);
            } else {
                let _ = h.fakes[2].frames.send(Message::Frame(frame(0.0)));
                h.step(t0 + Duration::from_millis(2000));
                assert_eq!(h.shown(), Some(0.0));
                assert_eq!(h.playback.state(), State::Playing);
            }
        }
    }

    /// A run that stops giving frames does not start (or keep) a second one.
    pub fn a_stalled_run_holds_no_prefetch() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::Frame(frame(0.0)));
        h.step(t0);
        h.step(t0 + Duration::from_secs(60));
        // No prefetch: the clock passed the end, the frames did not. The
        // watchdog restarts the stuck run from its next frame instead.
        assert_eq!(h.fakes.len(), 2);
        assert!((h.fakes[1].started - 0.1).abs() < 1e-9, "{}", h.fakes[1].started);

        let (mut h, t0) = near_the_loop();
        // Frames up to 1.9 are queued; drain them, then nothing more comes.
        h.step(t0 + Duration::from_millis(1900));
        assert!(h.playback.next.borrow().is_some());
        h.step(t0 + Duration::from_millis(3500));
        assert!(h.playback.next.borrow().is_none(), "released while the run is stuck");
        assert_eq!(h.fakes.len(), 2);
    }

    /// A passing resize on the prefetch paint does not size the next loop.
    pub fn a_prefetch_uses_the_running_decoders_size() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        for i in 0..20 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0);
        h.wanted.area = (10, 10);
        h.step(t0 + Duration::from_millis(1300));
        assert_eq!(h.fakes.len(), 2);
        assert_eq!(h.fakes[1].area, (100, 100));
        assert_eq!(h.playback.next_area, (100, 100));
    }

    /// The end is read in the same paint as the loop point: the waiting first
    /// frame of the next loop shows in that paint, not one later.
    pub fn a_loop_read_late_shows_its_first_frame_at_once() {
        let (mut h, t0) = near_the_loop();
        let _ = h.fakes[1].frames.send(Message::Frame(frame(0.0)));
        let _ = h.fakes[0].frames.send(Message::End);
        let s = h.step(t0 + Duration::from_millis(2000));
        assert!(s.fresh);
        assert_eq!(h.shown(), Some(0.0));
    }

    /// A file whose duration runs past its picture: later loops prefetch from
    /// where the picture really ended.
    pub fn later_loops_prefetch_from_where_the_video_ended() {
        let mut h = Harness::new();
        h.probe.duration = Some(5.0);
        let t0 = Instant::now();
        h.step(t0);
        for i in 0..20 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.send(Message::End);
        h.step(t0);
        h.step(t0 + Duration::from_millis(1900));
        assert_eq!(h.fakes.len(), 2, "the first loop: started at the end");
        for i in 0..20 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0 + Duration::from_millis(2000));
        h.step(t0 + Duration::from_millis(3300));
        assert_eq!(h.fakes.len(), 3, "the second: prefetched 0.7 s before the seen end");
    }

    /// Frames go on past the expected end (a header that undercounts): the
    /// prefetch goes, this run makes no new one, and its real end sets the next.
    pub fn an_underestimated_end_drops_the_prefetch() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        for i in 0..40 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0);
        h.step(t0 + Duration::from_millis(1300));
        assert_eq!(h.fakes.len(), 2, "prefetched for the 2 s the file claims");
        h.step(t0 + Duration::from_millis(2800));
        assert!(h.playback.next.borrow().is_none(), "past the claimed end: dropped");
        h.step(t0 + Duration::from_millis(3500));
        assert_eq!(h.fakes.len(), 2, "and not started again this run");
        let _ = h.fakes[0].frames.send(Message::End);
        h.step(t0 + Duration::from_millis(3900));
        assert_eq!(h.fakes.len(), 3, "the loop starts the ordinary way");
        assert_eq!(h.playback.end_seen, Some(4.0));
        for i in 0..40 {
            let _ = h.fakes[2].frames.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0 + Duration::from_millis(4000));
        h.step(t0 + Duration::from_millis(7300));
        assert_eq!(h.fakes.len(), 4, "the next loop prefetches from the real end");
    }

    /// The GPU failed midway (out of GPU memory): playing goes on from the
    /// next frame the ordinary way, without an error.
    pub fn a_gpu_failure_midway_goes_on_the_ordinary_way() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        h.fakes[0].shared.on_gpu.store(true, Ordering::Relaxed);
        h.send(Message::Frame(frame(0.0)));
        h.send(Message::Frame(frame(0.1)));
        h.step(t0);
        h.step(t0 + Duration::from_millis(100));
        h.fakes[0].shared.gpu_broke.store(true, Ordering::Relaxed);
        h.fakes[0].shared.gpu_broke.store(true, Ordering::Relaxed);
        h.send(Message::Failed("Cannot allocate memory".into()));
        let s = h.step(t0 + Duration::from_millis(200));
        assert!(s.error.is_none());
        assert_eq!(h.fakes.len(), 2);
        assert!((h.fakes[1].started - 0.2).abs() < 1e-9 && h.fakes[1].software);
        assert_eq!(h.shown(), Some(0.1), "the last frame stays meanwhile");
        // The ordinary way fails too: that is the error.
        h.send(Message::Failed("still broken".into()));
        let s = h.step(t0 + Duration::from_millis(300));
        assert_eq!(s.error.as_deref(), Some("still broken"));
    }

    /// Breaks the GPU of the harness's running decoder for this file.
    fn break_gpu(fake: &Fake) {
        for flag in [&fake.shared.on_gpu, &fake.shared.gpu_broke] {
            flag.store(true, Ordering::Relaxed);
        }
    }

    /// The GPU fails while looking for the last frame (a paused seek past
    /// the end): the same search runs again without it.
    pub fn a_gpu_failure_in_a_tail_search_searches_again() {
        let mut h = Harness::new();
        h.wanted.looping = false;
        h.wanted.paused = true;
        h.wanted.seek = Some((9.0, "end".into()));
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::End);
        h.step(t0);
        assert!(h.fakes[1].tail && h.fakes[1].started == 1.0);
        break_gpu(&h.fakes[1]);
        h.send(Message::Failed("device lost".into()));
        let s = h.step(t0);
        assert!(s.error.is_none());
        assert_eq!(h.fakes.len(), 3);
        assert!(h.fakes[2].tail && h.fakes[2].started == 1.0 && h.fakes[2].software);
        h.send(Message::Frame(frame(1.9)));
        h.send(Message::End);
        h.step(t0);
        assert_eq!(h.shown(), Some(1.9));
        assert_eq!(h.playback.state(), State::Ended);
    }

    /// The run that goes on after a GPU failure cannot seek (a raw stream
    /// gives nothing from there): it goes from the start, passing over the
    /// frames already shown, and does not end.
    pub fn a_recovery_that_cannot_seek_goes_from_the_start() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::Frame(frame(0.0)));
        h.send(Message::Frame(frame(0.1)));
        h.step(t0);
        h.step(t0 + Duration::from_millis(100));
        break_gpu(&h.fakes[0]);
        h.send(Message::Failed("device lost".into()));
        h.step(t0 + Duration::from_millis(150));
        assert!((h.fakes[1].started - 0.2).abs() < 1e-9 && h.fakes[1].software);
        h.send(Message::End);
        let s = h.step(t0 + Duration::from_millis(160));
        assert!(s.error.is_none());
        assert_eq!(h.fakes.len(), 3);
        assert_eq!(h.fakes[2].started, 0.0);
        // Its decoder passes over the frames shown before: the first frame
        // that comes out is the one to go on from, and it repaints.
        assert_eq!(h.fakes[2].skip_before, Some(0.2));
        for i in 2..5 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        let s = h.step(t0 + Duration::from_millis(200));
        assert!(s.fresh);
        assert_eq!(h.shown(), Some(0.2));
        assert_eq!(h.playback.state(), State::Playing);
    }

    /// The GPU is lost for the whole process midway (no per-file mark, no
    /// cooldown): the recovery, and every later run, decode in software.
    pub fn a_recovery_after_losing_cuda_decodes_in_software() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::Frame(frame(0.0)));
        h.step(t0);
        for flag in [&h.fakes[0].shared.on_gpu, &h.fakes[0].shared.gpu_broke] {
            flag.store(true, Ordering::Relaxed);
        }
        h.send(Message::Failed("CUDA_ERROR_NOT_INITIALIZED".into()));
        h.step(t0 + Duration::from_millis(50));
        assert_eq!(h.fakes.len(), 2);
        assert!(h.fakes[1].software && h.fakes[1].software);
        h.send(Message::Frame(frame(0.1)));
        h.step(t0 + Duration::from_millis(60));
        h.wanted.seek = Some((0.5, "s".into()));
        h.step(t0 + Duration::from_millis(70));
        assert!(h.fakes[2].software, "later runs too");
    }

    /// The next loop's run takes long to open (within its startup deadline):
    /// the playing watchdog leaves it alone until it gave a frame.
    pub fn a_slow_loop_opening_is_not_a_hang() {
        let (mut h, t0) = near_the_loop();
        let _ = h.fakes[0].frames.send(Message::End);
        h.step(t0 + Duration::from_millis(1900));
        for ms in (2000..=6500).step_by(500) {
            h.step(t0 + Duration::from_millis(ms));
        }
        assert_eq!(h.fakes.len(), 2, "no restart while the loop opens");
        assert!(!h.playback.watchdog_tripped);
        let _ = h.fakes[1].frames.send(Message::Frame(frame(0.0)));
        h.step(t0 + Duration::from_millis(6600));
        assert_eq!(h.shown(), Some(0.0));
    }

    /// A recovery's skip belongs to its own run: a later loop starts from 0
    /// with nothing skipped, and a skip run with nothing left is the end of
    /// the video (and loops like it).
    pub fn a_recovery_skip_stays_with_its_run() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        for i in 0..4 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0);
        h.step(t0 + Duration::from_millis(300));
        break_gpu(&h.fakes[0]);
        h.send(Message::Failed("device lost".into()));
        h.step(t0 + Duration::from_millis(310));
        // It cannot seek: from the start, skipping to 0.4.
        h.send(Message::End);
        h.step(t0 + Duration::from_millis(320));
        assert_eq!((h.fakes[2].started, h.fakes[2].skip_before), (0.0, Some(0.4)));
        // Everything left was shown already: the end, and a loop.
        h.send(Message::End);
        h.step(t0 + Duration::from_millis(330));
        assert_eq!(h.fakes.len(), 4, "looped");
        assert_eq!((h.fakes[3].started, h.fakes[3].skip_before), (0.0, None), "nothing skipped");
        assert_eq!(h.playback.state(), State::Starting);
        // Not looping: it ends there.
        let mut h = Harness::new();
        h.wanted.looping = false;
        h.step(t0);
        h.send(Message::Frame(frame(0.0)));
        h.step(t0);
        break_gpu(&h.fakes[0]);
        h.send(Message::Failed("device lost".into()));
        h.step(t0 + Duration::from_millis(10));
        h.send(Message::End);
        h.step(t0 + Duration::from_millis(20));
        h.send(Message::End);
        let s = h.step(t0 + Duration::from_millis(30));
        assert_eq!(h.playback.state(), State::Ended);
        assert!(s.error.is_none());
    }

    /// Hidden while a recovery run opens: shown again, the run that opens
    /// carries the same plan (where to go on from, what to skip).
    pub fn a_recovery_hidden_while_it_opens_keeps_its_plan() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        for i in 0..4 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0);
        h.step(t0 + Duration::from_millis(300));
        break_gpu(&h.fakes[0]);
        h.send(Message::Failed("device lost".into()));
        h.step(t0 + Duration::from_millis(310));
        let hide_and_show = |h: &mut Harness, at: u64| {
            h.wanted.visible = false;
            h.step(t0 + Duration::from_millis(at));
            h.wanted.visible = true;
            h.step(t0 + Duration::from_millis(at + 10));
        };
        hide_and_show(&mut h, 320);
        assert_eq!(h.fakes.len(), 3);
        assert_eq!(h.fakes[2].started, 0.4);
        // It cannot seek there: from the start, skipping; hidden again.
        h.send(Message::End);
        h.step(t0 + Duration::from_millis(340));
        assert_eq!(h.fakes[3].skip_before, Some(0.4));
        hide_and_show(&mut h, 350);
        assert_eq!((h.fakes[4].started, h.fakes[4].skip_before), (0.0, Some(0.4)), "the skip is kept");
        h.send(Message::Frame(frame(0.4)));
        h.step(t0 + Duration::from_millis(400));
        assert_eq!(h.shown(), Some(0.4));
        // Once the run gave a frame its plan is done: a loop later skips nothing.
        assert_eq!(h.playback.next_plan.skip_before, None);
    }

    /// A playing decoder that stops giving frames is restarted once without
    /// the GPU, then reported.
    pub fn a_stuck_decoder_is_restarted_once_then_reported() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        for i in 0..5 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0);
        h.step(t0 + Duration::from_millis(400));
        assert_eq!(h.shown(), Some(0.4));
        h.step(t0 + Duration::from_millis(2000));
        assert_eq!(h.fakes.len(), 1, "not yet");
        let s = h.step(t0 + Duration::from_millis(3500));
        assert!(s.error.is_none());
        assert_eq!(h.fakes.len(), 2);
        assert!((h.fakes[1].started - 0.5).abs() < 1e-9 && h.fakes[1].software);
        h.send(Message::Frame(frame(0.5)));
        h.step(t0 + Duration::from_millis(3600));
        assert_eq!(h.shown(), Some(0.5));
        let s = h.step(t0 + Duration::from_millis(7000));
        assert_eq!(s.error.as_deref(), Some("the video stopped decoding"));
        assert_eq!(h.playback.state(), State::Failed);
    }

    /// A file whose GPU decoding failed is not tried on the GPU again, nor
    /// is its next loop's prefetch.
    pub fn a_gpu_failure_is_remembered_for_the_file() {
        let mut h = Harness::new();
        let t0 = Instant::now();
        h.step(t0);
        assert!(!h.fakes[0].software);
        h.fakes[0].shared.gpu_broke.store(true, Ordering::Relaxed);
        for i in 0..20 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0);
        h.step(t0 + Duration::from_millis(1300));
        assert_eq!(h.fakes.len(), 2);
        assert!(h.fakes[1].software, "the prefetch decodes in software");
        h.wanted.seek = Some((0.5, "s".into()));
        h.step(t0 + Duration::from_millis(1400));
        assert!(h.fakes.last().unwrap().software);
    }

    pub fn without_a_duration_the_loop_starts_at_the_end() {
        let mut h = Harness::new();
        h.probe.duration = None;
        let t0 = Instant::now();
        h.step(t0);
        for i in 0..20 {
            h.send(Message::Frame(frame(i as f64 / 10.0)));
        }
        h.step(t0);
        h.step(t0 + Duration::from_millis(1800));
        assert_eq!(h.fakes.len(), 1, "no prefetch without a known end");
        h.send(Message::End);
        h.step(t0 + Duration::from_millis(1900));
        assert_eq!(h.fakes.len(), 2);
    }

    pub fn turning_looping_off_before_the_loop_shows_stays_on_the_last_frame() {
        let mut h = Harness::new();
        h.probe.fps = Some(1.0);
        let t0 = Instant::now();
        h.step(t0);
        h.send(Message::Frame(frame(0.0)));
        h.send(Message::Frame(frame(1.0)));
        h.send(Message::End);
        h.step(t0);
        h.step(t0 + Duration::from_millis(1000));
        assert_eq!(h.shown(), Some(1.0));
        assert_eq!(h.fakes.len(), 2, "the next run decodes ahead");
        h.send(Message::Frame(frame(0.0)));
        h.wanted.looping = false;
        let s = h.step(t0 + Duration::from_millis(2500));
        assert_eq!(h.shown(), Some(1.0));
        assert_eq!(h.playback.state(), State::Ended);
        assert!(!s.animate && h.playback.decoder.borrow().is_none());
        assert_eq!(h.fakes.len(), 2);
    }

    pub fn a_picture_fits_its_box_centered() {
        let bounds = Bounds::new(gpui::point(gpui::px(10.), gpui::px(20.)), gpui::size(gpui::px(100.), gpui::px(400.)));
        let picture = fit(bounds, (16.0, 9.0));
        assert_eq!(picture.size, gpui::size(gpui::px(100.), gpui::px(56.25)));
        assert_eq!(picture.origin, gpui::point(gpui::px(10.), gpui::px(20. + (400. - 56.25) / 2.)));
    }

    /// A file that never opens (a named pipe with no writer, a stalled drive)
    /// fails after the startup deadline, in probing or before a first frame,
    /// and frees its slot.
    #[cfg(target_os = "linux")]
    pub fn a_file_that_never_opens_times_out() {
        let dir = TempDir::new();
        let stuck = script(dir.path(), "stuck", "exec sleep 30");
        // Closes its output at once and stays: no frame ever comes.
        let silent = script(dir.path(), "silent", "exec 1>&-\nexec sleep 30");
        for (probing, ffmpeg) in [(true, &stuck), (false, &stuck), (false, &silent)] {
            let tools = Tools { ffprobe: stuck.clone(), ffmpeg: ffmpeg.clone(), startup: Duration::from_millis(300) };
            let (wake, _woken) = async_channel::bounded(1);
            let request = || DecodeRequest {
                path: "/x.fifo".into(),
                probe: (!probing).then(|| probe(CLIP)),
                start: 0.0,
                area: (64, 36),
                software: true,
                skip_before: None,
                tail: false,
            };
            let started = Instant::now();
            let decoder = spawn_waiting(&tools, request, wake);
            let message = decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message");
            let Message::Failed(message) = message else { panic!("probing={probing}: not a failure") };
            assert_eq!(message, "timed out opening /x.fifo");
            assert!(started.elapsed() < Duration::from_secs(3), "{:?}", started.elapsed());
            let shared = decoder.shared.clone();
            wait_for("the slot to be released", || shared.released.load(Ordering::Acquire));
        }
    }

    /// A failing child whose own child keeps stderr open: the failure and the
    /// slot do not wait for that.
    #[cfg(target_os = "linux")]
    pub fn a_failure_does_not_wait_for_stderr_to_close() {
        let dir = TempDir::new();
        let ffprobe = script(dir.path(), "ffprobe", "echo 'not a video' >&2\n(sleep 3 >/dev/null) &\nexit 1");
        let tools = Tools { ffprobe, ffmpeg: "unused".into(), startup: STARTUP };
        let (wake, _woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: None, start: 0.0, area: (64, 36), software: true, skip_before: None, tail: false };
        let started = Instant::now();
        let decoder = spawn_waiting(&tools, request, wake);
        let message = decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message");
        assert!(matches!(&message, Message::Failed(m) if m == "not a video"));
        let shared = decoder.shared.clone();
        wait_for("the slot to be released", || shared.released.load(Ordering::Acquire));
        assert!(started.elapsed() < Duration::from_secs(2), "{:?}", started.elapsed());
        // Nothing reads a pipe that something else holds open.
        let readers = std::fs::read_dir("/proc/self/task")
            .unwrap()
            .filter_map(|task| std::fs::read_to_string(task.ok()?.path().join("comm")).ok())
            .filter(|name| name.trim() == "video-stderr")
            .count();
        assert_eq!(readers, 0);
    }

    /// ffprobe's answer is read once it exits, even while something it
    /// started keeps its output open: no thread reads a pipe.
    #[cfg(target_os = "linux")]
    pub fn a_probe_does_not_wait_for_its_output_to_close() {
        let dir = TempDir::new();
        let ffprobe = script(dir.path(), "ffprobe", &format!("echo '{}'\n(sleep 3) &\nexit 0", CLIP.replace('\n', " ")));
        let ffmpeg = script(dir.path(), "ffmpeg", &format!("head -c {} /dev/zero", 64 * 36 * 4));
        let tools = Tools { ffprobe, ffmpeg, startup: STARTUP };
        let (wake, _woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: None, start: 0.0, area: (64, 36), software: true, skip_before: None, tail: false };
        let started = Instant::now();
        let decoder = spawn_waiting(&tools, request, wake);
        let message = decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message");
        assert!(matches!(message, Message::Frame(_)), "probed and decoded");
        assert!(started.elapsed() < Duration::from_secs(2), "{:?}", started.elapsed());
        assert_eq!(decoder.shared.probe.lock().unwrap().as_ref().map(|p| p.width), Some(1280));
        let readers = std::fs::read_dir("/proc/self/task")
            .unwrap()
            .filter_map(|task| std::fs::read_to_string(task.ok()?.path().join("comm")).ok())
            .filter(|name| name.trim() == "video-probe")
            .count();
        assert_eq!(readers, 0);
    }

    /// Cancelled children are reaped by one shared thread, not one each, and
    /// every one of them is reaped: none is left a zombie.
    #[cfg(target_os = "linux")]
    pub fn one_reaper_reaps_every_cancelled_child() {
        let dir = TempDir::new();
        let pids = dir.path().join("pids");
        let ffprobe = script(dir.path(), "ffprobe", &format!("echo $$ >> {}\nexec sleep 30", pids.display()));
        let tools = Tools { ffprobe, ffmpeg: "unused".into(), startup: STARTUP };
        let mut released = Vec::new();
        for started in 1..=8 {
            let (wake, _woken) = async_channel::bounded(1);
            let request = || DecodeRequest { path: "/x.mp4".into(), probe: None, start: 0.0, area: (64, 36), software: true, skip_before: None, tail: false };
            let decoder = spawn_waiting(&tools, request, wake);
            // Cancel only once this child has said who it is.
            wait_for("the child's pid", || {
                std::fs::read_to_string(&pids).is_ok_and(|s| s.lines().count() == started && s.ends_with('\n'))
            });
            released.push(decoder.shared.clone());
        }
        for shared in &released {
            wait_for("the slot to be released", || shared.released.load(Ordering::Acquire));
        }
        let reapers = std::fs::read_dir("/proc/self/task")
            .unwrap()
            .filter_map(|task| std::fs::read_to_string(task.ok()?.path().join("comm")).ok())
            .filter(|name| name.trim() == "video-reap")
            .count();
        assert!(reapers <= 1, "{reapers} reaper threads");
        let pids = std::fs::read_to_string(&pids).unwrap();
        assert_eq!(pids.lines().count(), 8);
        for pid in pids.lines() {
            wait_for("every child to be reaped", || !alive(pid));
        }
    }

    #[cfg(unix)]
    pub fn the_reaper_drops_a_child_only_once_it_is_gone() {
        use std::os::unix::process::ExitStatusExt;
        assert!(gone(Ok(Some(std::process::ExitStatus::from_raw(0)))));
        assert!(!gone(Ok(None)));
        assert!(!gone(Err(std::io::Error::from(std::io::ErrorKind::Interrupted))), "retried");
        assert!(gone(Err(std::io::Error::from_raw_os_error(libc::ECHILD))), "nothing left to reap");
    }

    /// A child's diagnostics stay bounded: one that writes on and on is
    /// stopped at the limit and fails. The last line is read where it was
    /// written, whatever was read before.
    #[cfg(target_os = "linux")]
    pub fn output_files_are_bounded_and_read_in_place() {
        let capture = Capture::new().unwrap();
        let status = prepare_child(&mut Command::new("sh"), MAX_OUTPUT_BYTES)
            .args(["-c", "exec head -c 8388608 /dev/zero >&2"])
            .stdout(Stdio::null())
            .stderr(capture.stdio())
            .status()
            .unwrap();
        use std::os::unix::process::ExitStatusExt;
        // A failed write, not a signal: no crash, no core dump.
        assert!(!status.success() && status.signal().is_none(), "{status:?}");
        // The limit in effect: ours, or a lower one this process inherited.
        let mut inherited = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: one valid rlimit to fill.
        assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, &mut inherited) }, 0);
        let effective = |cap: u64| (inherited.rlim_cur as u64).min(cap);
        assert_eq!(capture.len(), effective(MAX_OUTPUT_BYTES + 1), "one byte past the cap shows the overflow");
        if capture.len() > MAX_OUTPUT_BYTES {
            assert!(capture.all(MAX_OUTPUT_BYTES).is_err(), "refused, not cut short");
        }

        // An inherited lower limit stays: limits are only lowered.
        let capture = Capture::new().unwrap();
        let mut command = Command::new("sh");
        {
            use std::os::unix::process::CommandExt;
            // SAFETY: only setrlimit between fork and exec.
            unsafe {
                command.pre_exec(|| {
                    let limit = libc::rlimit { rlim_cur: 512 * 1024, rlim_max: 512 * 1024 };
                    libc::setrlimit(libc::RLIMIT_FSIZE, &limit);
                    Ok(())
                });
            }
        }
        let status = prepare_child(&mut command, MAX_OUTPUT_BYTES)
            .args(["-c", "exec head -c 600000 /dev/zero >&2"])
            .stdout(Stdio::null())
            .stderr(capture.stdio())
            .status()
            .unwrap();
        assert!(!status.success() && status.signal().is_none(), "{status:?}");
        assert_eq!(capture.len(), effective(512 * 1024));

        let capture = Capture::new().unwrap();
        let mut child = Command::new("sh")
            .args(["-c", "head -c 100000 /dev/zero | tr '\\0' x >&2; echo >&2; read _; echo actual-final-error >&2"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(capture.stdio())
            .spawn()
            .unwrap();
        wait_for("the diagnostics", || capture.len() >= 100001);
        // Reading while the child still writes must not move where it writes.
        let _ = capture.last_error(String::new());
        let _ = capture.all(MAX_OUTPUT_BYTES);
        drop(child.stdin.take());
        child.wait().unwrap();
        assert_eq!(capture.last_error(String::new()), "actual-final-error");
    }

    /// The NVIDIA driver, inside ffmpeg, keeps compiled programs in files of
    /// several megabytes: refused those, every GPU start takes seconds. Only
    /// the GPU attempt may write them.
    #[cfg(target_os = "linux")]
    pub fn only_a_gpu_attempt_may_write_the_drivers_cache() {
        const CACHE_BYTES: u64 = 8 * 1024 * 1024;
        let mut inherited = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: one valid rlimit to fill.
        assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, &mut inherited) }, 0);
        if (inherited.rlim_cur as u64) < CACHE_BYTES {
            eprintln!("skipped: this process may not write {CACHE_BYTES} bytes itself");
            return;
        }
        let _serial = GPU_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
        CUDA_OFF.store(false, Ordering::Relaxed);
        *GPU_COOLDOWN.lock().unwrap() = None;
        let dir = TempDir::new();
        let cache = dir.path().join("cache");
        let ffmpeg = script(
            dir.path(),
            "ffmpeg",
            &format!("head -c {CACHE_BYTES} /dev/zero >'{}' || exit 1\nexec head -c {} /dev/zero", cache.display(), 64 * 36 * 4),
        );
        let first = |software: bool| {
            let tools = Tools { ffprobe: "unused".into(), ffmpeg: ffmpeg.clone(), startup: STARTUP };
            let (wake, _woken) = async_channel::bounded(1);
            let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software, skip_before: None, tail: false };
            let decoder = spawn_waiting(&tools, request, wake);
            let message = decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message");
            (matches!(message, Message::Frame(_)), decoder.shared.gpu_broke.load(Ordering::Relaxed))
        };
        assert_eq!(first(false), (true, false), "the GPU attempt writes its cache and shows a frame");
        assert_eq!(std::fs::metadata(&cache).unwrap().len(), CACHE_BYTES);
        assert_eq!(first(true), (false, false), "without the GPU the small limit stays");
    }

    /// Something ffmpeg started keeps the frame pipe open after ffmpeg is
    /// gone: the reader stops with its supervisor anyway.
    #[cfg(target_os = "linux")]
    pub fn the_frame_reader_stops_with_its_supervisor() {
        let dir = TempDir::new();
        let ffmpeg = script(dir.path(), "ffmpeg", "(sleep 5) &\nexec sleep 30");
        let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup: STARTUP };
        let (wake, _woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software: true, skip_before: None, tail: false };
        let decoder = spawn_waiting(&tools, request, wake);
        std::thread::sleep(Duration::from_millis(100));
        // Cancel, keeping the receiver: it disconnects once the reader is gone.
        decoder.control.send(Control::Cancel).unwrap();
        wait_for("the slot to be released", || decoder.shared.released.load(Ordering::Acquire));
        let started = Instant::now();
        assert!(
            matches!(decoder.frames.recv_timeout(Duration::from_secs(2)), Err(mpsc::RecvTimeoutError::Disconnected)),
            "the reader still holds the queue"
        );
        assert!(started.elapsed() < Duration::from_secs(1), "{:?}", started.elapsed());
    }

    /// ffmpeg is done, but something it started keeps the frame pipe open:
    /// the run still ends (frames, then the end) and frees its slot.
    #[cfg(target_os = "linux")]
    pub fn a_finished_decoder_ends_while_its_pipe_is_held() {
        let dir = TempDir::new();
        let ffmpeg = script(dir.path(), "ffmpeg", &format!("head -c {} /dev/zero\n(sleep 5) &\nexit 0", 64 * 36 * 4 * 2));
        let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup: STARTUP };
        let (wake, _woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software: true, skip_before: None, tail: false };
        let started = Instant::now();
        let decoder = spawn_waiting(&tools, request, wake);
        let mut frames = 0;
        loop {
            match decoder.frames.recv_timeout(Duration::from_secs(4)).expect("the end before the pipe closes") {
                Message::Frame(_) => frames += 1,
                Message::End => break,
                Message::Failed(message) => panic!("{message}"),
            }
        }
        assert_eq!(frames, 2);
        wait_for("the slot to be released", || decoder.shared.released.load(Ordering::Acquire));
        assert!(started.elapsed() < Duration::from_secs(2), "{:?}", started.elapsed());
    }

    /// The GPU chain: NVDEC decoding, resizing on the GPU in halving steps,
    /// one thread each; everything else as in the ordinary chain.
    pub fn the_gpu_chain_resizes_on_the_gpu() {
        let mut p = probe(CLIP);
        p.width = 3840;
        p.height = 2160;
        assert_eq!(gpu_scale(&p, (1280, 720), "nv12"), "scale_cuda=1920:1080:format=nv12,scale_cuda=1280:720:format=nv12");
        assert_eq!(gpu_scale(&p, (640, 360), "nv12"), "scale_cuda=1920:1080:format=nv12,scale_cuda=960:540:format=nv12,scale_cuda=640:360:format=nv12");
        assert_eq!(gpu_scale(&probe(CLIP), (1280, 720), "nv12"), "scale_cuda=1280:720:format=nv12");
        assert_eq!(gpu_scale(&probe(CLIP), (640, 360), "nv12"), "scale_cuda=640:360:format=nv12");

        let mut anamorphic = probe(CLIP);
        (anamorphic.width, anamorphic.height, anamorphic.sar) = (1440, 1080, (4, 3));
        let scale = |area| gpu_scale(&anamorphic, anamorphic.output_size(area).unwrap(), "nv12");
        assert_eq!(scale((1920, 1080)), "scale_cuda=1920:1080:format=nv12");
        assert_eq!(scale((1440, 810)), "scale_cuda=1440:810:format=nv12:interp_algo=nearest");

        let mut wide = probe(CLIP);
        (wide.width, wide.height) = (3416, 828);
        assert_eq!(gpu_scale(&wide, (420, 102), "nv12"), "scale_cuda=1708:414:format=nv12,scale_cuda=854:206:format=nv12,scale_cuda=420:102:format=nv12");
        assert_eq!(gpu_scale(&wide, (1708, 412), "nv12"), "scale_cuda=1708:412:format=nv12");
        assert_eq!(gpu_scale(&wide, (3416, 828), "nv12"), "scale_cuda=3416:828:format=nv12");
        assert_eq!(gpu_scale(&wide, (3414, 828), "nv12"), "scale_cuda=3414:828:format=nv12:interp_algo=nearest");
        wide.quarter_turn = true;
        assert_eq!(gpu_scale(&wide, (826, 3416), "yuv444p"), "scale_cuda=3416:826:format=yuv444p:interp_algo=nearest");

        let args: Vec<String> = ffmpeg_args(Path::new("/v/a.mp4"), &p, 1.5, (1280, 720), 60.0, Decode::Gpu)
            .into_iter()
            .map(|a| a.into_string().unwrap())
            .collect();
        let at = |s: &str| args.iter().position(|a| a == s).unwrap();
        for (flag, value) in [("-threads", "1"), ("-hwaccel", "cuda"), ("-hwaccel_output_format", "cuda"), ("-ss", "1.500000")] {
            assert_eq!(args[at(flag) + 1], value);
            assert!(at(flag) < at("-i"), "{flag} is an input option");
        }
        assert!(at("-xerror") < at("-i") && args[at("-protocol_whitelist") + 1] == "file");
        assert_eq!(args[at("-vf") + 1], "scale_cuda=1920:1080:format=nv12,scale_cuda=1280:720:format=nv12,hwdownload,format=nv12,scale=flags=fast_bilinear,setsar=1,format=bgra");
        assert_eq!(args[at("-filter_threads") + 1], "1");
        assert_eq!(args[at("-map") + 1], "0:0");
        assert!(args.windows(2).any(|w| w == ["-fps_mode", "cfr"]) && args.windows(2).any(|w| w == ["-r", "60"]));
    }

    /// Serializes the checks that touch [`CUDA_OFF`] or run real decoders.
    static GPU_CHECKS: Mutex<()> = Mutex::new(());

    /// The GPU attempt fails (or hangs) before its first frame: the ordinary
    /// chain takes over unseen. A failure naming CUDA turns the GPU off for
    /// the process; another only for the file. Both failing is one error.
    #[cfg(target_os = "linux")]
    pub fn a_failed_gpu_attempt_falls_back_unseen() {
        let _serial = GPU_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDir::new();
        let frame_bytes = 64 * 36 * 4;
        let ffmpeg = |name: &str, on_gpu: &str| {
            script(dir.path(), name, &format!(
                "case \"$*\" in *\"-hwaccel cuda\"*) {on_gpu} ;; esac\nhead -c {} /dev/zero",
                frame_bytes * 2
            ))
        };
        let run = |ffmpeg: OsString, startup: Duration| {
            let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup };
            let (wake, _woken) = async_channel::bounded(1);
            let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software: false, skip_before: None, tail: false };
            let decoder = spawn_waiting(&tools, request, wake);
            let mut messages = Vec::new();
            loop {
                match decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message") {
                    Message::Frame(_) => messages.push("frame".to_owned()),
                    Message::End => return (messages, None, decoder.shared.gpu_broke.load(Ordering::Relaxed)),
                    Message::Failed(e) => return (messages, Some(e), decoder.shared.gpu_broke.load(Ordering::Relaxed)),
                }
            }
        };
        CUDA_OFF.store(false, Ordering::Relaxed);
        // An unsupported codec: the file falls back, the GPU stays on.
        let (frames, error, failed) = run(ffmpeg("codec", "echo 'Impossible to convert between the formats' >&2; exit 1"), STARTUP);
        assert_eq!((frames.len(), error, failed), (2, None, true));
        assert!(!CUDA_OFF.load(Ordering::Relaxed));
        // Out of GPU memory before the first frame: this run without it (its
        // playback stays off the GPU), the GPU cools down, CUDA stays on.
        let (frames, error, failed) = run(ffmpeg("oom", "echo 'CUDA_ERROR_OUT_OF_MEMORY: out of memory' >&2; exit 1"), STARTUP);
        assert_eq!((frames.len(), error, failed), (2, None, true));
        assert!(!CUDA_OFF.load(Ordering::Relaxed) && gpu_cooling());
        *GPU_COOLDOWN.lock().unwrap() = None;
        // A size NVDEC refuses: this file only.
        let (frames, error, failed) = run(
            ffmpeg("small", "echo 'Video width 128 not within range from 144 to 8192' >&2; echo 'Failed setup for format cuda: hwaccel initialisation returned error.' >&2; exit 1"),
            STARTUP,
        );
        assert_eq!((frames.len(), error, failed), (2, None, true));
        assert!(!CUDA_OFF.load(Ordering::Relaxed) && !gpu_cooling());
        // The run after a GPU failure decodes in software: `auto` could pick
        // the GPU again.
        let argv = dir.path().join("argv");
        let recorder = script(dir.path(), "fallback", &format!(
            "case \"$*\" in *\"-hwaccel cuda\"*) exit 1 ;; esac\necho \"$*\" >> {}\nhead -c {} /dev/zero",
            argv.display(),
            frame_bytes * 2
        ));
        run(recorder, STARTUP);
        assert!(std::fs::read_to_string(&argv).unwrap().contains("-hwaccel none"));
        // A hang on the GPU: the ordinary chain after the deadline.
        let (frames, error, _) = run(ffmpeg("hang", "exec sleep 30"), Duration::from_millis(300));
        assert_eq!((frames.len(), error), (2, None));
        // No CUDA at all: off for the process.
        let (frames, error, _) = run(ffmpeg("nocuda", "echo 'Cannot load libcuda.so.1' >&2; exit 1"), STARTUP);
        assert_eq!((frames.len(), error), (2, None));
        assert!(CUDA_OFF.load(Ordering::Relaxed));
        CUDA_OFF.store(false, Ordering::Relaxed);
        // The GPU fails after its first frame: the error goes up (the playback
        // goes on the ordinary way), marked as the GPU's, off for good.
        let midway = script(dir.path(), "midway", &format!(
            "case \"$*\" in *\"-hwaccel cuda\"*) head -c {frame_bytes} /dev/zero; echo 'CUDA_ERROR_OUT_OF_MEMORY' >&2; exit 1 ;; esac\nhead -c {frame_bytes} /dev/zero"
        ));
        let (frames, error, failed) = run(midway, STARTUP);
        // Out of GPU memory: a pause for the GPU, not a verdict on CUDA.
        assert_eq!((frames.len(), error.is_some(), failed), (1, true, true));
        assert!(!CUDA_OFF.load(Ordering::Relaxed) && gpu_cooling());
        *GPU_COOLDOWN.lock().unwrap() = None;
        // Both chains fail: one error, the ordinary chain's.
        let both = script(dir.path(), "both", "case \"$*\" in *\"-hwaccel cuda\"*) echo gpu-error >&2 ;; *) echo cpu-error >&2 ;; esac\nexit 1");
        let (frames, error, _) = run(both, STARTUP);
        assert_eq!((frames.len(), error.as_deref()), (0, Some("cpu-error")));
        // A picture the GPU chain cannot show never tries the GPU.
        let args = dir.path().join("args");
        let recorder = script(dir.path(), "recorder", &format!("echo \"$*\" >> {}\nhead -c {} /dev/zero", args.display(), frame_bytes));
        let mut turned = probe(CLIP);
        turned.gpu = None;
        let tools = Tools { ffprobe: "unused".into(), ffmpeg: recorder, startup: STARTUP };
        let (wake, _woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(turned.clone()), start: 0.0, area: (64, 36), software: false, skip_before: None, tail: false };
        let decoder = spawn_waiting(&tools, request, wake);
        assert!(matches!(decoder.frames.recv_timeout(Duration::from_secs(5)), Ok(Message::Frame(_))));
        let recorded = std::fs::read_to_string(&args).unwrap();
        assert_eq!(recorded.lines().count(), 1);
        assert!(!recorded.contains("cuda"), "{recorded}");
        CUDA_OFF.store(false, Ordering::Relaxed);
    }

    /// Real ffmpeg, when installed: turned, flipped and 4:4:4 pictures come
    /// out of the GPU chain as out of the ordinary one (or fall back where
    /// the GPU cannot decode them: H.264 4:4:4 on NVDEC); 4:2:2 goes the
    /// ordinary way.
    #[cfg(unix)]
    pub fn real_files_play_through_the_gpu_chain() {
        let _serial = GPU_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
        if Command::new("ffmpeg").arg("-version").stdout(Stdio::null()).status().is_err() {
            eprintln!("skipped: no ffmpeg");
            return;
        }
        let dir = TempDir::new();
        let make = |name: &str, args: &[&str]| {
            let path = dir.path().join(name);
            assert!(Command::new("ffmpeg").args(["-nostdin", "-v", "error"]).args(args).arg(&path).status().unwrap().success(), "{name}");
            path
        };
        let source = ["-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30", "-t", "1"];
        let clip = make("plain.mp4", &[&source[..], &["-c:v", "libx264", "-pix_fmt", "yuv420p"]].concat());
        let clip_arg = clip.to_str().unwrap();
        let turn = |name: &str, how: &[&str]| make(name, &[how, &["-i", clip_arg, "-c", "copy"]].concat());
        let turned = turn("turned90.mp4", &["-display_rotation:v:0", "90"]);
        let turned270 = turn("turned270.mp4", &["-display_rotation:v:0", "270"]);
        let flipped = turn("vflip.mp4", &["-display_vflip:v:0"]);
        let mirrored = turn("hflip.mp4", &["-display_hflip:v:0"]);
        let hevc444 = make("hevc444.mkv", &[&source[..], &["-c:v", "libx265", "-pix_fmt", "yuv444p", "-x265-params", "log-level=error"]].concat());
        let h264_444 = make("h264-444.mkv", &[&source[..], &["-c:v", "libx264", "-pix_fmt", "yuv444p"]].concat());
        let c422 = make("c422.mkv", &[&source[..], &["-c:v", "libx264", "-pix_fmt", "yuv422p"]].concat());
        let chain = |path: &PathBuf| {
            let out = Command::new("ffprobe").args(ffprobe_args(path)).output().unwrap();
            parse_probe(&out.stdout).unwrap().gpu
        };
        assert_eq!(chain(&turned).unwrap().transform, "transpose=cclock");
        assert_eq!(chain(&turned270).unwrap().transform, "transpose=clock");
        assert_eq!(chain(&flipped).unwrap().transform, "vflip");
        assert_eq!(chain(&mirrored).unwrap().transform, "hflip");
        assert_eq!(chain(&hevc444).unwrap().format, "yuv444p");
        assert_eq!(chain(&clip).unwrap().format, "nv12");
        assert_eq!(chain(&c422), None, "4:2:2: the ordinary chain");
        let decode = |path: &PathBuf, gpu: bool| {
            let (wake, _woken) = async_channel::bounded(1);
            let request = || DecodeRequest { path: path.to_path_buf(), probe: None, start: 0.0, area: (320, 320), software: !gpu, skip_before: None, tail: false };
            let decoder = spawn_waiting(&Tools::default(), request, wake);
            let mut frames = Vec::new();
            loop {
                match decoder.frames.recv_timeout(Duration::from_secs(30)).expect("a message") {
                    Message::Frame(frame) => frames.push(frame),
                    Message::End => break,
                    Message::Failed(e) => panic!("{}: {e}", path.display()),
                }
            }
            (frames, decoder.shared.clone())
        };
        // Whether this machine decodes on the GPU at all: what is asserted of
        // the GPU below holds only there. Falling back holds everywhere.
        let mut cuda_works = false;
        for path in [&clip, &turned, &turned270, &flipped, &mirrored, &hevc444, &h264_444, &c422] {
            // Whether this clip tries CUDA at all: an earlier clip may have
            // cooled the GPU down (out of memory) or found no CUDA.
            let gpu_ready = cuda_works && !gpu_cooling() && !CUDA_OFF.load(Ordering::Relaxed);
            let (gpu, shared) = decode(path, true);
            if path == &clip {
                cuda_works = shared.on_gpu.load(Ordering::Relaxed) && !shared.gpu_broke.load(Ordering::Relaxed);
            }
            let (ordinary, _) = decode(path, false);
            assert_eq!(gpu.len(), 30, "{}", path.display());
            let size = gpu[0].image.size(0);
            let expected = if path == &turned || path == &turned270 { (180, 320) } else { (320, 180) };
            assert_eq!((size.width.0, size.height.0), (expected.0 as i32, expected.1 as i32), "{}", path.display());
            // The same picture: a wrong turn or flip would differ by far more
            // than the GPU's resize does.
            let (a, b) = (gpu[0].image.as_bytes(0).unwrap(), ordinary[0].image.as_bytes(0).unwrap());
            let mse = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len() as f64;
            let psnr = 10.0 * (255.0f64.powi(2) / mse.max(1e-9)).log10();
            assert!(psnr > 25.0, "{}: {psnr:.1} dB from the ordinary chain", path.display());
            if path == &h264_444 && gpu_ready {
                // NVDEC lacks H.264 4:4:4: this file goes without, nothing else.
                assert!(shared.gpu_broke.load(Ordering::Relaxed));

                assert!(!CUDA_OFF.load(Ordering::Relaxed));
            }
            eprintln!("{}: {psnr:.1} dB, gpu attempt failed: {}", path.display(), shared.gpu_broke.load(Ordering::Relaxed));
        }
        *GPU_COOLDOWN.lock().unwrap() = None;
    }

    /// 4:2:0 and 4:4:4 go to the GPU (in NV12 and in 4:4:4), turns and flips
    /// included; 4:2:2, unknown chroma and odd turns go the ordinary way.
    pub fn the_gpu_chain_follows_the_chroma_and_the_display_matrix() {
        let with = |extra: &str| {
            probe(&format!(r#"{{"streams":[{{"index":0,"codec_type":"video","width":320,"height":240{extra}}}],"format":{{}}}}"#)).gpu
        };
        let matrix = |rows: [[i64; 3]; 3]| {
            let text: String = rows.iter().enumerate().map(|(i, r)| format!("\\n0000000{i}: {:>12} {:>12} {:>12}", r[0], r[1], r[2])).collect();
            format!(r#","pix_fmt":"yuv420p","side_data_list":[{{"side_data_type":"Display Matrix","displaymatrix":"{text}\n","rotation":0}}]"#)
        };
        let transform = |rows| with(&matrix(rows)).map(|chain| chain.transform);
        const ONE: i64 = 65536;
        const W: i64 = 1 << 30;
        assert_eq!(with(r#","pix_fmt":"yuv420p""#).map(|c| (c.format, c.convert)), Some(("nv12", "fast_bilinear")));
        assert_eq!(with(r#","pix_fmt":"yuv420p10le""#).map(|c| c.format), Some("nv12"));
        assert_eq!(with(r#","pix_fmt":"yuvj420p""#).map(|c| c.format), Some("nv12"));
        assert_eq!(with(r#","pix_fmt":"yuv444p""#).map(|c| (c.format, c.convert)), Some(("yuv444p", "fast_bilinear+full_chroma_int")));
        assert_eq!(with(r#","pix_fmt":"yuv444p10le""#).map(|c| c.format), Some("yuv444p"));
        assert_eq!(with(r#","pix_fmt":"yuvj444p""#).map(|c| c.format), Some("yuv444p"));
        assert_eq!(with(r#","pix_fmt":"yuv422p10le""#), None, "4:2:2");
        assert_eq!(with(""), None, "unknown chroma");
        assert_eq!(transform([[ONE, 0, 0], [0, ONE, 0], [0, 0, W]]), Some(""));
        assert_eq!(transform([[ONE, 0, 0], [0, -ONE, 0], [0, 0, W]]), Some("vflip"));
        assert_eq!(transform([[-ONE, 0, 0], [0, ONE, 0], [0, 0, W]]), Some("hflip"));
        assert_eq!(transform([[-ONE, 0, 0], [0, -ONE, 0], [0, 0, W]]), Some("hflip,vflip"));
        assert_eq!(transform([[0, -ONE, 0], [ONE, 0, 0], [0, 0, W]]), Some("transpose=cclock"), "90");
        assert_eq!(transform([[0, ONE, 0], [-ONE, 0, 0], [0, 0, W]]), Some("transpose=clock"), "270");
        assert_eq!(transform([[0, -ONE, 0], [-ONE, 0, 0], [0, 0, W]]), Some("transpose=clock_flip"));
        assert_eq!(transform([[0, ONE, 0], [ONE, 0, 0], [0, 0, W]]), Some("transpose=cclock_flip"));
        assert_eq!(transform([[46341, -46341, 0], [46341, 46341, 0], [0, 0, W]]), None, "45 degrees");
        assert_eq!(with(r#","pix_fmt":"yuv420p","tags":{"rotate":"90"}"#), None, "a turn without a matrix");
        // A quarter turn resizes to the turned size, then turns.
        let mut p = probe(CLIP);
        p.quarter_turn = true;
        assert_eq!(gpu_scale(&p, (360, 640), "nv12"), "scale_cuda=640:360:format=nv12");
        p.quarter_turn = false;
        p.gpu = Some(GpuChain { format: "yuv444p", convert: "fast_bilinear+full_chroma_int", transform: "transpose=clock" });
        let args: Vec<String> = ffmpeg_args(Path::new("/v/a.mp4"), &p, 0.0, (640, 360), 60.0, Decode::Gpu)
            .into_iter()
            .map(|a| a.into_string().unwrap())
            .collect();
        assert!(args.iter().position(|a| a == "-noautorotate").unwrap() < args.iter().position(|a| a == "-i").unwrap());
        assert!(args.contains(&"scale_cuda=640:360:format=yuv444p,hwdownload,format=yuv444p,scale=flags=fast_bilinear+full_chroma_int,setsar=1,format=bgra,transpose=clock".to_owned()));
    }

    pub fn gpu_failures_are_told_apart() {
        // A definite cause wins over the generic line that follows it.
        assert_eq!(gpu_failure("Cannot load libcuda.so.1\nDevice creation failed: -1"), GpuFailure::NoCuda);
        assert_eq!(
            gpu_failure("cu->cuInit(0) failed -> CUDA_ERROR_NO_DEVICE: no CUDA-capable device is detected\nDevice creation failed: -542398533."),
            GpuFailure::NoCuda
        );
        assert_eq!(gpu_failure("Device creation failed: -12"), GpuFailure::Busy);
        assert_eq!(gpu_failure("Cannot load libcuda.so.1"), GpuFailure::NoCuda);
        assert_eq!(gpu_failure("cuInit(0) failed -> CUDA_ERROR_NO_DEVICE: no CUDA-capable device is detected"), GpuFailure::NoCuda);
        assert_eq!(gpu_failure("Unrecognized hwaccel: cuda."), GpuFailure::NoCuda);
        assert_eq!(gpu_failure("CUDA_ERROR_OUT_OF_MEMORY: out of memory"), GpuFailure::Busy);
        assert_eq!(gpu_failure("Decoding error: Cannot allocate memory"), GpuFailure::Busy);
        assert_eq!(gpu_failure("Video width 128 not within range from 144 to 8192\nFailed setup for format cuda"), GpuFailure::File);
        assert_eq!(gpu_failure("Impossible to convert between the formats"), GpuFailure::File);
        let args: Vec<String> = ffmpeg_args(Path::new("/v/a.mp4"), &probe(CLIP), 0.0, (64, 36), 60.0, Decode::Software)
            .into_iter()
            .map(|a| a.into_string().unwrap())
            .collect();
        assert!(args.windows(2).any(|w| w == ["-hwaccel", "none"]));
    }

    /// The GPU attempt's first frame comes just as its deadline passes:
    /// either that attempt goes on, or the next one, never both.
    #[cfg(target_os = "linux")]
    pub fn a_timed_out_attempt_leaves_no_frame() {
        let _serial = GPU_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDir::new();
        let frame_bytes = 64 * 36 * 4;
        // On the GPU the first frame comes late, right around the deadline.
        let ffmpeg = script(dir.path(), "late", &format!(
            "case \"$*\" in *\"-hwaccel cuda\"*) sleep 0.3 ;; esac\nhead -c {} /dev/zero",
            frame_bytes * 2
        ));
        for startup in [250, 300, 350] {
            let tools = Tools { ffprobe: "unused".into(), ffmpeg: ffmpeg.clone(), startup: Duration::from_millis(startup) };
            let (wake, _woken) = async_channel::bounded(1);
            let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software: false, skip_before: None, tail: false };
            let decoder = spawn_waiting(&tools, request, wake);
            let mut times = Vec::new();
            loop {
                match decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message") {
                    Message::Frame(frame) => times.push(frame.pts),
                    Message::End => break,
                    Message::Failed(e) => panic!("{e}"),
                }
            }
            assert_eq!(times, [0.0, 1.0 / 60.0], "startup {startup} ms");
            *GPU_COOLDOWN.lock().unwrap() = None;
        }
    }

    /// A decoder dies with the thread that started it (and so with Herdr);
    /// a run's decoder lives as long as its run.
    #[cfg(target_os = "linux")]
    pub fn decoders_die_with_their_owner_and_not_before() {
        let pid = std::thread::spawn(|| {
            let child = prepare_child(&mut Command::new("sleep"), MAX_OUTPUT_BYTES).arg("30").spawn().unwrap();
            child.id()
        })
        .join()
        .unwrap();
        let state = |pid: u32| std::fs::read_to_string(format!("/proc/{pid}/stat")).ok().and_then(|stat| stat.rsplit(')').next()?.split_whitespace().next().map(str::to_owned));
        wait_for("the child to die with its owner", || state(pid).is_none_or(|state| state == "Z"));
        // SAFETY: reaps our own child.
        unsafe { libc::waitpid(pid as libc::pid_t, std::ptr::null_mut(), 0) };

        let dir = TempDir::new();
        let frame_bytes = 64 * 36 * 4;
        let ffmpeg = script(dir.path(), "slow", &format!("for i in 1 2 3 4 5; do head -c {frame_bytes} /dev/zero; sleep 0.2; done"));
        let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup: STARTUP };
        let (wake, _woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software: true, skip_before: None, tail: false };
        let decoder = spawn_waiting(&tools, request, wake);
        let mut frames = 0;
        loop {
            match decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message") {
                Message::Frame(_) => frames += 1,
                Message::End => break,
                Message::Failed(e) => panic!("{e}"),
            }
        }
        assert_eq!(frames, 5, "the whole run, over a second");
    }

    /// A turn that is not exact (89.9 degrees) goes the ordinary way, sized as
    /// ffmpeg turns it there; frames with an orientation of their own (an SEI)
    /// go the ordinary way too. Every chain is told the size to emit.
    pub fn the_turn_is_decided_once() {
        // 89.9 degrees: ffmpeg rounds it to a quarter turn.
        let (quarter, transform) = display_transform(&[114, -65536, 0, 65536, 114, 0, 0, 0, 1 << 30]);
        assert!(quarter && transform.is_none());
        assert_eq!(display_transform(&[0, -65536, 0, 65536, 0, 0, 0, 0, 1 << 30]), (true, Some("transpose=cclock")));
        let rows = |m: [i64; 9]| {
            m.chunks(3).enumerate().map(|(i, r)| format!("\\n0000000{i}: {:>12} {:>12} {:>12}", r[0], r[1], r[2])).collect::<String>()
        };
        let turned = rows([0, -65536, 0, 65536, 0, 0, 0, 0, 1 << 30]);
        let plain = rows([65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30]);
        let with = |stream: &str, frame: &str| {
            let side = |m: &str| if m.is_empty() { String::new() } else { format!(r#","side_data_list":[{{"displaymatrix":"{m}\n"}}]"#) };
            probe(&format!(
                r#"{{"streams":[{{"index":0,"codec_type":"video","width":320,"height":240,"pix_fmt":"yuv420p"{}}}],"frames":[{{"stream_index":0{}}}],"format":{{}}}}"#,
                side(stream),
                side(frame)
            ))
            .gpu
        };
        assert!(with("", "").is_some());
        assert!(with("", &plain).is_some(), "an identity on frames");
        assert!(with(&turned, &turned).is_some(), "frames repeat the stream's matrix");
        assert!(with("", &turned).is_none(), "an SEI turn of its own");
        let sei = |frame: &str| {
            let side = format!(r#","side_data_list":[{{"displaymatrix":"{frame}\n"}}]"#);
            probe(&format!(r#"{{"streams":[{{"index":0,"codec_type":"video","width":320,"height":240,"pix_fmt":"yuv420p"}}],"frames":[{{"stream_index":0{side}}}],"format":{{}}}}"#))
        };
        assert!(sei(&turned).quarter_turn, "sized as ffmpeg turns those frames");
        assert!(with(&plain, &turned).is_none());
        for decode in [Decode::Gpu, Decode::Auto] {
            let args: Vec<String> = ffmpeg_args(Path::new("/v/a.mp4"), &probe(CLIP), 0.0, (640, 360), 60.0, decode)
                .into_iter()
                .map(|a| a.into_string().unwrap())
                .collect();
            assert!(args.windows(2).any(|w| w == ["-s", "640x360"]), "{decode:?}");
        }
        // The probe reads the chosen video stream's own first frames, whatever
        // packets of other streams come first.
        let probe_args: Vec<_> = ffprobe_args(Path::new("/v/a.mkv")).into_iter().map(|a| a.into_string().unwrap()).collect();
        assert!(probe_args.windows(2).any(|w| w == ["-select_streams", "V:0"]));
    }

    /// A run going on from the start after a failure: its decoder sends
    /// nothing before the point to go on from, and the first frame it does
    /// send wakes the view.
    #[cfg(unix)]
    pub fn a_decoder_passes_over_frames_shown_before() {
        let dir = TempDir::new();
        let ffmpeg = script(dir.path(), "ffmpeg", &format!("head -c {} /dev/zero", 64 * 36 * 4 * 5));
        let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup: STARTUP };
        let (wake, woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software: true, skip_before: Some(3.0 / 60.0), tail: false };
        let decoder = spawn_waiting(&tools, request, wake);
        let mut times = Vec::new();
        loop {
            match decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message") {
                Message::Frame(frame) => times.push(frame.pts),
                Message::End => break,
                Message::Failed(e) => panic!("{e}"),
            }
        }
        assert_eq!(times, [3.0 / 60.0, 4.0 / 60.0]);
        assert!(woken.try_recv().is_ok(), "the first frame sent woke the view");
    }

    /// A request that waited while the GPU ran out of memory runs in software,
    /// not on the GPU, nor with `-hwaccel auto`.
    #[cfg(target_os = "linux")]
    pub fn a_request_made_before_a_cooldown_keeps_off_the_gpu() {
        let _serial = GPU_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDir::new();
        let argv = dir.path().join("argv");
        let ffmpeg = script(dir.path(), "ffmpeg", &format!("echo \"$*\" >> {}\nhead -c {} /dev/zero", argv.display(), 64 * 36 * 4));
        let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup: STARTUP };
        let (wake, _woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software: false, skip_before: None, tail: false };
        cool_gpu_down();
        let decoder = spawn_waiting(&tools, request, wake);
        while !matches!(decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message"), Message::End) {}
        *GPU_COOLDOWN.lock().unwrap() = None;
        let recorded = std::fs::read_to_string(&argv).unwrap();
        assert_eq!(recorded.lines().count(), 1);
        assert!(recorded.contains("-hwaccel none") && !recorded.contains("cuda"), "{recorded}");
        // The same for a picture the GPU chain would not take (4:2:2): `auto`
        // could pick the GPU just as well.
        let mut ordinary = probe(CLIP);
        ordinary.gpu = None;
        let (wake, _woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(ordinary.clone()), start: 0.0, area: (64, 36), software: false, skip_before: None, tail: false };
        cool_gpu_down();
        let decoder = spawn_waiting(&tools, request, wake);
        while !matches!(decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message"), Message::End) {}
        *GPU_COOLDOWN.lock().unwrap() = None;
        let recorded = std::fs::read_to_string(&argv).unwrap();
        assert!(recorded.lines().nth(1).is_some_and(|line| line.contains("-hwaccel none")), "{recorded}");
    }

    /// A last-frame search that stops reading is given up like a run that
    /// never opened: on the GPU it searches again in software; otherwise it
    /// fails, never hangs.
    #[cfg(target_os = "linux")]
    pub fn a_stuck_last_frame_search_does_not_hang() {
        let _serial = GPU_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDir::new();
        let frame_bytes = 64 * 36 * 4;
        let ffmpeg = script(dir.path(), "ffmpeg", &format!(
            "case \"$*\" in *\"-hwaccel cuda\"*) head -c {frame_bytes} /dev/zero; exec sleep 30 ;; esac\nhead -c {} /dev/zero",
            frame_bytes * 3
        ));
        let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup: Duration::from_millis(300) };
        let run = |gpu: bool| {
            let (wake, _woken) = async_channel::bounded(1);
            let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 1.0, area: (64, 36), software: !gpu, skip_before: None, tail: true };
            let started = Instant::now();
            let decoder = spawn_waiting(&tools, request, wake);
            let mut messages = Vec::new();
            loop {
                match decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message") {
                    Message::Frame(frame) => messages.push(format!("{:.3}", frame.pts)),
                    Message::End => break,
                    Message::Failed(e) => {
                        messages.push(e);
                        break;
                    }
                }
            }
            (messages, started.elapsed())
        };
        let (messages, took) = run(true);
        assert_eq!(messages, [format!("{:.3}", 1.0 + 2.0 / 60.0)], "searched again without the GPU");
        assert!(took < Duration::from_secs(3), "{took:?}");
        *GPU_COOLDOWN.lock().unwrap() = None;
        let hanging = script(dir.path(), "hanging", &format!("head -c {frame_bytes} /dev/zero; exec sleep 30"));
        let tools = Tools { ffprobe: "unused".into(), ffmpeg: hanging, startup: Duration::from_millis(300) };
        let (wake, _woken) = async_channel::bounded(1);
        let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 1.0, area: (64, 36), software: true, skip_before: None, tail: true };
        let decoder = spawn_waiting(&tools, request, wake);
        let message = decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message");
        assert!(matches!(message, Message::Failed(ref e) if e == "timed out opening /x.mp4"));
    }

    /// One liveness rule until a run's first frame is out: frames read but
    /// not sent (skipped, or a last-frame search) keep it alive; when they
    /// stop it is given up. Waiting for ffmpeg to exit is bounded too.
    #[cfg(target_os = "linux")]
    pub fn a_run_lives_only_while_it_reads() {
        let dir = TempDir::new();
        let frame_bytes = 64 * 36 * 4;
        let run = |body: &str, skip_before: Option<f64>, tail: bool| {
            let ffmpeg = script(dir.path(), &format!("f{}", body.len()), body);
            let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup: Duration::from_millis(300) };
            let (wake, _woken) = async_channel::bounded(1);
            let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software: true, skip_before, tail };
            let started = Instant::now();
            let decoder = spawn_waiting(&tools, request, wake);
            let mut messages = Vec::new();
            loop {
                match decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message") {
                    Message::Frame(frame) => messages.push(format!("{:.3}", frame.pts)),
                    Message::End => {
                        messages.push("end".into());
                        break;
                    }
                    Message::Failed(e) => {
                        messages.push(e);
                        break;
                    }
                }
            }
            (messages, started.elapsed())
        };
        // Skipping, then stuck before a frame to send: given up.
        let (messages, took) = run(&format!("head -c {} /dev/zero; exec sleep 30", frame_bytes * 3), Some(0.5), false);
        assert_eq!(messages, ["timed out opening /x.mp4"]);
        assert!(took < Duration::from_secs(2), "{took:?}");
        // Skipping slowly, but on: it lives, and its first frame to send comes.
        let (messages, _) = run(&format!("for i in 1 2 3 4; do head -c {frame_bytes} /dev/zero; sleep 0.2; done"), Some(3.0 / 60.0), false);
        assert_eq!(messages, [format!("{:.3}", 3.0 / 60.0), "end".to_owned()]);
        // A last-frame search whose output closes while ffmpeg stays: bounded,
        // and without a clean exit it is no end of the video but a failure.
        let (messages, took) = run(&format!("head -c {frame_bytes} /dev/zero; exec 1>&-; exec sleep 30"), None, true);
        assert_eq!(messages, [format!("{:.3}", 0.0), "ffmpeg did not exit".to_owned()]);
        assert!(took < Duration::from_secs(2), "{took:?}");
    }

    /// A GPU decoder that wrote a frame, reported a failure, closed its output
    /// and lingers is no end of the video: the failure (and the GPU's part in
    /// it) goes up, so the playback goes on without the GPU. Before any frame
    /// was out, the run is handed to software within its startup budget.
    #[cfg(target_os = "linux")]
    pub fn a_lingering_decoder_is_no_end() {
        let _serial = GPU_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDir::new();
        let frame_bytes = 64 * 36 * 4;
        let run = |on_gpu: &str, startup: Duration| {
            let ffmpeg = script(dir.path(), &format!("g{}", on_gpu.len()), &format!(
                "case \"$*\" in *\"-hwaccel cuda\"*) {on_gpu} ;; esac\nhead -c {} /dev/zero",
                frame_bytes * 2
            ));
            let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup };
            let (wake, _woken) = async_channel::bounded(1);
            let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software: false, skip_before: None, tail: false };
            let started = Instant::now();
            let decoder = spawn_waiting(&tools, request, wake);
            let mut messages = Vec::new();
            let mut first_frame = None;
            loop {
                match decoder.frames.recv_timeout(Duration::from_secs(5)).expect("a message") {
                    Message::Frame(_) => {
                        first_frame.get_or_insert(started.elapsed());
                        messages.push("frame".to_owned());
                    }
                    Message::End => {
                        messages.push("end".into());
                        break;
                    }
                    Message::Failed(e) => {
                        messages.push(e);
                        break;
                    }
                }
            }
            *GPU_COOLDOWN.lock().unwrap() = None;
            CUDA_OFF.store(false, Ordering::Relaxed);
            (messages, decoder.shared.gpu_broke.load(Ordering::Relaxed), first_frame)
        };
        let oom = "echo CUDA_ERROR_OUT_OF_MEMORY >&2";
        let (messages, broke, _) = run(&format!("head -c {frame_bytes} /dev/zero; {oom}; exec 1>&-; exec sleep 30"), Duration::from_millis(300));
        assert_eq!((messages.as_slice(), broke), (&["frame".to_owned(), "CUDA_ERROR_OUT_OF_MEMORY".to_owned()][..], true));
        // Half a frame more: the same, with the diagnostic.
        let (messages, broke, _) = run(&format!("head -c {} /dev/zero; {oom}; exec 1>&-; exec sleep 30", frame_bytes * 3 / 2), Duration::from_millis(300));
        assert_eq!((messages.as_slice(), broke), (&["frame".to_owned(), "CUDA_ERROR_OUT_OF_MEMORY".to_owned()][..], true));
        // Silent on the GPU: software takes over within the startup budget,
        // not after a second one for the exit.
        let (messages, broke, first) = run("exec 1>&-; exec sleep 30", Duration::from_millis(400));
        assert_eq!((messages.len(), broke), (3, true));
        assert!(first.unwrap() < Duration::from_millis(700), "{first:?}");
    }

    /// A run whose output ended waits for ffmpeg's exit, however slow, within
    /// the supervisor's deadline: the playing watchdog leaves it alone. Only
    /// a clean exit ends it, also at a loop: a failure there is recovered,
    /// not looped over.
    pub fn a_run_whose_output_ended_waits_for_its_exit() {
        for looping in [false, true] {
            let mut h = Harness::new();
            h.wanted.looping = looping;
            let t0 = Instant::now();
            h.step(t0);
            for i in 0..4 {
                h.send(Message::Frame(frame(i as f64 / 10.0)));
            }
            h.step(t0);
            h.step(t0 + Duration::from_millis(350));
            assert_eq!(h.shown(), Some(0.3));
            h.fakes[0].shared.read_out.store(true, Ordering::Release);
            h.step(t0 + Duration::from_secs(5));
            assert_eq!((h.playback.state, h.playback.watchdog_tripped, h.playback.loop_at), (State::Playing, false, None));
            assert_eq!(h.shown(), Some(0.3), "the last frame holds");
            if looping {
                // Out of GPU memory after the last frame read: from where the
                // picture is, in software.
                break_gpu(&h.fakes[0]);
                h.send(Message::Failed("CUDA_ERROR_OUT_OF_MEMORY".into()));
                h.step(t0 + Duration::from_millis(5100));
                let run = h.fakes.last().unwrap();
                assert_eq!((run.started, run.software, h.playback.loop_at), (0.4, true, None));
                continue;
            }
            h.send(Message::End);
            h.step(t0 + Duration::from_millis(5100));
            assert_eq!(h.playback.state, State::Ended);
        }
    }

    /// A cancel sent by the time the exit deadline passes, or by the time a
    /// failed attempt's exit is in, is a cancel: the decoder launches nothing
    /// more.
    #[cfg(target_os = "linux")]
    pub fn a_cancel_at_the_deadline_launches_nothing() {
        let mut child = prepare_child(&mut Command::new("sleep"), MAX_OUTPUT_BYTES).arg("30").spawn().unwrap();
        let (control, control_rx) = mpsc::channel();
        let past = Some(Instant::now());
        assert!(matches!(exit_or_cancel(&mut child, &control_rx, past, Duration::from_millis(1)), Exit::TimedOut));
        let _ = control.send(Control::Alive(0));
        let _ = control.send(Control::Cancel);
        assert!(matches!(exit_or_cancel(&mut child, &control_rx, past, Duration::from_millis(1)), Exit::Cancelled));
        let _ = child.kill();
        let _ = child.wait();
        let _ = control.send(Control::Alive(0));
        assert!(!cancelled(&control_rx));
        let _ = control.send(Control::Alive(0));
        let _ = control.send(Control::Cancel);
        assert!(cancelled(&control_rx));

        // Through a decoder, dropped around its GPU attempt's deadline, or
        // before that attempt fails (with a deadline far off). A fallback
        // launch is wrong only when the drop came before the decoder could
        // decide on it: the drop before the deadline, or before the failure.
        let _serial = GPU_CHECKS.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDir::new();
        let (trace, dropped) = (dir.path().join("trace"), dir.path().join("dropped"));
        let startup = Duration::from_millis(150);
        let failing = format!("exec 1>&-; while [ ! -e {} ]; do sleep 0.002; done; exit 1", dropped.display());
        for (name, gpu, startup) in [("linger", "exec 1>&-", startup), ("fail", failing.as_str(), Duration::from_secs(30))] {
            let ffmpeg = script(dir.path(), name, &format!(
                "case \"$*\" in *\"-hwaccel cuda\"*) echo gpu >> {0}; {gpu} ;; *) echo software >> {0} ;; esac\nexec sleep 2",
                trace.display()
            ));
            let tools = Tools { ffprobe: "unused".into(), ffmpeg, startup };
            for early in [10, 6, 4, 2, 1, 0] {
                let _ = std::fs::remove_file(&trace);
                let _ = std::fs::remove_file(&dropped);
                let (wake, _woken) = async_channel::bounded(1);
                let request = || DecodeRequest { path: "/x.mp4".into(), probe: Some(probe(CLIP)), start: 0.0, area: (64, 36), software: false, skip_before: None, tail: false };
                // The deadline is no earlier than a startup from here.
                let spawned = Instant::now();
                let decoder = spawn_waiting(&tools, request, wake);
                let shared = decoder.shared.clone();
                wait_for("the GPU attempt", || trace.exists());
                if name == "linger"
                    && let Some(wait) = (spawned + startup).checked_duration_since(Instant::now() + Duration::from_millis(early))
                {
                    std::thread::sleep(wait);
                }
                drop(decoder);
                let before_deadline = Instant::now() < spawned + startup;
                std::fs::write(&dropped, "").unwrap();
                wait_for("the slot", || shared.released.load(Ordering::Acquire));
                std::thread::sleep(Duration::from_millis(50));
                if name == "fail" || before_deadline {
                    assert_eq!(std::fs::read_to_string(&trace).unwrap(), "gpu\n", "{name}: launched after the drop ({early} ms early)");
                }
                *GPU_COOLDOWN.lock().unwrap() = None;
                CUDA_OFF.store(false, Ordering::Relaxed);
            }
        }
    }
}
