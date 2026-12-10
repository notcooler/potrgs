//! The single window: inputs and settings on the left, run status, results, log and
//! preview on the right.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};

use eframe::egui::{self, Color32, RichText, TextureHandle};
use serde::{Deserialize, Serialize};

use crate::parse::{eval_args, parse_per_view_csv, split_args, trim_log, Summary, ViewMetrics};
use crate::runner::{find_potr, Job, Msg};

/// Same relative path the CLI uses for `--lpips-weights` (potr_render::lpips::DEFAULT_WEIGHTS).
const LPIPS_WEIGHTS: &str = "data/weights/lpips_vgg.bin";
/// Fill of the main button (readable with white text in both themes).
const ACCENT: Color32 = Color32::from_rgb(47, 110, 235);
/// Keep at most this much log text (the oldest half is dropped beyond it).
const LOG_CAP: usize = 256 * 1024;

/// Everything persisted across runs.
#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    model: String,
    dataset: String,
    out: String,
    finetune: bool,
    q: f64,
    eval: bool,
    lpips: bool,
    zstd_level: i32,
    extra: String,
    dark: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: String::new(),
            dataset: String::new(),
            out: String::new(),
            finetune: false,
            q: 0.5,
            eval: true,
            lpips: false,
            zstd_level: 22, // the CLI default (DEFAULT_ZSTD_LEVEL)
            extra: String::new(),
            dark: true,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Which {
    Compressed,
    Original,
}

enum Task {
    Encode(PathBuf),
    Decode(PathBuf),
    Preview(Which, PathBuf),
}

struct Results {
    bytes: u64,
    seconds: f64,
    summary: Summary,
}

/// A decoded view: (view index, [(caption, image)]).
type LoadedView = (usize, Vec<(String, egui::ColorImage)>);

/// Saved renders of one or both models, shown one test view at a time.
#[derive(Default)]
struct Preview {
    compressed: Option<(PathBuf, Vec<ViewMetrics>)>,
    original: Option<(PathBuf, Vec<ViewMetrics>)>,
    idx: usize,
    /// Textures of the view `loaded` (caption, texture).
    tex: Vec<(String, TextureHandle)>,
    loaded: Option<usize>,
    /// PNGs of one view being decoded on a worker thread.
    pending: Option<Receiver<LoadedView>>,
}

impl Preview {
    fn names(&self) -> Vec<String> {
        let (_, m) = self.compressed.as_ref().or(self.original.as_ref()).unwrap();
        m.iter().map(|v| v.name.clone()).collect()
    }
}

#[derive(PartialEq)]
enum Tab {
    Log,
    Preview,
}

pub struct App {
    s: Settings,
    potr: Result<PathBuf, String>,
    lpips_weights: Option<PathBuf>,
    job: Option<(Task, Job)>,
    log: String,
    status: Option<Result<String, String>>,
    /// Summary of the running encode, built line by line (log trimming can't affect it).
    summary: Summary,
    results: Option<Results>,
    preview: Preview,
    tab: Tab,
}

impl App {
    pub fn new(cc: &eframe::CreationContext) -> Self {
        let s: Settings = cc
            .storage
            .and_then(|st| eframe::get_value(st, eframe::APP_KEY))
            .unwrap_or_default();
        cc.egui_ctx.set_theme(theme(s.dark));
        Self {
            s,
            potr: find_potr(),
            lpips_weights: find_lpips_weights(),
            job: None,
            log: String::new(),
            status: None,
            summary: Summary::default(),
            results: None,
            preview: Preview::default(),
            tab: Tab::Log,
        }
    }

    /// Run `potr <args>`; true if the process started.
    fn start(&mut self, ctx: &egui::Context, task: Task, args: Vec<String>) -> bool {
        self.log = format!(
            "$ potr {}\n",
            args.iter().map(|a| quote(a)).collect::<Vec<_>>().join(" ")
        );
        self.summary = Summary::default();
        let ctx2 = ctx.clone();
        let res = match &self.potr {
            Err(e) => Err(e.clone()),
            Ok(potr) => Job::spawn(potr, &args, move || ctx2.request_repaint())
                .map_err(|e| format!("could not start {}: {e}", potr.display())),
        };
        match res {
            Ok(job) => {
                self.status = None;
                self.job = Some((task, job));
                true
            }
            Err(e) => {
                self.log.push_str(&e);
                self.status = Some(Err(e));
                false
            }
        }
    }

    fn encode_args(&self) -> Vec<String> {
        let s = &self.s;
        let mut a: Vec<String> = vec![
            if s.finetune {
                "finetune-encode"
            } else {
                "encode"
            }
            .into(),
            "--model".into(),
            s.model.clone(),
            "--dataset".into(),
            s.dataset.clone(),
            "--out".into(),
            s.out.clone(),
            "--q".into(),
            format!("{:.3}", s.q),
            "--zstd-level".into(),
            s.zstd_level.to_string(),
        ];
        // finetune-encode always evaluates; encode only with --eval.
        let eval = s.finetune || s.eval;
        if !s.finetune && s.eval {
            a.push("--eval".into());
        }
        if let (true, true, Some(w)) = (eval, s.lpips, &self.lpips_weights) {
            a.extend([
                "--lpips".into(),
                "--lpips-weights".into(),
                w.display().to_string(),
            ]);
        }
        a.extend(split_args(&s.extra));
        a
    }

    /// Drain the running job's messages; handle its completion.
    fn poll(&mut self, ctx: &egui::Context) {
        let Some((task, job)) = &self.job else { return };
        let mut done = None;
        while let Ok(m) = job.rx.try_recv() {
            match m {
                Msg::Line(l) => {
                    if matches!(task, Task::Encode(_)) {
                        self.summary.feed(&l);
                    }
                    self.log.push_str(&l);
                    self.log.push('\n');
                }
                Msg::Done(r) => done = Some(r),
            }
        }
        trim_log(&mut self.log, LOG_CAP);
        let Some(res) = done else { return };
        let (task, job) = self.job.take().unwrap();
        let seconds = job.started.elapsed().as_secs_f64();
        if job.cancelled() {
            self.log.push_str("Cancelled\n");
            self.status = Some(Err("Cancelled".into()));
            return;
        }
        if let Err(e) = res {
            self.status = Some(Err(e));
            return;
        }
        match task {
            Task::Encode(out) => {
                self.results = Some(Results {
                    bytes: std::fs::metadata(&out).map_or(0, |m| m.len()),
                    seconds,
                    summary: std::mem::take(&mut self.summary),
                });
                self.status = Some(Ok(format!("Wrote {}", out.display())));
            }
            Task::Decode(ply) => self.status = Some(Ok(format!("Decoded to {}", ply.display()))),
            Task::Preview(which, dir) => {
                let csv = std::fs::read_to_string(dir.join("per_view.csv")).unwrap_or_default();
                let entry = Some((dir, parse_per_view_csv(&csv)));
                match which {
                    Which::Compressed => self.preview.compressed = entry,
                    Which::Original => self.preview.original = entry,
                }
                self.preview.loaded = None;
                self.preview.tex.clear();
                self.tab = Tab::Preview;
                self.status = Some(Ok("Preview renders ready".into()));
            }
        }
        ctx.request_repaint();
    }

    fn inputs_ui(&mut self, ui: &mut egui::Ui) {
        let s = &mut self.s;
        section(ui, "Input");
        let model_before = s.model.clone();
        path_row(
            ui,
            "Model (.ply or model folder)",
            &mut s.model,
            &[Picker::Ply, Picker::Folder],
        );
        hint(ui, check_model(&s.model));
        // Follow the model with the default output until the user picks their own.
        let auto = s.out.is_empty() || s.out == default_out(Path::new(&model_before));
        if s.model != model_before && !s.model.is_empty() && auto {
            s.out = default_out(Path::new(&s.model)).display().to_string();
        }
        path_row(
            ui,
            "Dataset folder (COLMAP, with sparse/0)",
            &mut s.dataset,
            &[Picker::Folder],
        );
        hint(ui, check_dataset(&s.dataset));
        path_row(ui, "Output .potr", &mut s.out, &[Picker::SavePotr]);
        hint(ui, check_out(&s.out));

        section(ui, "Settings");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut s.finetune, false, "POTR");
            ui.selectable_value(&mut s.finetune, true, "POTR-FT");
        });
        ui.label(small(if s.finetune {
            "Encode, then fine-tune and re-encode (2 cycles). Better quality per byte, slower."
        } else {
            "Prune, compact and code the model. No training."
        }));
        ui.horizontal(|ui| {
            ui.label("Quality q");
            ui.add(egui::Slider::new(&mut s.q, 0.0..=1.0).show_value(false));
            ui.add(
                egui::DragValue::new(&mut s.q)
                    .range(0.0..=1.0)
                    .speed(0.005)
                    .fixed_decimals(3),
            );
        });
        ui.label(small("lower = smaller file, lower quality"));
        if s.finetune {
            ui.add_enabled(
                false,
                egui::Checkbox::new(&mut true, "Evaluate (PSNR/SSIM)"),
            )
            .on_disabled_hover_text("POTR-FT always evaluates");
        } else {
            ui.checkbox(&mut s.eval, "Evaluate (PSNR/SSIM)");
        }
        let lpips_ok = self.lpips_weights.is_some() && (s.finetune || s.eval);
        ui.add_enabled(lpips_ok, egui::Checkbox::new(&mut s.lpips, "LPIPS"))
            .on_disabled_hover_text(format!(
                "Needs evaluation and the weights file {LPIPS_WEIGHTS} (scripts/fetch_lpips_weights.py)"
            ));
        egui::CollapsingHeader::new("Advanced").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("zstd level");
                // Any level libzstd takes: negative = fast modes, 0 = its default.
                ui.add(egui::DragValue::new(&mut s.zstd_level).range(-131072..=22));
            });
            ui.label(small(
                "22 is the paper setting; lower levels are much faster, slightly larger.",
            ));
            ui.label("Extra CLI arguments");
            ui.label(small(
                "Passed to encode; the ones eval accepts (--frame, --images, --resolution, \
                 --iteration, --white-background, --llffhold…) also go to the previews.",
            ));
            ui.add(
                egui::TextEdit::singleline(&mut s.extra)
                    .hint_text("e.g. --frame auto")
                    .desired_width(f32::INFINITY),
            );
        });
    }

    fn ready(&self) -> bool {
        // potr itself is not required here: a missing potr is reported on click.
        check_model(&self.s.model).is_ok()
            && check_dataset(&self.s.dataset).is_ok()
            && check_out(&self.s.out).is_ok()
    }

    fn results_ui(&mut self, ui: &mut egui::Ui) {
        let Some(r) = &self.results else { return };
        card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 28.0;
                stat(ui, &format!("{:.2} MB", r.bytes as f64 / 1e6), "file size");
                let sm = &r.summary;
                if let Some(n) = sm.splats_out {
                    let sub = sm.splats_in.map_or("splats".into(), |i| {
                        format!("splats (from {})", thousands(i))
                    });
                    stat(ui, &thousands(n), &sub);
                }
                if let Some(p) = sm.psnr {
                    stat(ui, &format!("{p:.2} dB"), "PSNR");
                }
                if let Some(v) = sm.ssim {
                    stat(ui, &format!("{v:.4}"), "SSIM");
                }
                if let Some(v) = sm.lpips {
                    stat(ui, &format!("{v:.4}"), "LPIPS");
                }
                stat(ui, &mmss(r.seconds), "time");
            });
        });
    }

    fn preview_ui(&mut self, ui: &mut egui::Ui) {
        let busy = self.job.is_some();
        let data_ok = check_dataset(&self.s.dataset).is_ok();
        let mut run = None;
        ui.horizontal(|ui| {
            let out_ok = Path::new(&self.s.out).is_file();
            let model_ok = check_model(&self.s.model).is_ok();
            if ui
                .add_enabled(
                    !busy && data_ok && out_ok,
                    egui::Button::new("Render compressed"),
                )
                .clicked()
            {
                run = Some((Which::Compressed, self.s.out.clone()));
            }
            if ui
                .add_enabled(
                    !busy && data_ok && model_ok,
                    egui::Button::new("Render original"),
                )
                .clicked()
            {
                run = Some((Which::Original, self.s.model.clone()));
            }
        });
        if let Some((which, model)) = run {
            self.start_preview(ui.ctx(), which, model);
        }
        ui.label(small(&format!(
            "Renders the test views with `potr eval` next to the ground truth. Cache: {}",
            preview_base().display()
        )));
        let p = &mut self.preview;
        if p.compressed.is_none() && p.original.is_none() {
            return;
        }
        let names = p.names();
        if names.is_empty() {
            ui.label("No views found in the per-view CSV.");
            return;
        }
        p.idx = p.idx.min(names.len() - 1);
        ui.horizontal(|ui| {
            if ui.button("◀").clicked() && p.idx > 0 {
                p.idx -= 1;
            }
            ui.add(egui::Slider::new(&mut p.idx, 0..=names.len() - 1).show_value(false));
            if ui.button("▶").clicked() && p.idx + 1 < names.len() {
                p.idx += 1;
            }
            ui.label(format!(
                "view {} / {}  ·  {}",
                p.idx + 1,
                names.len(),
                names[p.idx]
            ));
        });
        // Upload a finished decode; start a new one (one at a time) for the current view.
        if let Some(Ok((idx, imgs))) = p.pending.as_ref().map(|rx| rx.try_recv()) {
            p.tex = imgs
                .into_iter()
                .map(|(cap, img)| {
                    let t = ui
                        .ctx()
                        .load_texture(&cap, img, egui::TextureOptions::LINEAR);
                    (cap, t)
                })
                .collect();
            p.loaded = Some(idx);
            p.pending = None;
        }
        if p.loaded != Some(p.idx) && p.pending.is_none() {
            p.pending = Some(load_view(ui.ctx(), p, &names[p.idx]));
        }
        let n = p.tex.len().max(1) as f32;
        let gap = ui.spacing().item_spacing.x;
        let w = ((ui.available_width() - gap * (n - 1.0)) / n).max(50.0);
        ui.horizontal_top(|ui| {
            for (cap, t) in &p.tex {
                let [tw, th] = t.size().map(|v| v as f32);
                let size = egui::vec2(w, w * th / tw);
                ui.vertical(|ui| {
                    ui.set_width(w);
                    ui.label(small(cap));
                    ui.add(egui::Image::new((t.id(), size)).corner_radius(6));
                });
            }
        });
    }

    /// `potr eval` of the compressed or original model into a fresh cache folder;
    /// once it has started, older cache folders are removed.
    fn start_preview(&mut self, ctx: &egui::Context, which: Which, model: String) {
        let base = preview_base();
        let kind = if which == Which::Compressed {
            "compressed"
        } else {
            "original"
        };
        let millis = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        let dir = base.join(format!("{kind}-{millis}"));
        let mut args: Vec<String> = [
            "eval",
            "--model",
            &model,
            "--dataset",
            &self.s.dataset,
            "--save-renders",
            &dir.display().to_string(),
            "--per-view",
            &dir.join("per_view.csv").display().to_string(),
        ]
        .map(String::from)
        .to_vec();
        args.extend(eval_args(&split_args(&self.s.extra)));
        if std::fs::create_dir_all(&dir).is_err()
            || !self.start(ctx, Task::Preview(which, dir.clone()), args)
        {
            return;
        }
        // Keep the new folder and the one the other preview still shows.
        let other = match which {
            Which::Compressed => &self.preview.original,
            Which::Original => &self.preview.compressed,
        };
        let keep = [Some(dir), other.as_ref().map(|(d, _)| d.clone())];
        for e in std::fs::read_dir(&base).into_iter().flatten().flatten() {
            if !keep.contains(&Some(e.path())) {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
}

/// Decode the PNGs of view `name` (ground truth, original, compressed) on a worker.
fn load_view(ctx: &egui::Context, p: &Preview, name: &str) -> Receiver<LoadedView> {
    let gt_dir = &p.compressed.as_ref().or(p.original.as_ref()).unwrap().0;
    let mut jobs = vec![(
        "Ground truth".to_string(),
        gt_dir.join("gt").join(format!("{name}.png")),
    )];
    for (cap, e) in [("Original", &p.original), ("Compressed", &p.compressed)] {
        if let Some((dir, m)) = e {
            let cap = match m.iter().find(|v| v.name == name) {
                Some(v) => format!(
                    "{cap}  ·  PSNR {:.2}  SSIM {:.4}{}",
                    v.psnr,
                    v.ssim,
                    v.lpips.map_or(String::new(), |l| format!("  LPIPS {l:.4}"))
                ),
                None => cap.to_string(),
            };
            jobs.push((cap, dir.join("renders").join(format!("{name}.png"))));
        }
    }
    let (tx, rx) = channel();
    let (idx, ctx) = (p.idx, ctx.clone());
    std::thread::spawn(move || {
        let imgs = jobs
            .into_iter()
            .filter_map(|(cap, path)| load_png(&path).map(|i| (cap, i)))
            .collect();
        let _ = tx.send((idx, imgs));
        ctx.request_repaint();
    });
    rx
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll(ctx);
        let running = self.job.is_some();

        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.heading(RichText::new("POTR").strong());
                ui.label(RichText::new("post-training 3DGS compression").weak());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let label = if self.s.dark {
                        "☀ Light"
                    } else {
                        "🌙 Dark"
                    };
                    if ui.button(label).clicked() {
                        self.s.dark = !self.s.dark;
                        ctx.set_theme(theme(self.s.dark));
                    }
                });
            });
            ui.add_space(2.0);
        });

        egui::SidePanel::left("inputs")
            .resizable(false)
            .exact_width(380.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_enabled_ui(!running, |ui| self.inputs_ui(ui));
                    ui.add_space(12.0);
                    let run = egui::Button::new(
                        RichText::new("Compress")
                            .strong()
                            .size(16.0)
                            .color(Color32::WHITE),
                    )
                    .fill(ACCENT)
                    .min_size(egui::vec2(ui.available_width(), 38.0));
                    if ui.add_enabled(!running && self.ready(), run).clicked() {
                        let out = PathBuf::from(&self.s.out);
                        self.tab = Tab::Log;
                        self.results = None;
                        self.preview = Preview::default();
                        self.start(ctx, Task::Encode(out), self.encode_args());
                    }
                    let out = PathBuf::from(&self.s.out);
                    let decode = egui::Button::new("Decode to PLY")
                        .min_size(egui::vec2(ui.available_width(), 30.0));
                    let ply = decoded_ply(&out);
                    if ui
                        .add_enabled(!running && out.is_file(), decode)
                        .on_hover_text(format!("potr decode → {}", ply.display()))
                        .clicked()
                    {
                        let args = ["decode", &self.s.out, "--out", &ply.display().to_string()];
                        self.start(
                            ctx,
                            Task::Decode(ply.clone()),
                            args.map(String::from).to_vec(),
                        );
                    }
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            if let Err(e) = &self.potr {
                ui.colored_label(ui.visuals().error_fg_color, e);
            }
            if let Some((task, job)) = &self.job {
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new());
                    let what = match task {
                        Task::Encode(_) => "Compressing",
                        Task::Decode(_) => "Decoding",
                        Task::Preview(..) => "Rendering preview",
                    };
                    ui.label(
                        RichText::new(format!(
                            "{what}…  {}",
                            mmss(job.started.elapsed().as_secs_f64())
                        ))
                        .strong(),
                    );
                    if ui.button("Cancel").clicked() {
                        job.kill();
                    }
                });
                ctx.request_repaint_after(std::time::Duration::from_millis(500));
            } else if let Some(st) = &self.status {
                match st {
                    Ok(m) => ui.colored_label(Color32::from_rgb(80, 180, 110), format!("✔ {m}")),
                    Err(m) => ui.colored_label(ui.visuals().error_fg_color, format!("✖ {m}")),
                };
            }
            self.results_ui(ui);
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, Tab::Log, "Log");
                ui.selectable_value(&mut self.tab, Tab::Preview, "Preview");
            });
            ui.separator();
            match self.tab {
                Tab::Log => {
                    egui::ScrollArea::vertical()
                        .stick_to_bottom(true)
                        .auto_shrink(false)
                        .show(ui, |ui| {
                            ui.add(
                                egui::TextEdit::multiline(&mut self.log.as_str())
                                    .font(egui::TextStyle::Monospace)
                                    .desired_width(f32::INFINITY)
                                    .frame(false),
                            );
                        });
                }
                Tab::Preview => {
                    egui::ScrollArea::vertical()
                        .auto_shrink(false)
                        .show(ui, |ui| self.preview_ui(ui));
                }
            }
        });
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, &self.s);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some((_, job)) = &self.job {
            job.kill();
        }
    }
}

// ---------------------------------------------------------------------------------
// Small helpers.

fn theme(dark: bool) -> egui::ThemePreference {
    if dark {
        egui::ThemePreference::Dark
    } else {
        egui::ThemePreference::Light
    }
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(8.0);
    ui.label(RichText::new(title).strong().size(15.0));
}

fn small(text: &str) -> RichText {
    RichText::new(text).small().weak()
}

fn hint(ui: &mut egui::Ui, check: Result<(), String>) {
    if let Err(e) = check {
        ui.label(RichText::new(e).small().color(ui.visuals().warn_fg_color));
    }
}

#[derive(Clone, Copy)]
enum Picker {
    Ply,
    Folder,
    SavePotr,
}

/// A labelled path text field with picker buttons on its right.
fn path_row(ui: &mut egui::Ui, label: &str, value: &mut String, pickers: &[Picker]) {
    ui.label(label);
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            for &p in pickers.iter().rev() {
                let text = match p {
                    Picker::Ply => "File…",
                    Picker::Folder => "Folder…",
                    Picker::SavePotr => "Save as…",
                };
                if ui.button(text).clicked() {
                    if let Some(path) = pick(p, value) {
                        *value = path.display().to_string();
                    }
                }
            }
            ui.add(egui::TextEdit::singleline(value).desired_width(f32::INFINITY));
        });
    });
}

/// Native file dialog, starting in the folder of the current value.
fn pick(p: Picker, current: &str) -> Option<PathBuf> {
    let cur = Path::new(current);
    let mut d = rfd::FileDialog::new();
    if let Some(dir) = if cur.is_dir() {
        Some(cur)
    } else {
        cur.parent().filter(|d| d.is_dir())
    } {
        d = d.set_directory(dir);
    }
    match p {
        Picker::Ply => d.add_filter("INRIA PLY", &["ply"]).pick_file(),
        Picker::Folder => d.pick_folder(),
        Picker::SavePotr => {
            if let Some(n) = cur.file_name() {
                d = d.set_file_name(n.to_string_lossy());
            }
            d.add_filter("POTR", &["potr"]).save_file()
        }
    }
}

fn check_model(m: &str) -> Result<(), String> {
    let p = Path::new(m);
    if m.is_empty() {
        Err("Pick an INRIA .ply or a model folder.".into())
    } else if p.is_file() {
        let ply = p.extension().is_some_and(|e| e.eq_ignore_ascii_case("ply"));
        if ply {
            Ok(())
        } else {
            Err("The model file must be a .ply.".into())
        }
    } else if p.is_dir() {
        if p.join("point_cloud").is_dir() {
            Ok(())
        } else {
            Err("Folder has no point_cloud/ (not an INRIA model folder).".into())
        }
    } else {
        Err("Path does not exist.".into())
    }
}

fn check_dataset(d: &str) -> Result<(), String> {
    let p = Path::new(d);
    if d.is_empty() {
        Err("Pick the COLMAP dataset the model was trained on.".into())
    } else if !p.is_dir() {
        Err("Folder does not exist.".into())
    } else if p.join("sparse").join("0").is_dir() || p.join("transforms_train.json").is_file() {
        Ok(())
    } else {
        Err("Dataset lacks sparse/0 (COLMAP) or transforms_train.json (NeRF-Synthetic).".into())
    }
}

fn check_out(o: &str) -> Result<(), String> {
    let p = Path::new(o);
    if o.is_empty() {
        Err("Choose where to write the .potr file.".into())
    } else if !p
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("potr"))
    {
        Err("The output should end in .potr.".into())
    } else if !p
        .parent()
        .is_some_and(|d| d.as_os_str().is_empty() || d.is_dir())
    {
        Err("The output folder does not exist.".into())
    } else {
        Ok(())
    }
}

/// `x.ply` -> `x.potr`; `models/truck/` -> `models/truck.potr`.
fn default_out(model: &Path) -> PathBuf {
    if model.is_dir() {
        let name = model
            .file_name()
            .map_or("model".into(), |n| n.to_string_lossy().to_string());
        model.with_file_name(format!("{name}.potr"))
    } else {
        model.with_extension("potr")
    }
}

/// `out.potr` -> `out_decoded.ply` (never overwrites an input `out.ply`).
fn decoded_ply(out: &Path) -> PathBuf {
    let stem = out
        .file_stem()
        .map_or("out".into(), |s| s.to_string_lossy().to_string());
    out.with_file_name(format!("{stem}_decoded.ply"))
}

/// The LPIPS weights, looked up as the CLI's relative default path would be from
/// the current directory, next to the executable, or at the repository root
/// (`target/release/..`). Passed to potr as an absolute `--lpips-weights`.
fn find_lpips_weights() -> Option<PathBuf> {
    let exe_dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    let mut dirs = vec![exe_dir.clone(), exe_dir.join("..").join("..")];
    if let Ok(cwd) = std::env::current_dir() {
        dirs.insert(0, cwd);
    }
    dirs.into_iter()
        .map(|d| d.join(LPIPS_WEIGHTS))
        .find(|p| p.is_file())
        .map(|p| std::fs::canonicalize(&p).unwrap_or(p))
}

fn load_png(path: &Path) -> Option<egui::ColorImage> {
    let img = image::open(path).ok()?.to_rgba8();
    let size = [img.width() as usize, img.height() as usize];
    Some(egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw()))
}

/// Where preview renders go: `<temp>/potr-gui/preview/<kind>-<millis>`.
fn preview_base() -> PathBuf {
    std::env::temp_dir().join("potr-gui").join("preview")
}

fn card(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(ui.visuals().faint_bg_color)
        .corner_radius(10)
        .inner_margin(14)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        });
}

fn stat(ui: &mut egui::Ui, value: &str, label: &str) {
    ui.vertical(|ui| {
        ui.label(RichText::new(value).size(20.0).strong());
        ui.label(small(label));
    });
}

fn mmss(s: f64) -> String {
    let s = s as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn quote(a: &str) -> String {
    if a.is_empty() || a.contains(' ') {
        format!("\"{a}\"")
    } else {
        a.to_string()
    }
}
