//! Runs `potr` as a subprocess on background threads and streams its output.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const EXE: &str = if cfg!(windows) { "potr.exe" } else { "potr" };

/// `potr` next to this executable, else the first one on PATH.
pub fn find_potr() -> Result<PathBuf, String> {
    let beside = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.join(EXE)));
    if let Some(p) = beside.as_ref().filter(|p| p.is_file()) {
        return Ok(p.clone());
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path)
        .map(|d| d.join(EXE))
        .find(|p| p.is_file())
        .ok_or_else(|| {
            let looked = beside.map_or("(unknown)".into(), |p| p.display().to_string());
            format!("{EXE} not found: looked for {looked} and on PATH. Build it with `cargo build --release -p potr-cli`.")
        })
}

pub enum Msg {
    Line(String),
    /// Exit: Ok(()) on success, Err(description) otherwise.
    Done(Result<(), String>),
}

pub struct Job {
    pub rx: Receiver<Msg>,
    pub started: Instant,
    child: Arc<Mutex<Child>>,
    cancelled: AtomicBool,
}

impl Job {
    /// Start `potr <args>`; output lines and the exit arrive on `rx`. `wake` is called
    /// after every message (to repaint the UI).
    pub fn spawn(
        potr: &Path,
        args: &[String],
        wake: impl Fn() + Send + Sync + 'static,
    ) -> std::io::Result<Job> {
        let mut cmd = Command::new(potr);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn()?;
        let (tx, rx) = channel();
        let wake = Arc::new(wake);
        let readers = [
            pump(child.stdout.take().unwrap(), tx.clone(), wake.clone()),
            pump(child.stderr.take().unwrap(), tx.clone(), wake.clone()),
        ];
        let child = Arc::new(Mutex::new(child));
        let waiter = child.clone();
        std::thread::spawn(move || {
            for r in readers {
                let _ = r.join();
            }
            // Both pipes are closed, so the process has exited (or been killed).
            let status = waiter.lock().unwrap().wait();
            let res = match status {
                Ok(s) if s.success() => Ok(()),
                Ok(s) => Err(format!("potr exited with {s}")),
                Err(e) => Err(e.to_string()),
            };
            let _ = tx.send(Msg::Done(res));
            wake();
        });
        Ok(Job {
            rx,
            started: Instant::now(),
            child,
            cancelled: AtomicBool::new(false),
        })
    }

    pub fn kill(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
        let _ = self.child.lock().unwrap().kill();
    }

    /// True after [`Job::kill`] (the exit status is then not an error of potr's).
    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        // Never leave a GPU job running after the window closes.
        if let Ok(mut c) = self.child.try_lock() {
            if matches!(c.try_wait(), Ok(None)) {
                let _ = c.kill();
            }
        }
    }
}

fn pump(
    src: impl Read + Send + 'static,
    tx: Sender<Msg>,
    wake: Arc<impl Fn() + Send + Sync + 'static>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut r = BufReader::new(src);
        let mut buf = Vec::new();
        while matches!(r.read_until(b'\n', &mut buf), Ok(n) if n > 0) {
            let line = String::from_utf8_lossy(&buf).trim_end().to_string();
            buf.clear();
            if tx.send(Msg::Line(line)).is_err() {
                break;
            }
            wake();
        }
    })
}
