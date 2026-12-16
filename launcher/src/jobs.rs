//! Long work, and the log of it.
//!
//! A build takes longer than a frame, so it runs on its own thread with its own
//! log. The window reads the log every repaint and keeps the tail on screen; the
//! whole of it is also written under `~/.victory/logs`, so a build that scrolled
//! away can still be read later.

use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::sys;

/// How much of a log stays in memory. A cargo build that fails can print a lot;
/// the file keeps all of it, and this is what the pane can scroll.
const KEEP_LOGGED: usize = 512 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum JobState {
    Running,
    Done,
    Failed,
}

impl JobState {
    pub fn key(self) -> &'static str {
        match self {
            JobState::Running => "running",
            JobState::Done => "done",
            JobState::Failed => "failed",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            JobState::Running => "running",
            JobState::Done => "finished",
            JobState::Failed => "failed",
        }
    }
}

/// A file a job produced, with the three things a person checks: where it is,
/// how big, and its md5.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Artifact {
    pub label: String,
    pub path: String,
    pub size: u64,
    pub md5: String,
}

#[derive(Clone)]
pub struct Job {
    pub id: u64,
    pub kind: String,
    pub title: String,
    pub state: JobState,
    pub log: String,
    pub started: u64,
    pub ended: Option<u64>,
    pub artifact: Option<Artifact>,
    pub progress: Option<(u64, u64)>,
    pub message: String,
    /// The command lines this job ran, in order, so the Console pane can show
    /// exactly what to type in a terminal.
    pub commands: Vec<String>,
}

/// The first character boundary at or after `at`. Cutting a `String` inside a
/// multibyte character panics, and a tool's output is not ours to assume is
/// ASCII: a localized diagnostic or a path with an accent is enough.
fn boundary(text: &str, mut at: usize) -> usize {
    while at < text.len() && !text.is_char_boundary(at) {
        at += 1;
    }
    at
}

impl Job {
    /// The last `limit` bytes of the log, cut at a line boundary.
    pub fn tail(&self, limit: usize) -> &str {
        if self.log.len() <= limit {
            return &self.log;
        }
        let cut = boundary(&self.log, self.log.len() - limit);
        match self.log[cut..].find('\n') {
            Some(at) => &self.log[cut + at + 1..],
            None => &self.log[cut..],
        }
    }
}

struct Shared {
    job: Mutex<Job>,
    file: Mutex<Option<File>>,
}

/// The handle a job's own thread writes through.
#[derive(Clone)]
pub struct JobHandle {
    pub id: u64,
    shared: Arc<Shared>,
}

impl JobHandle {
    pub fn line(&self, text: &str) {
        if let Ok(mut job) = self.shared.job.lock() {
            job.log.push_str(text.trim_end_matches(['\r', '\n']));
            job.log.push('\n');
            if job.log.len() > KEEP_LOGGED {
                let cut = boundary(&job.log, job.log.len() - KEEP_LOGGED);
                if let Some(at) = job.log[cut..].find('\n') {
                    job.log.drain(..cut + at + 1);
                }
            }
        }
        if let Ok(mut file) = self.shared.file.lock() {
            if let Some(file) = file.as_mut() {
                let _ = file.write_all(text.trim_end_matches(['\r', '\n']).as_bytes());
                let _ = file.write_all(b"\n");
                let _ = file.flush();
            }
        }
    }

    pub fn command(&self, command: &dyn Fn() -> String) {
        let text = command();
        if let Ok(mut job) = self.shared.job.lock() {
            job.commands.push(text.clone());
        }
        self.line(&format!("$ {text}"));
    }

    pub fn say(&self, message: &str) {
        if let Ok(mut job) = self.shared.job.lock() {
            job.message = message.to_string();
        }
    }

    pub fn ok(&self, artifact: Option<Artifact>) {
        if let Ok(mut job) = self.shared.job.lock() {
            job.state = JobState::Done;
            job.ended = Some(now());
            job.progress = None;
            job.artifact = artifact;
            if job.message.is_empty() {
                job.message = "finished".into();
            }
        }
    }

    pub fn fail(&self, message: &str) {
        self.line(&format!("error: {message}"));
        if let Ok(mut job) = self.shared.job.lock() {
            job.state = JobState::Failed;
            job.ended = Some(now());
            job.progress = None;
            job.message = message.to_string();
        }
    }

    /// Runs a command, streaming both streams into this job's log.
    pub fn run(&self, mut command: Command) -> Result<ExitStatus, String> {
        let shown = command_text(&command);
        command
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .stdin(Stdio::null());
        sys::hide_window(&mut command);
        self.command(&|| shown.clone());
        let mut child = command
            .spawn()
            .map_err(|error| format!("{shown}: {error}"))?;
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let first = stdout.map(|stream| {
            let handle = self.clone();
            std::thread::spawn(move || pump(stream, handle))
        });
        let second = stderr.map(|stream| {
            let handle = self.clone();
            std::thread::spawn(move || pump(stream, handle))
        });
        if let Some(thread) = first {
            let _ = thread.join();
        }
        if let Some(thread) = second {
            let _ = thread.join();
        }
        child.wait().map_err(|error| format!("{shown}: {error}"))
    }

    /// The same, with something on standard input: `sdkmanager` asks for a
    /// licence, and a job answers from a file rather than from a prompt nobody
    /// is looking at.
    pub fn run_input(&self, mut command: Command, stdin: Stdio) -> Result<ExitStatus, String> {
        let shown = command_text(&command);
        command
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .stdin(stdin);
        sys::hide_window(&mut command);
        self.command(&|| shown.clone());
        let mut child = command
            .spawn()
            .map_err(|error| format!("{shown}: {error}"))?;
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let first = stdout.map(|stream| {
            let handle = self.clone();
            std::thread::spawn(move || pump(stream, handle))
        });
        let second = stderr.map(|stream| {
            let handle = self.clone();
            std::thread::spawn(move || pump(stream, handle))
        });
        if let Some(thread) = first {
            let _ = thread.join();
        }
        if let Some(thread) = second {
            let _ = thread.join();
        }
        child.wait().map_err(|error| format!("{shown}: {error}"))
    }
}

/// What a command line looks like in a log: enough to repeat it by hand.
pub fn command_text(command: &Command) -> String {
    let mut parts = vec![command.get_program().to_string_lossy().to_string()];
    for argument in command.get_args() {
        let argument = argument.to_string_lossy().to_string();
        if argument.contains(' ') || argument.contains('"') {
            parts.push(format!("\"{}\"", argument.replace('"', "\\\"")));
        } else {
            parts.push(argument);
        }
    }
    parts.join(" ")
}

fn pump(mut stream: impl Read + Send + 'static, handle: JobHandle) {
    let mut buffer = [0u8; 8192];
    let mut pending = String::new();
    loop {
        match stream.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => {
                pending.push_str(&String::from_utf8_lossy(&buffer[..read]));
                while let Some(at) = pending.find('\n') {
                    let line: String = pending.drain(..=at).collect();
                    handle.line(line.trim_end_matches(['\r', '\n']));
                }
            }
            Err(_) => break,
        }
    }
    if !pending.is_empty() {
        handle.line(&pending);
    }
}

pub struct Jobs {
    next: AtomicU64,
    shared: Mutex<Vec<Arc<Shared>>>,
}

impl Jobs {
    pub fn new() -> Self {
        Jobs {
            next: AtomicU64::new(1),
            shared: Mutex::new(Vec::new()),
        }
    }

    pub fn start(&self, kind: &str, title: &str) -> JobHandle {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let log_path = log_path(id, kind);
        if let Some(parent) = log_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let file = File::create(&log_path).ok();
        let shared = Arc::new(Shared {
            job: Mutex::new(Job {
                id,
                kind: kind.to_string(),
                title: title.to_string(),
                state: JobState::Running,
                log: String::new(),
                started: now(),
                ended: None,
                artifact: None,
                progress: None,
                message: String::new(),
                commands: Vec::new(),
            }),
            file: Mutex::new(file),
        });
        if let Ok(mut jobs) = self.shared.lock() {
            jobs.push(shared.clone());
        }
        JobHandle { id, shared }
    }

    pub fn get(&self, id: u64) -> Option<Job> {
        let jobs = self.shared.lock().ok()?;
        for shared in jobs.iter() {
            if let Ok(job) = shared.job.lock() {
                if job.id == id {
                    return Some(job.clone());
                }
            }
        }
        None
    }

    /// The newest `count` jobs, newest first.
    pub fn recent(&self, count: usize) -> Vec<Job> {
        let Ok(jobs) = self.shared.lock() else {
            return Vec::new();
        };
        jobs.iter()
            .rev()
            .take(count)
            .filter_map(|shared| shared.job.lock().ok().map(|job| job.clone()))
            .collect()
    }

    pub fn latest(&self) -> Option<Job> {
        self.recent(1).into_iter().next()
    }

    /// The newest job whose kind is one of `kinds`, for a pane that shows its own
    /// history rather than everything the tool has ever run.
    pub fn latest_of(&self, kinds: &[&str]) -> Option<Job> {
        self.recent(64)
            .into_iter()
            .find(|job| kinds.contains(&job.kind.as_str()))
    }

    pub fn running(&self) -> bool {
        self.recent(64)
            .into_iter()
            .any(|job| job.state == JobState::Running)
    }
}

pub fn log_path(id: u64, kind: &str) -> PathBuf {
    let safe: String = kind
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '-' {
                character
            } else {
                '-'
            }
        })
        .collect();
    // The id alone restarts at one every time the window opens, so `job-1-apk.log`
    // would be truncated by the next session's first build; the pid and the second
    // this process started say which session a log belongs to.
    let (pid, started) = session();
    sys::logs_dir().join(format!("job-{started}-{pid}-{id}-{safe}.log"))
}

static SESSION_STARTED: AtomicU64 = AtomicU64::new(0);

/// This process's pid and the second it first asked for a log path.
fn session() -> (u32, u64) {
    let started = match SESSION_STARTED.load(Ordering::Relaxed) {
        0 => {
            let started = now();
            SESSION_STARTED.store(started, Ordering::Relaxed);
            started
        }
        started => started,
    };
    (std::process::id(), started)
}

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_is_shown_with_its_quotes() {
        let mut command = Command::new("cargo");
        command.args(["test", "-p", "victory"]);
        assert_eq!(command_text(&command), "cargo test -p victory");
        let mut command = Command::new("x");
        command.arg("a b");
        assert_eq!(command_text(&command), "x \"a b\"");
    }

    #[test]
    fn a_job_keeps_its_state_its_log_and_its_artifact() {
        let jobs = Jobs::new();
        let handle = jobs.start("test", "a test job");
        handle.line("one");
        handle.line("two");
        handle.ok(Some(Artifact {
            label: "apk".into(),
            path: "/tmp/x.apk".into(),
            size: 10,
            md5: "abc".into(),
        }));
        let job = jobs.get(handle.id).unwrap();
        assert_eq!(job.state, JobState::Done);
        assert_eq!(job.log, "one\ntwo\n");
        assert_eq!(job.artifact.unwrap().md5, "abc");
    }

    #[test]
    fn a_tail_is_cut_at_a_line_boundary() {
        let mut job = jobs_one();
        job.log = "aaaa\nbbbb\ncccc\n".into();
        assert_eq!(job.tail(100), "aaaa\nbbbb\ncccc\n");
        assert_eq!(job.tail(6), "cccc\n");
    }

    fn jobs_one() -> Job {
        let jobs = Jobs::new();
        let handle = jobs.start("x", "x");
        jobs.get(handle.id).unwrap()
    }

    #[test]
    fn a_tail_is_cut_at_a_character_boundary() {
        let mut job = jobs_one();
        // Two bytes each, so a cut measured in bytes lands inside a character.
        job.log = "é".repeat(10);
        let tail = job.tail(5);
        assert!(job.log.ends_with(tail), "{tail:?}");
        assert!(!tail.is_empty());
    }

    #[test]
    fn a_log_past_the_cap_is_cut_at_a_character_boundary() {
        let jobs = Jobs::new();
        let handle = jobs.start("test", "a large job");
        let chunk = "é".repeat(KEEP_LOGGED / 4);
        for _ in 0..8 {
            handle.line(&chunk);
        }
        let job = jobs.get(handle.id).unwrap();
        assert!(job.log.len() <= KEEP_LOGGED + chunk.len() * 2, "{}", job.log.len());
    }

    #[test]
    fn a_log_path_names_the_session_and_the_job() {
        let path = log_path(1, "apk").display().to_string();
        assert!(path.ends_with("-1-apk.log"), "{path}");
        assert!(!path.ends_with("job-1-apk.log"), "{path}");
        assert!(path.contains(&std::process::id().to_string()), "{path}");
    }

    #[test]
    fn the_newest_of_a_kind_is_the_one_a_pane_shows() {
        let jobs = Jobs::new();
        jobs.start("install", "first");
        jobs.start("apk", "the build");
        jobs.start("install", "second");
        assert_eq!(jobs.latest_of(&["apk"]).unwrap().title, "the build");
        assert_eq!(jobs.latest_of(&["install"]).unwrap().title, "second");
        assert!(jobs.latest_of(&["nope"]).is_none());
    }

    #[test]
    fn a_failed_job_names_why() {
        let jobs = Jobs::new();
        let handle = jobs.start("test", "a failing job");
        handle.fail("no such checkout");
        let job = jobs.get(handle.id).unwrap();
        assert_eq!(job.state, JobState::Failed);
        assert_eq!(job.message, "no such checkout");
        assert!(job.log.contains("error: no such checkout"));
    }
}
