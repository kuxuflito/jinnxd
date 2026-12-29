//! Bounded native log targets with level and class filtering and ordered flush.
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Write},
    path::PathBuf,
    sync::{
        Arc, Mutex, OnceLock, RwLock, Weak,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Level {
    Debug,
    Info,
    Warning,
    Error,
    Guest,
    AccessLog,
    NetLog,
    Stub,
    Trace,
    Notice,
}
impl Level {
    fn letter(self) -> char {
        match self {
            Self::Debug => 'D',
            Self::Info => 'I',
            Self::Warning => 'W',
            Self::Error => 'E',
            Self::Guest => 'G',
            Self::AccessLog => 'A',
            Self::NetLog => 'N',
            Self::Stub => 'S',
            Self::Trace => 'T',
            Self::Notice => 'N',
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LogOptions {
    pub enabled_levels: BTreeSet<Level>,
    pub filtered_classes: BTreeSet<String>,
    pub console: bool,
    pub file_directory: Option<PathBuf>,
    pub redact_home: Option<PathBuf>,
}
impl Default for LogOptions {
    fn default() -> Self {
        Self {
            enabled_levels: [
                Level::Info,
                Level::Warning,
                Level::Error,
                Level::Guest,
                Level::Stub,
            ]
            .into(),
            filtered_classes: BTreeSet::new(),
            console: true,
            file_directory: None,
            redact_home: std::env::home_dir(),
        }
    }
}
#[derive(Clone)]
struct Failure {
    kind: io::ErrorKind,
    message: String,
}
impl Failure {
    fn error(&self) -> io::Error {
        io::Error::new(self.kind, self.message.clone())
    }
}
enum Command {
    Line(String),
    Flush(SyncSender<()>),
    Shutdown,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum ConsoleStream {
    Stdout,
    Stderr,
}

#[derive(PartialEq, Eq)]
enum Output {
    Console(ConsoleStream),
    File(PathBuf),
}
struct Target {
    output: Output,
    sender: SyncSender<Command>,
    /// Taken when the target closes.
    worker: Mutex<Option<JoinHandle<()>>>,
}
impl Target {
    /// A file target waits for room in its queue; the console drops lines.
    fn blocking(&self) -> bool {
        matches!(self.output, Output::File(_))
    }
    /// Writes the target's footer and waits for its writer to end.
    fn close(&self) -> io::Result<()> {
        drop(self.sender.send(Command::Shutdown));
        match self.worker.lock().unwrap().take().map(JoinHandle::join) {
            Some(Err(_)) => Err(io::Error::other("log writer panicked")),
            _ => Ok(()),
        }
    }
}
/// The options and targets change together when a game starts with its own
/// logging settings, while every thread logs; both are read on each event.
struct Shared {
    console_stream: ConsoleStream,
    options: RwLock<LogOptions>,
    epoch: Instant,
    targets: RwLock<Vec<Target>>,
    failure: Arc<Mutex<Option<Failure>>>,
}
#[derive(Clone)]
pub struct LogHandle {
    shared: Arc<Shared>,
}
pub struct Logger {
    handle: LogHandle,
    closed: bool,
}
impl Logger {
    /// One process-wide native bridge retains only weak log target ownership.
    /// Dropping this guard removes this session even when handles survive it.
    pub fn install_host_bridge(&self) -> io::Result<HostLogGuard> {
        static INSTALLED: OnceLock<std::result::Result<(), log::SetLoggerError>> = OnceLock::new();
        if let Err(error) = INSTALLED.get_or_init(|| log::set_logger(&HOST_BRIDGE)) {
            return Err(io::Error::other(error.to_string()));
        }
        let id = HOST_BRIDGE.next.fetch_add(1, Ordering::Relaxed);
        let mut targets = HOST_BRIDGE.targets.write().unwrap();
        targets.retain(|(_, target)| target.strong_count() != 0);
        targets.push((id, Arc::downgrade(&self.handle.shared)));
        HostBridge::set_max_level(&targets);
        Ok(HostLogGuard { id })
    }
    pub fn new(options: LogOptions) -> io::Result<Self> {
        Self::with_console(options, ConsoleStream::Stdout)
    }

    /// Sends default console diagnostics to standard error.
    pub fn stderr() -> io::Result<Self> {
        Self::with_console(LogOptions::default(), ConsoleStream::Stderr)
    }

    fn with_console(options: LogOptions, console_stream: ConsoleStream) -> io::Result<Self> {
        let failure = Arc::new(Mutex::new(None));
        let mut targets = Vec::new();
        if options.console {
            targets.push(spawn_target(
                Output::Console(console_stream),
                failure.clone(),
            )?);
        }
        if let Some(directory) = &options.file_directory {
            match spawn_target(Output::File(directory.clone()), failure.clone()) {
                Ok(target) => targets.push(target),
                Err(error) => {
                    for target in &targets {
                        drop(target.close());
                    }
                    return Err(error);
                }
            }
        }
        Ok(Self {
            handle: LogHandle {
                shared: Arc::new(Shared {
                    console_stream,
                    options: RwLock::new(options),
                    epoch: Instant::now(),
                    targets: RwLock::new(targets),
                    failure,
                }),
            },
            closed: false,
        })
    }
    pub fn handle(&self) -> LogHandle {
        self.handle.clone()
    }
    pub fn flush(&self) -> io::Result<()> {
        self.handle.flush()
    }
    pub fn shutdown(&mut self) -> io::Result<()> {
        if !self.closed {
            self.closed = true;
            for target in self.handle.shared.targets.read().unwrap().iter() {
                if let Err(error) = target.close() {
                    self.handle.fail(error);
                }
            }
        }
        self.handle.check_failure()
    }
}
pub struct HostLogGuard {
    id: u64,
}
impl Drop for HostLogGuard {
    fn drop(&mut self) {
        let mut targets = HOST_BRIDGE.targets.write().unwrap();
        targets.retain(|(id, target)| *id != self.id && target.strong_count() != 0);
        HostBridge::set_max_level(&targets);
    }
}
struct HostBridge {
    next: AtomicU64,
    targets: RwLock<Vec<(u64, Weak<Shared>)>>,
}
static HOST_BRIDGE: HostBridge = HostBridge {
    next: AtomicU64::new(0),
    targets: RwLock::new(Vec::new()),
};
impl HostBridge {
    /// The newest live session receives native events.
    fn handle(&self) -> Option<LogHandle> {
        Self::newest(&self.targets.read().unwrap())
    }
    /// Follows a session whose levels changed.
    fn refresh(&self) {
        Self::set_max_level(&self.targets.read().unwrap());
    }
    fn newest(targets: &[(u64, Weak<Shared>)]) -> Option<LogHandle> {
        targets
            .iter()
            .rev()
            .find_map(|(_, target)| target.upgrade())
            .map(|shared| LogHandle { shared })
    }
    /// `log` skips disabled events, including their argument evaluation,
    /// above its max level. It is the highest level any live session enables:
    /// events fall back to an older session when the newest one's state is
    /// gone, and `enabled` still filters per session.
    fn set_max_level(targets: &[(u64, Weak<Shared>)]) {
        let level = targets
            .iter()
            .filter_map(|(_, target)| target.upgrade())
            .map(|shared| LogHandle { shared })
            .filter_map(|handle| {
                handle
                    .enabled_levels()
                    .into_iter()
                    .chain([Level::Notice])
                    .map(native_level)
                    .max()
            })
            .max()
            .unwrap_or(log::LevelFilter::Off);
        log::set_max_level(level);
    }
}
/// The `log` level native code emits each [`Level`] at (see
/// [`host_level_class`]); levels without a native emitter map to `Off`.
fn native_level(level: Level) -> log::LevelFilter {
    match level {
        Level::Error => log::LevelFilter::Error,
        Level::Warning | Level::Stub => log::LevelFilter::Warn,
        Level::Info | Level::NetLog | Level::Guest => log::LevelFilter::Info,
        Level::Debug => log::LevelFilter::Debug,
        Level::Trace => log::LevelFilter::Trace,
        Level::Notice => log::LevelFilter::Error,
        Level::AccessLog => log::LevelFilter::Off,
    }
}
impl log::Log for HostBridge {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        self.handle().is_some_and(|handle| {
            let (level, class, _) = host_level_class(metadata.level(), metadata.target());
            handle.enabled(level, class)
        })
    }
    fn log(&self, record: &log::Record<'_>) {
        let (level, class, print_msg) = host_level_class(record.level(), record.target());
        if let Some(handle) = self.handle()
            && handle.enabled(level, class)
        {
            let message = record.args().to_string();
            let (caller, message) = if print_msg {
                ("", message.as_str())
            } else {
                split_caller(&message)
            };
            handle.log(level, class, caller, message);
        }
    }
    fn flush(&self) {
        if let Some(handle) = self.handle() {
            // The log facade cannot return errors; explicit logger flush can.
            drop(handle.flush());
        }
    }
}
/// Native messages start with their caller (`"<caller>: <text>"`), so the line
/// reads `"{class} {caller}: {text}"`. A message without a one-word caller is
/// written without one.
fn split_caller(message: &str) -> (&str, &str) {
    match message.split_once(": ") {
        Some((caller, text)) if !caller.is_empty() && !caller.contains(char::is_whitespace) => {
            (caller, text)
        }
        _ => ("", message),
    }
}
/// `Stub::<class>`, `NetLog::<class>`, `Guest::<class>` and `Notice::<class>`
/// select the separate Stub, NetLog, Guest and always-enabled Notice levels
/// (emitted at `warn`, `info`, `info` and `error`). A `Msg::` prefix on the
/// class marks caller-less events (the third value).
fn host_level_class(level: log::Level, target: &str) -> (Level, &str, bool) {
    let (level, target) = if let Some(rest) = target.strip_prefix("Stub::") {
        (Level::Stub, rest)
    } else if let Some(rest) = target.strip_prefix("NetLog::") {
        (Level::NetLog, rest)
    } else if let Some(rest) = target.strip_prefix("Guest::") {
        (Level::Guest, rest)
    } else if let Some(rest) = target.strip_prefix("Notice::") {
        (Level::Notice, rest)
    } else {
        (host_level(level), target)
    };
    if let Some(class) = target.strip_prefix("Msg::") {
        return (level, class, true);
    }
    let class = if target.starts_with("jinnxd_services::nfc") {
        "ServiceNfc"
    } else if target.starts_with("jinnxd_services::filesystem") {
        "ServiceFs"
    } else if target.starts_with("jinnxd_services::applet") {
        "ServiceAm"
    } else if target.starts_with("jinnxd_kernel") {
        "Kernel"
    } else if target.starts_with("jinnxd_cpu") {
        "Cpu"
    } else if target.starts_with("jinnxd_gpu") || target.starts_with("jinnxd_vulkan") {
        "Gpu"
    } else if target.starts_with("jinnxd_audio") {
        "Audio"
    } else {
        target
    };
    (level, class, false)
}
fn host_level(level: log::Level) -> Level {
    match level {
        log::Level::Error => Level::Error,
        log::Level::Warn => Level::Warning,
        log::Level::Info => Level::Info,
        log::Level::Debug => Level::Debug,
        log::Level::Trace => Level::Trace,
    }
}
impl Drop for Logger {
    fn drop(&mut self) {
        // Explicit shutdown returns errors; Drop remains best effort.
        drop(self.shutdown());
    }
}
impl LogHandle {
    /// Configurable log levels, excluding the always-enabled Notice level.
    pub(crate) fn enabled_levels(&self) -> Vec<Level> {
        let options = self.shared.options.read().unwrap();
        options
            .enabled_levels
            .iter()
            .copied()
            .filter(|level| *level != Level::Notice)
            .collect()
    }
    pub fn enabled(&self, level: Level, class: &str) -> bool {
        let options = self.shared.options.read().unwrap();
        (level == Level::Notice || options.enabled_levels.contains(&level))
            && (options.filtered_classes.is_empty() || options.filtered_classes.contains(class))
    }
    /// Logs from now on with `options`, as a game's own logging settings
    /// ask when it starts: the levels, classes and home redaction change at
    /// once; the console starts or stops; a log file in an unchanged folder
    /// stays open, another folder starts a new file. A file that cannot be
    /// opened leaves file logging off and is the error.
    pub fn reconfigure(&self, options: LogOptions) -> io::Result<()> {
        let wanted = |output: &Output| match output {
            Output::Console(_) => options.console,
            Output::File(directory) => options.file_directory.as_ref() == Some(directory),
        };
        let mut targets = self.shared.targets.write().unwrap();
        let (kept, closed): (Vec<_>, Vec<_>) =
            targets.drain(..).partition(|target| wanted(&target.output));
        *targets = kept;
        let mut result = closed.iter().try_for_each(Target::close);
        let console = Output::Console(self.shared.console_stream);
        let has_console = targets.iter().any(|target| target.output == console);
        if options.console && !has_console {
            let started = spawn_target(console, self.shared.failure.clone());
            result = result.and(started.map(|target| targets.push(target)));
        }
        if let Some(directory) = &options.file_directory
            && !targets
                .iter()
                .any(|target| target.output == Output::File(directory.clone()))
        {
            let started =
                spawn_target(Output::File(directory.clone()), self.shared.failure.clone());
            result = result.and(started.map(|target| targets.push(target)));
        }
        drop(targets);
        *self.shared.options.write().unwrap() = options;
        HOST_BRIDGE.refresh();
        result
    }
    pub fn log(&self, level: Level, class: &str, caller: &str, message: &str) {
        if !self.enabled(level, class) {
            return;
        }
        let thread = thread::current();
        let mut message = message.to_owned();
        if let Some(home) = &self.shared.options.read().unwrap().redact_home
            && let Some(home_text) = home.to_str().filter(|s| !s.is_empty())
        {
            let redacted = home.parent().unwrap_or(home).join("[redacted]");
            message = message.replace(home_text, &redacted.to_string_lossy());
        }
        let elapsed = self.shared.epoch.elapsed();
        let line = format!(
            "{} |{}| {}{class} {caller}: {message}",
            clock(elapsed),
            level.letter(),
            thread.name().map(|s| format!("{s} ")).unwrap_or_default()
        );
        for target in self.shared.targets.read().unwrap().iter() {
            if target.blocking() {
                if target.sender.send(Command::Line(line.clone())).is_err() {
                    self.fail(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "log writer closed",
                    ));
                }
            } else {
                // A full console queue discards the message rather than block.
                drop(target.sender.try_send(Command::Line(line.clone())));
            }
        }
    }
    pub fn flush(&self) -> io::Result<()> {
        for target in self.shared.targets.read().unwrap().iter() {
            let (signal, wait) = mpsc::sync_channel(0);
            target
                .sender
                .send(Command::Flush(signal))
                .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "log writer closed"))?;
            wait.recv()
                .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "log writer closed"))?;
        }
        self.check_failure()
    }
    fn fail(&self, error: io::Error) {
        record_failure(&self.shared.failure, error);
    }
    fn check_failure(&self) -> io::Result<()> {
        self.shared
            .failure
            .lock()
            .unwrap()
            .as_ref()
            .map_or(Ok(()), |failure| Err(failure.error()))
    }
    pub fn guest_sink(&self) -> jinnxd_services::system::logging::LogSink {
        let handle = self.clone();
        // Guest log packets are printed in their display form.
        Arc::new(move |event| handle.log(Level::Guest, "ServiceLm", "Log", &event.to_string()))
    }
    pub fn access_log_sink(&self) -> jinnxd_services::filesystem::FsAccessLogSink {
        let handle = self.clone();
        // Access log lines have no caller.
        Arc::new(move |message| handle.log(Level::AccessLog, "ServiceFs", "", message))
    }
    pub fn play_report_sink(&self) -> jinnxd_services::system::prepo::PlayReportSink {
        let handle = self.clone();
        Arc::new(move |report| {
            handle.log(
                Level::Info,
                "ServicePrepo",
                "ProcessPlayReport",
                &report.to_string(),
            )
        })
    }
    pub fn fatal_sink(&self) -> jinnxd_services::system::fatal::FatalSink {
        let handle = self.clone();
        Arc::new(move |message| {
            handle.log(
                Level::Info,
                "ServiceFatal",
                "ThrowFatalWithCpuContextImpl",
                message,
            )
        })
    }
}
fn clock(time: Duration) -> String {
    let secs = time.as_secs();
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        secs / 3600 % 24,
        secs / 60 % 60,
        secs % 60,
        time.subsec_millis()
    )
}
fn prepare_file(directory: &std::path::Path) -> io::Result<File> {
    fs::create_dir_all(directory)?;
    let mut logs = fs::read_dir(directory)?
        .filter_map(Result::ok)
        .filter(|e| {
            e.path().extension().is_some_and(|s| s == "log")
                && e.file_type().is_ok_and(|t| t.is_file())
        })
        .collect::<Vec<_>>();
    logs.sort_by_key(|e| {
        e.metadata()
            .ok()
            .and_then(|m| m.created().or_else(|_| m.modified()).ok())
    });
    let remove = logs.len().saturating_sub(2);
    for old in logs.into_iter().take(remove) {
        fs::remove_file(old.path())?;
    }
    let path = directory.join(format!(
        "jinnxd_{}_{}.log",
        env!("CARGO_PKG_VERSION"),
        chrono::Local::now().format("%Y-%m-%d_%H-%M-%S")
    ));
    let file = OpenOptions::new().create(true).append(true).open(&path)?;
    Ok(file)
}
fn spawn_target(output: Output, failure: Arc<Mutex<Option<Failure>>>) -> io::Result<Target> {
    let (sender, receiver) = mpsc::sync_channel(1000);
    let (writer, name, footer): (Box<dyn Write + Send>, _, _) = match &output {
        Output::Console(ConsoleStream::Stdout) => (Box::new(io::stdout()), "Log.Console", false),
        Output::Console(ConsoleStream::Stderr) => (Box::new(io::stderr()), "Log.Console", false),
        Output::File(directory) => (
            Box::new(BufWriter::new(prepare_file(directory)?)),
            "Log.File",
            true,
        ),
    };
    let worker = thread::Builder::new()
        .name(name.into())
        .spawn(move || write_loop(writer, receiver, footer, failure))?;
    Ok(Target {
        output,
        sender,
        worker: Mutex::new(Some(worker)),
    })
}
fn write_loop(
    mut writer: Box<dyn Write + Send>,
    receiver: Receiver<Command>,
    footer: bool,
    failure: Arc<Mutex<Option<Failure>>>,
) {
    while let Ok(command) = receiver.recv() {
        match command {
            Command::Line(line) => {
                if let Err(error) = writeln!(writer, "{line}").and_then(|_| writer.flush()) {
                    record_failure(&failure, error);
                }
            }
            Command::Flush(signal) => {
                if let Err(error) = writer.flush() {
                    record_failure(&failure, error);
                }
                // A flush caller may have disconnected before its acknowledgement.
                signal.send(()).unwrap_or(());
            }
            Command::Shutdown => {
                if footer && let Err(error) = writeln!(writer, "---- End of Log ----") {
                    record_failure(&failure, error);
                }
                if let Err(error) = writer.flush() {
                    record_failure(&failure, error);
                }
                return;
            }
        }
    }
}
fn record_failure(failure: &Mutex<Option<Failure>>, error: io::Error) {
    failure.lock().unwrap().get_or_insert(Failure {
        kind: error.kind(),
        message: error.to_string(),
    });
}
