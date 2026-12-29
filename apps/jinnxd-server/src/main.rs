#![forbid(unsafe_code)]

mod access;
mod admin_library;
mod admin_page;
mod admin_preparation;
mod artifacts;
mod cache_diagnostics;
mod catalog;
mod html;
mod http;
mod jobs;
mod listener;
mod pairing;
mod prepare;
mod saves;
mod worker;

use jinnxd_diagnostics::logging::{LogOptions, Logger};
use std::{ffi::OsString, io, net::SocketAddr, path::PathBuf, process::ExitCode};

const USAGE: &str = "Usage: jinnxd-server [--data-directory PATH] COMMAND\n\
    Commands\n\
      add PACKAGE [--base-only | --update PACKAGE] [--dlc PACKAGE ...]\n\
      pair [--profile PROFILE] [--device-saves] [--library-upload]\n\
           [--contribute-profiles] [--contribute-shaders] [--build-worker]\n\
      requests\n\
      approve REQUEST [--profile PROFILE] [--device-saves] [--library-upload]\n\
           [--contribute-profiles] [--contribute-shaders] [--build-worker]\n\
      deny REQUEST\n\
      admin-page [--bind ADDRESS] [--certificate PATH]\n\
      fingerprint CERTIFICATE\n\
      imports\n\
      revoke  (reads the token from standard input)\n\
      revoke-request REQUEST\n\
      prepare RELEASE [--emulator PATH] [--config PATH] [--cpu | --shaders]\n\
      queue RELEASE TARGET_JSON\n\
      jobs\n\
      cancel JOB\n\
      work ENDPOINT [--fingerprint SHA256] [--emulator PATH] [--config PATH] [--watch]\n\
      serve [--bind ADDRESS] [--certificate PATH --key PATH]\n\
            [--hostname NAME.local] [--name NAME]";

fn main() -> io::Result<ExitCode> {
    match run(std::env::args_os().skip(1).collect()) {
        Ok(()) => Ok(ExitCode::SUCCESS),
        Err(error) => {
            let mut logs = Logger::stderr()?;
            let _bridge = logs.install_host_bridge()?;
            log::error!(target: "Server", "{error}");
            logs.shutdown()?;
            Ok(ExitCode::FAILURE)
        }
    }
}

fn run(mut args: Vec<OsString>) -> Result<(), Box<dyn std::error::Error>> {
    let directory = if args.first().is_some_and(|arg| arg == "--data-directory") {
        if args.len() < 2 {
            return Err("--data-directory requires a path".into());
        }
        let path = PathBuf::from(args.remove(1));
        args.remove(0);
        path
    } else {
        PathBuf::from("jinnxd-server-data")
    };
    let log_options = match args.first().and_then(|item| item.to_str()) {
        Some("serve" | "add" | "work") => Some(LogOptions {
            console: false,
            file_directory: Some(directory.join("logs")),
            ..LogOptions::default()
        }),
        Some("admin-page") => Some(LogOptions::default()),
        _ => None,
    };
    let mut logs = log_options.map(Logger::new).transpose()?;
    let bridge = logs
        .as_ref()
        .map(|logs| logs.install_host_bridge())
        .transpose()?;
    match args.first().and_then(|item| item.to_str()) {
        Some("add") => {
            let catalog = catalog::Catalog::new(directory);
            let (package, options) = import_options(&args[1..])?;
            for release in catalog.import(&package, &options)? {
                println!("{}  {}  {}", release.id, release.name, release.version);
            }
        }
        Some("pair") => {
            let grant = grant_options(&args[1..])?;
            println!("{}", access::Access::new(&directory).grant(&grant)?);
        }
        Some("requests") if args.len() == 1 => {
            for request in pairing::Requests::new(&directory).list()? {
                println!("{request}");
            }
        }
        Some("approve") => {
            let request = request_id(&args)?;
            let id = pairing::Requests::new(&directory).approve(
                request,
                &access::Access::new(&directory),
                &grant_options(&args[2..])?,
            )?;
            println!("{id}");
        }
        Some("deny") if args.len() == 2 => {
            pairing::Requests::new(&directory).deny(request_id(&args)?)?;
        }
        Some("fingerprint") if args.len() == 2 => {
            println!(
                "{}",
                http::certificate_fingerprint(std::path::Path::new(&args[1]))?
            );
        }
        Some("revoke") if args.len() == 1 => {
            let mut token = String::new();
            io::stdin().read_line(&mut token)?;
            access::Access::new(&directory).revoke(&token.trim().parse()?)?;
        }
        Some("revoke-request") if args.len() == 2 => {
            let access = access::Access::new(&directory);
            access.revoke(&access.approval_token(&request_id(&args)?.parse()?)?)?;
        }
        Some("serve") => {
            let options = serve_options(&args[1..])?;
            server_runtime()?.block_on(http::serve(
                directory,
                options.address,
                options.tls,
                options.announcement,
            ))?;
        }
        Some("admin-page") => {
            let options = admin_page::Options::parse(&args[1..])?;
            server_runtime()?.block_on(admin_page::serve(directory, options))?;
        }
        Some("prepare") => run_preparation(&directory, &args[1..])?,
        Some("queue" | "jobs" | "cancel") => preparation_jobs(&directory, &args)?,
        Some("work") => run_worker(directory, &args[1..])?,
        Some("imports") if args.len() == 1 => {
            let imports = directory.join("imports");
            if imports.is_dir() {
                for entry in std::fs::read_dir(imports)? {
                    let entry = entry?;
                    if entry.file_type()?.is_file()
                        && entry
                            .path()
                            .file_stem()
                            .and_then(|stem| stem.to_str())
                            .is_some_and(|stem| stem.parse::<jinnxd_local::ObjectId>().is_ok())
                    {
                        println!("{}", entry.path().display());
                    }
                }
            }
        }
        None | Some("--help" | "-h") => println!("{USAGE}"),
        _ => return Err(USAGE.into()),
    }
    drop(bridge);
    if let Some(logs) = &mut logs {
        logs.shutdown()?;
    }
    Ok(())
}

fn server_runtime() -> io::Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
}

fn preparation_jobs(
    directory: &std::path::Path,
    args: &[OsString],
) -> Result<(), Box<dyn std::error::Error>> {
    match args.first().and_then(|option| option.to_str()) {
        Some("queue") if args.len() == 3 => {
            let release = request_id(args)?.parse()?;
            let target = serde_json::from_reader(std::fs::File::open(&args[2])?)?;
            let id = jobs::Jobs::new(directory)
                .enqueue(jinnxd_local::PreparationJob { release, target })?;
            println!("{id}");
        }
        Some("jobs") if args.len() == 1 => {
            for (id, job) in jobs::Jobs::new(directory).list()? {
                println!("{id}  {}  {}", job.specification.release, job.phase.label());
                if let jobs::Phase::Failed(reason) = job.phase {
                    println!("  {reason}");
                }
            }
        }
        Some("cancel") if args.len() == 2 => {
            jobs::Jobs::new(directory).cancel(&request_id(args)?.parse()?)?;
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn request_id(args: &[OsString]) -> Result<&str, &'static str> {
    args.get(1)
        .and_then(|arg| arg.to_str())
        .ok_or("Expected a pairing request ID")
}

fn grant_options(args: &[OsString]) -> Result<access::Grant, Box<dyn std::error::Error>> {
    let mut grant = access::Grant::default();
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--profile") => {
                grant.profile = Some(
                    args.next()
                        .and_then(|value| value.to_str())
                        .ok_or("--profile requires a profile ID")?
                        .parse()?,
                );
            }
            Some("--device-saves") => grant.device_saves = true,
            Some("--library-upload") => grant.library_upload = true,
            Some("--contribute-profiles") => grant.contribute_profiles = true,
            Some("--contribute-shaders") => grant.contribute_shaders = true,
            Some("--build-worker") => grant.build_worker = true,
            _ => return Err(format!("unknown pairing option {}", flag.to_string_lossy()).into()),
        }
    }
    Ok(grant)
}

fn import_options(
    args: &[OsString],
) -> Result<(PathBuf, catalog::ImportOptions), Box<dyn std::error::Error>> {
    use catalog::ImportUpdate;

    let mut args = args.iter();
    let package = args.next().ok_or("add requires a game package")?.into();
    let mut options = catalog::ImportOptions::default();
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--base-only") if matches!(options.update, ImportUpdate::Bundled) => {
                options.update = ImportUpdate::BaseOnly;
            }
            Some("--update") if matches!(options.update, ImportUpdate::Bundled) => {
                options.update = ImportUpdate::External(
                    args.next().ok_or("--update requires a package")?.into(),
                );
            }
            Some("--dlc") => options
                .add_ons
                .push(args.next().ok_or("--dlc requires a package")?.into()),
            _ => {
                return Err(format!(
                    "unknown or conflicting import option {}",
                    flag.to_string_lossy()
                )
                .into());
            }
        }
    }
    Ok((package, options))
}

fn run_preparation(
    directory: &std::path::Path,
    args: &[OsString],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = args.iter();
    let id = args
        .next()
        .and_then(|value| value.to_str())
        .ok_or("prepare requires a release ID")?
        .parse()?;
    let mut emulator = prepare::Emulator {
        path: emulator_path()?,
        config: None,
    };
    let mut parts = prepare::Parts::Both;
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--emulator") => {
                emulator.path = args.next().ok_or("--emulator requires a path")?.into()
            }
            Some("--config") => {
                emulator.config = Some(args.next().ok_or("--config requires a path")?.into());
            }
            Some("--cpu") if matches!(parts, prepare::Parts::Both) => parts = prepare::Parts::Cpu,
            Some("--shaders") if matches!(parts, prepare::Parts::Both) => {
                parts = prepare::Parts::Shaders
            }
            _ => {
                return Err(format!(
                    "unknown or conflicting preparation option {}",
                    flag.to_string_lossy()
                )
                .into());
            }
        }
    }
    prepare::run(directory, &id, &emulator, parts)?;
    Ok(())
}

fn emulator_path() -> io::Result<PathBuf> {
    Ok(std::env::current_exe()?.with_file_name(format!("jinnxd{}", std::env::consts::EXE_SUFFIX)))
}

fn run_worker(directory: PathBuf, args: &[OsString]) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = args.iter();
    let endpoint = args
        .next()
        .and_then(|value| value.to_str())
        .ok_or("work requires a server endpoint")?;
    let mut emulator = prepare::Emulator {
        path: emulator_path()?,
        config: None,
    };
    let mut fingerprint = None;
    let mut watch = false;
    while let Some(option) = args.next() {
        match option.to_str() {
            Some("--emulator") => {
                emulator.path = args.next().ok_or("--emulator requires a path")?.into()
            }
            Some("--config") => {
                emulator.config = Some(args.next().ok_or("--config requires a path")?.into());
            }
            Some("--fingerprint") => {
                fingerprint = Some(
                    args.next()
                        .and_then(|value| value.to_str())
                        .ok_or("--fingerprint requires a SHA-256 digest")?
                        .parse()?,
                );
            }
            Some("--watch") => watch = true,
            _ => return Err(USAGE.into()),
        }
    }
    let mut token = String::new();
    io::stdin().read_line(&mut token)?;
    worker::Worker {
        data: directory,
        emulator,
        endpoint: endpoint.to_owned(),
        fingerprint,
        token: token.trim().parse()?,
    }
    .run(watch)
    .map_err(|error| -> Box<dyn std::error::Error> { error })
}

struct ServeOptions {
    address: SocketAddr,
    tls: Option<http::TlsFiles>,
    announcement: Option<http::Announcement>,
}

fn serve_options(args: &[OsString]) -> Result<ServeOptions, Box<dyn std::error::Error>> {
    let mut address = SocketAddr::from(([127, 0, 0, 1], 8787));
    let mut certificate = None;
    let mut key = None;
    let mut hostname = None;
    let mut name = None;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or("server options require values")?;
        match flag.to_str() {
            Some("--bind") => address = value.to_str().ok_or("invalid bind address")?.parse()?,
            Some("--certificate") => certificate = Some(PathBuf::from(value)),
            Some("--key") => key = Some(PathBuf::from(value)),
            Some("--hostname") => {
                hostname = Some(value.to_str().ok_or("invalid hostname")?.to_owned())
            }
            Some("--name") => name = Some(value.to_str().ok_or("invalid server name")?.to_owned()),
            _ => return Err(format!("unknown server option {}", flag.to_string_lossy()).into()),
        }
    }
    let tls = match (certificate, key) {
        (Some(certificate), Some(key)) => Some(http::TlsFiles { certificate, key }),
        (None, None) => None,
        _ => return Err("--certificate and --key must be supplied together".into()),
    };
    if hostname.is_some() && (address.ip().is_loopback() || tls.is_none()) {
        return Err("LAN discovery requires a LAN bind address and HTTPS".into());
    }
    let announcement = hostname.map(|hostname| http::Announcement {
        hostname,
        name: name.unwrap_or_else(|| "jinnxd".into()),
    });
    Ok(ServeOptions {
        address,
        tls,
        announcement,
    })
}
