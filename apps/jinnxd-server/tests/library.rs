use jinnxd_local::{
    CacheDiagnostics, CacheTarget, Client, ClientError, CpuCacheDiagnostics, Library, ObjectId,
    PAIRING_CODE_LENGTH, PairingStatus, PreparationJob, Release, SaveOwner, ShaderCacheDiagnostics,
    Update,
};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    process::{Child, Command},
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

const GAME: &[u8] = include_bytes!("../../../tests/guests/jit/client-normal.nro");
const BUNDLE: &[u8] = include_bytes!("../../../crates/jinnxd-content/tests/data/nup-bundle.nup");
const UPDATE: &[u8] = include_bytes!("../../../crates/jinnxd-content/tests/data/nup-update.nup");

fn server(directory: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_jinnxd-server"));
    command.arg("--data-directory").arg(directory);
    command
}

struct RunningServer(Child);

impl Drop for RunningServer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start_server(root: &Path) -> (RunningServer, String) {
    start_listener(root, "serve")
}

fn start_listener(root: &Path, subcommand: &str) -> (RunningServer, String) {
    let socket = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = socket.local_addr().unwrap();
    drop(socket);
    let running = RunningServer(
        server(root)
            .args([subcommand, "--bind", &address.to_string()])
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    while TcpStream::connect(address).is_err() {
        assert!(Instant::now() < deadline, "server did not listen");
        thread::sleep(Duration::from_millis(10));
    }
    (running, format!("http://{address}"))
}

fn fetch_library(client: &Client) -> Library {
    client.refresh_library(None).unwrap().unwrap().library
}

#[test]
fn loopback_listeners_require_a_loopback_host_and_port() {
    let scratch = tempfile::tempdir().unwrap();
    let (_server, api) = start_server(scratch.path());
    let (_admin, admin) = start_listener(scratch.path(), "admin-page");
    for (endpoint, route, success) in [(&api, "/v1/pairing", 401), (&admin, "/pairing", 200)] {
        let (_, port) = endpoint.rsplit_once(':').unwrap();
        for (host, expected) in [
            (format!("localhost:{port}"), success),
            (format!("127.0.0.2:{port}"), success),
            (format!("[::1]:{port}"), success),
            (format!("library.example:{port}"), 400),
            ("localhost:0".into(), 400),
        ] {
            assert_eq!(
                browser_request_with_host(endpoint, "GET", route, "none", "", &host).0,
                expected
            );
        }
    }
}

#[test]
fn browser_decisions_grant_only_the_approved_request() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    let (_server, endpoint) = start_server(root);
    let (_page, page) = start_listener(root, "admin-page");
    let credential = ObjectId::digest(b"browser pairing client");
    let client = Client::new(&endpoint, &credential).unwrap();
    let other = ObjectId::digest(b"second browser pairing client");
    let outsider = Client::new(&endpoint, &other).unwrap();
    assert_eq!(client.submit_pairing().unwrap(), PairingStatus::Pending);
    assert_eq!(outsider.submit_pairing().unwrap(), PairingStatus::Pending);

    let approve = format!(
        "/pairing/{}/approve",
        ObjectId::digest(credential.to_string().as_bytes())
    );
    let deny = format!(
        "/pairing/{}/deny",
        ObjectId::digest(other.to_string().as_bytes())
    );
    let (status, document) = browser_request(&page, "GET", "/pairing", "none");
    assert_eq!(status, 200);
    assert!(document.contains(&approve) && document.contains(&deny));
    assert_eq!(browser_request(&endpoint, "GET", "/pairing", "none").0, 404);
    assert_eq!(
        browser_request(&page, "POST", &approve, "cross-site").0,
        403
    );
    assert_eq!(client.pairing_status().unwrap(), PairingStatus::Pending);
    assert_eq!(browser_request(&page, "POST", &deny, "same-origin").0, 303);
    assert_eq!(outsider.pairing_status().unwrap(), PairingStatus::Expired);
    assert_eq!(
        browser_request(&page, "POST", &approve, "same-origin").0,
        303
    );
    let PairingStatus::Approved(token) = client.pairing_status().unwrap() else {
        panic!("browser approval must issue a credential");
    };
    assert!(
        Client::new(&endpoint, &token)
            .unwrap()
            .refresh_library(None)
            .is_ok()
    );
    assert_eq!(
        browser_request(&page, "POST", &approve, "same-origin").0,
        404
    );
}

fn browser_request(endpoint: &str, method: &str, path: &str, fetch_site: &str) -> (u16, String) {
    browser_request_with_body(endpoint, method, path, fetch_site, "")
}

fn browser_request_with_body(
    endpoint: &str,
    method: &str,
    path: &str,
    fetch_site: &str,
    body: &str,
) -> (u16, String) {
    let host = endpoint.strip_prefix("http://").unwrap();
    browser_request_with_host(endpoint, method, path, fetch_site, body, host)
}

fn browser_request_with_host(
    endpoint: &str,
    method: &str,
    path: &str,
    fetch_site: &str,
    body: &str,
    host: &str,
) -> (u16, String) {
    let address = endpoint.strip_prefix("http://").unwrap();
    let mut stream = TcpStream::connect(address).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\n\
         Host: {host}\r\n\
         Sec-Fetch-Site: {fetch_site}\r\n\
         Content-Type: application/x-www-form-urlencoded\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len(),
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, body.to_owned())
}

#[test]
fn browser_publishes_independent_update_and_dlc_choices() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path().join("server");
    let bundle = scratch.path().join("base.nup");
    fs::write(&bundle, BUNDLE).unwrap();
    let latest = publish_game(&root, &bundle, &[]);
    let token = server(&root).arg("pair").output().unwrap();
    let token = std::str::from_utf8(&token.stdout)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let (_server, endpoint) = start_server(&root);
    let (_page, page) = start_listener(&root, "admin-page");
    let client = Client::new(&endpoint, &token).unwrap();
    let release = client.release(&latest).unwrap();
    let path = format!("/library/{latest}");
    let (_, index) = browser_request(&page, "GET", "/library", "none");
    assert!(index.contains(&format!("href=\"{path}#release-content\"")));
    let (status, page_html) = browser_request(&page, "GET", &path, "none");
    assert_eq!(status, 200);
    let versions = page_html
        .split('<')
        .filter_map(|tag| tag.strip_prefix("input type=\"radio\" name=\"update\" value=\""))
        .filter_map(|tag| tag.split_once('"'))
        .collect::<Vec<_>>();
    assert!(versions.iter().any(|(value, _)| *value == "base"));
    assert_eq!(
        versions
            .iter()
            .filter(|(_, attrs)| attrs.contains(" checked"))
            .count(),
        1
    );
    assert!(
        versions
            .iter()
            .any(|(value, attrs)| value.ends_with(".131072") && attrs.contains(" checked"))
    );
    let (_, dlc) = page_html.split_once("name=\"dlc\">").unwrap();
    let (dlc, _) = dlc.split_once("</select>").unwrap();
    let second = dlc
        .split("value=\"")
        .nth(3)
        .unwrap()
        .split('"')
        .next()
        .unwrap();
    let publish = |path: &str, site: &str, body: &str| {
        browser_request_with_body(&page, "POST", &format!("{path}/publish"), site, body).0
    };
    let older_update = versions
        .iter()
        .map(|(value, _)| *value)
        .find(|value| value.ends_with(".65536"))
        .unwrap();
    let older_with_dlc = format!("update={older_update}&dlc={second}");
    assert_eq!(publish(&path, "cross-site", &older_with_dlc), 403);
    assert_eq!(publish(&path, "same-origin", "update=missing"), 400);
    assert_eq!(publish(&path, "same-origin", &older_with_dlc), 303);

    let older = fetch_library(&client)
        .releases
        .into_iter()
        .find(|item| item.id != latest)
        .unwrap();
    let older = client.release(&older.id).unwrap();
    assert_eq!(
        older.content.update,
        Update::Versioned {
            package: release.content.base.clone(),
            version: 65_536,
        }
    );
    assert_ne!(older.version, release.version);
    assert_eq!(older.content.packages().count(), 1);
    let mut loader = jinnxd_catalog::ContentLoader::new(
        Default::default(),
        jinnxd_catalog::SelectionStore::new(scratch.path().join("selections")),
    );
    let dlc = loader
        .inspect_add_on_content(&bundle, Default::default())
        .unwrap();
    assert_eq!(older.content.add_ons[0].contents[0].path, dlc[1].nca_path);
    assert!(release.content.add_ons.is_empty());

    let older_path = format!("/library/{}", older.id);
    assert_eq!(
        publish(
            &older_path,
            "same-origin",
            &format!("update=base&dlc={second}")
        ),
        303
    );
    let library = fetch_library(&client);
    let base = library
        .releases
        .iter()
        .find(|item| item.content.update == Update::BaseOnly)
        .unwrap();
    assert_eq!(base.content.add_ons, older.content.add_ons);
    let base_path = format!("/library/{}", base.id);
    assert_eq!(publish(&base_path, "same-origin", &older_with_dlc), 303);
    assert_eq!(fetch_library(&client), library);
}

#[test]
fn browser_preparation_can_be_claimed_by_a_worker() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path().join("server");
    let source = scratch.path().join("game.nro");
    fs::write(&source, GAME).unwrap();
    let release = publish_game(&root, &source, &[]);
    let token = server(&root)
        .args(["pair", "--build-worker"])
        .output()
        .unwrap();
    assert!(token.status.success());
    let token = std::str::from_utf8(&token.stdout)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let (_server, endpoint) = start_server(&root);
    let (_page, page) = start_listener(&root, "admin-page");
    let target = CacheTarget::ShaderScan { format: 1 };
    let body = form_urlencoded::Serializer::new(String::new())
        .append_pair("target", &serde_json::to_string(&target).unwrap())
        .finish();
    let route = format!("/library/{release}/preparation");
    assert_eq!(
        browser_request_with_body(&page, "POST", &route, "cross-site", &body).0,
        403
    );
    assert_eq!(
        browser_request_with_body(&page, "POST", &route, "same-origin", &body).0,
        303
    );
    let job = PreparationJob { release, target };
    let id = job.id().unwrap().to_string();
    let queued = server(&root).arg("jobs").output().unwrap();
    assert!(queued.status.success());
    assert_eq!(
        std::str::from_utf8(&queued.stdout)
            .unwrap()
            .split_whitespace()
            .next(),
        Some(id.as_str()),
    );
    let worker = Client::new(&endpoint, &token).unwrap();
    let claim = worker
        .claim_preparation(std::slice::from_ref(&job.target))
        .unwrap()
        .unwrap();
    assert_eq!(claim.job, job);
}

#[test]
fn base_remains_selectable_if_an_update_object_is_missing() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    let base = root.join("base.nsp");
    let update = root.join("update.nsp");
    let system = root.join("system");
    fs::create_dir(&system).unwrap();
    fs::write(
        system.join("prod.keys"),
        format!("header_key = {}\n", "41".repeat(32)),
    )
    .unwrap();
    fs::write(
        &base,
        include_bytes!("../../jinnxd/src/frontend_services/content/fixtures/base.nsp"),
    )
    .unwrap();
    let optional = include_bytes!("../../jinnxd/src/frontend_services/content/fixtures/bundle.nsp");
    fs::write(&update, optional).unwrap();
    let added = publish_game(
        root,
        &base,
        &[
            "--update",
            update.to_str().unwrap(),
            "--dlc",
            update.to_str().unwrap(),
        ],
    );
    fs::remove_file(
        root.join("objects")
            .join(ObjectId::digest(optional).to_string()),
    )
    .unwrap();

    let (_page, endpoint) = start_listener(root, "admin-page");
    let path = format!("/library/{added}");
    let (status, page) = browser_request(&endpoint, "GET", &path, "none");
    assert_eq!(status, 200);
    assert!(page.contains("type=\"radio\" name=\"update\" value=\"base\""));
    assert_eq!(
        browser_request_with_body(
            &endpoint,
            "POST",
            &format!("{path}/publish"),
            "same-origin",
            "update=base"
        )
        .0,
        303
    );
    let bytes = fs::read(root.join("catalog.json")).unwrap();
    let catalog: jinnxd_local::Library = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(catalog.releases.len(), 2);
    let selected = catalog
        .releases
        .iter()
        .find(|release| release.id != added)
        .unwrap();
    assert_eq!(selected.content.update, Update::BaseOnly);
    assert!(selected.content.add_ons.is_empty());
}

#[test]
fn cache_diagnostics_upload_keeps_one_report_per_session() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path().join("server");
    let source = scratch.path().join("game.nro");
    fs::write(&source, GAME).unwrap();
    assert!(
        server(&root)
            .arg("add")
            .arg(source)
            .output()
            .unwrap()
            .status
            .success()
    );
    let pairing = server(&root).arg("pair").output().unwrap();
    assert!(pairing.status.success());
    let token = std::str::from_utf8(&pairing.stdout)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let (_server, endpoint) = start_server(&root);
    let (_page, page) = start_listener(&root, "admin-page");
    let contributor = Client::new(&endpoint, &token).unwrap();
    let unpaired = Client::new(&endpoint, &ObjectId::digest(b"unpaired client")).unwrap();
    let release = fetch_library(&contributor).releases.remove(0).id;
    let report = CacheDiagnostics {
        session: ObjectId::digest(b"a completed session"),
        cpu: Some(CpuCacheDiagnostics {
            target: ObjectId::digest(b"cpu target"),
            restored: 200,
            stale: 1,
            demand_misses: 10,
            demand_compiles: 9,
            demand_acquisition_ns: 500_000,
            startup_compiles: 0,
            lookahead_compiles: 6,
            tier_promotions: 1,
        }),
        shaders: Some(ShaderCacheDiagnostics {
            binary_target: ObjectId::digest(b"shader binary target"),
            translation_target: ObjectId::digest(b"shader translation target"),
            translation_hits: 30,
            translation_misses: 3,
            binary_reads: 10,
            binary_misses: 4,
            binary_rejections: 2,
            static_lookups: None,
        }),
    };
    assert!(matches!(
        unpaired.upload_cache_diagnostics(&release, &report),
        Err(ClientError::Status(401))
    ));
    assert!(matches!(
        contributor.upload_cache_diagnostics(&ObjectId::digest(b"unknown release"), &report),
        Err(ClientError::Status(404))
    ));
    contributor
        .upload_cache_diagnostics(&release, &report)
        .unwrap();
    let mut duplicate = report.clone();
    let duplicate_target = ObjectId::digest(b"duplicate CPU target");
    duplicate.cpu.as_mut().unwrap().target = duplicate_target.clone();
    contributor
        .upload_cache_diagnostics(&release, &duplicate)
        .unwrap();
    let (status, document) = browser_request(&page, "GET", &format!("/library/{release}"), "none");
    assert_eq!(status, 200);
    assert_eq!(
        document
            .matches(&report.cpu.unwrap().target.to_string())
            .count(),
        1
    );
    assert!(!document.contains(&duplicate_target.to_string()));
}

#[test]
fn published_games_require_access_and_keep_their_bytes() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path().join("server");
    let source = scratch.path().join("game.nro");
    fs::write(&source, GAME).unwrap();
    assert!(
        server(&root)
            .arg("add")
            .arg(&source)
            .output()
            .unwrap()
            .status
            .success()
    );
    fs::remove_file(&source).unwrap();
    let pairing = server(&root).arg("pair").output().unwrap();
    assert!(pairing.status.success());
    let token: ObjectId = std::str::from_utf8(&pairing.stdout)
        .unwrap()
        .trim()
        .parse()
        .unwrap();

    let (_server, endpoint) = start_server(&root);
    let denied = Client::new(&endpoint, &ObjectId::digest(b"unpaired")).unwrap();
    assert!(denied.refresh_library(None).is_err());
    let client = Client::new(&endpoint, &token).unwrap();
    let releases = fetch_library(&client).releases;
    assert_eq!(releases.len(), 1);
    let release = client.release(&releases[0].id).unwrap();
    assert_eq!(release, releases[0]);
    let file = client
        .fetch(&release.content.base, &scratch.path().join("client"))
        .unwrap();
    assert_eq!(fs::read(file).unwrap(), GAME);
}

#[test]
fn approval_grants_only_the_requesting_client() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path().join("server");
    let (_server, endpoint) = start_server(&root);
    let credential = ObjectId::digest(b"pairing client");
    let client = Client::new(&endpoint, &credential).unwrap();
    let outsider = Client::new(&endpoint, &ObjectId::digest(b"another client")).unwrap();
    assert_eq!(client.submit_pairing().unwrap(), PairingStatus::Pending);
    assert!(matches!(
        client.refresh_library(None),
        Err(ClientError::Status(401))
    ));
    assert_eq!(outsider.pairing_status().unwrap(), PairingStatus::Expired);
    let requests = server(&root).arg("requests").output().unwrap();
    assert!(requests.status.success());
    let requests = std::str::from_utf8(&requests.stdout).unwrap();
    let id = ObjectId::digest(credential.to_string().as_bytes());
    assert_eq!(requests.trim(), id.to_string());
    assert!(
        server(&root)
            .args([
                "approve",
                &id.to_string()[..PAIRING_CODE_LENGTH],
                "--library-upload",
            ])
            .status()
            .unwrap()
            .success()
    );
    let PairingStatus::Approved(token) = client.pairing_status().unwrap() else {
        panic!("operator approval must issue a credential");
    };
    assert!(matches!(
        client.refresh_library(None),
        Err(ClientError::Status(401))
    ));
    let client = Client::new(&endpoint, &token).unwrap();
    assert!(fetch_library(&client).releases.is_empty());
    assert!(matches!(
        outsider.refresh_library(None),
        Err(ClientError::Status(401))
    ));

    let readonly = server(&root).arg("pair").output().unwrap();
    let token = std::str::from_utf8(&readonly.stdout)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let readonly = Client::new(&endpoint, &token).unwrap();
    let file = scratch.path().join("backup.nro");
    fs::write(&file, GAME).unwrap();
    assert!(matches!(
        readonly.upload_game(&file),
        Err(ClientError::Status(403))
    ));
    let object = client.upload_game(&file).unwrap();
    assert_eq!(object, ObjectId::digest(GAME));
    assert_eq!(
        fs::read(root.join("imports").join(format!("{object}.nro"))).unwrap(),
        GAME
    );
    assert!(fetch_library(&client).releases.is_empty());
}

fn write_save(path: &Path, title: u64, owner: &SaveOwner, bytes: &[u8]) {
    let file = fs::File::create(path).unwrap();
    let mut archive = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default();
    let kind = match owner {
        SaveOwner::Profile(_) => "User",
        SaveOwner::Device => "Device",
    };
    archive.start_file("manifest.json", options).unwrap();
    write!(
        archive,
        "{{\"titleId\":\"{title:016x}\",\"kind\":\"{kind}\"}}"
    )
    .unwrap();
    archive.add_directory("save/", options).unwrap();
    archive.start_file("save/data", options).unwrap();
    archive.write_all(bytes).unwrap();
    archive.finish().unwrap();
}

#[test]
fn concurrent_save_uploads_preserve_both_snapshots() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path().join("server");
    let profile = ObjectId::digest(b"shared profile");
    let owner = SaveOwner::Profile(profile.clone());
    let (_server, endpoint) = start_server(&root);
    let client = |profile: &ObjectId| {
        let pair = server(&root)
            .args(["pair", "--profile", &profile.to_string()])
            .output()
            .unwrap();
        assert!(pair.status.success());
        let token = std::str::from_utf8(&pair.stdout)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        Client::new(&endpoint, &token).unwrap()
    };
    let first = client(&profile);
    let second = client(&profile);
    let title = 0x0100_0000_0000_1000;
    let base = scratch.path().join("base.zip");
    let first_save = scratch.path().join("first.zip");
    let second_save = scratch.path().join("second.zip");
    write_save(&base, title, &owner, b"base");
    write_save(&first_save, title, &owner, b"first");
    write_save(&second_save, title, &owner, b"second");
    let parent = first.upload_save(title, &owner, &base, None).unwrap();
    assert!(parent.committed);
    let (left, right) = thread::scope(|scope| {
        let first = scope.spawn(|| {
            first
                .upload_save(title, &owner, &first_save, Some(&parent.id))
                .unwrap()
        });
        let second = scope.spawn(|| {
            second
                .upload_save(title, &owner, &second_save, Some(&parent.id))
                .unwrap()
        });
        (first.join().unwrap(), second.join().unwrap())
    });
    assert_ne!(left.committed, right.committed);
    let retried = first
        .upload_save(title, &owner, &first_save, Some(&parent.id))
        .unwrap();
    assert_eq!(retried, left);
    let history = first.save_history(title, &owner).unwrap();
    assert_eq!(history.revisions.len(), 3);
    assert_eq!(
        history.current.as_ref(),
        Some(if left.committed { &left.id } else { &right.id })
    );
    for (revision, original) in [(&left, first_save), (&right, second_save)] {
        let output = scratch.path().join(format!("{}.zip", revision.id));
        first.fetch_save(title, &owner, revision, &output).unwrap();
        assert_eq!(fs::read(output).unwrap(), fs::read(original).unwrap());
    }
    let outsider = client(&ObjectId::digest(b"unrelated spare profile"));
    assert!(outsider.save_history(title, &owner).is_err());
}

#[test]
fn shutdown_interrupts_repair_and_preserves_package() {
    let root = tempfile::tempdir().unwrap();
    let socket = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = socket.local_addr().unwrap();
    let (started, wait) = mpsc::sync_channel(1);
    let (close, keep_open) = mpsc::channel::<()>();
    let responder = thread::spawn(move || {
        let (stream, _) = socket.accept().unwrap();
        let mut request = BufReader::new(&stream);
        loop {
            let mut line = String::new();
            if request.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                break;
            }
        }
        (&stream)
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nne")
            .unwrap();
        started.send(()).unwrap();
        let _ = keep_open.recv();
    });
    let package = jinnxd_local::Package {
        object: jinnxd_local::Object {
            id: ObjectId::digest(b"newer"),
            length: 5,
        },
        format: jinnxd_local::PackageFormat::Nro,
    };
    let previous = root.path().join(package.filename());
    fs::write(&previous, b"original").unwrap();
    let client =
        Arc::new(Client::new(&format!("http://{address}"), &ObjectId::digest(b"test")).unwrap());
    let destination = root.path().to_owned();
    let transfer = client.clone();
    let (done, result) = mpsc::sync_channel(1);
    let fetcher = thread::spawn(move || {
        done.send(transfer.fetch(&package, &destination)).unwrap();
    });
    wait.recv_timeout(Duration::from_secs(5)).unwrap();
    client.shutdown();
    let stopped = result.recv_timeout(Duration::from_secs(5));
    drop(close);
    assert!(stopped.unwrap().is_err());
    fetcher.join().unwrap();
    responder.join().unwrap();
    assert_eq!(fs::read(previous).unwrap(), b"original");
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);
}

#[test]
fn releases_keep_their_selected_update_and_add_on() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path().join("server");
    let base = scratch.path().join("base.nup");
    let update = scratch.path().join("update.nup");
    fs::write(&base, BUNDLE).unwrap();
    fs::write(&update, UPDATE).unwrap();
    let add = |args: &[&str]| publish_game(&root, &base, args);
    let unpatched = add(&["--base-only"]);
    let bundled = add(&[]);
    let external = add(&[
        "--update",
        update.to_str().unwrap(),
        "--dlc",
        base.to_str().unwrap(),
    ]);
    assert_ne!(unpatched, bundled);
    assert_ne!(bundled, external);
    let pair = server(&root).arg("pair").output().unwrap();
    let token = std::str::from_utf8(&pair.stdout)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let (_server, endpoint) = start_server(&root);
    let client = Client::new(&endpoint, &token).unwrap();
    assert_eq!(
        client.release(&unpatched).unwrap().content.update,
        Update::BaseOnly
    );
    assert_eq!(
        client.release(&bundled).unwrap().content.update,
        Update::Bundled
    );
    let Release { content, .. } = client.release(&external).unwrap();
    let Update::Package(package) = content.update else {
        panic!("update must be a separate package")
    };
    assert_eq!(package.object.id, ObjectId::digest(UPDATE));
    assert_eq!(content.add_ons.len(), 1);
    assert_eq!(
        content.add_ons[0].package.object.id,
        ObjectId::digest(BUNDLE)
    );
    assert!(!content.add_ons[0].contents.is_empty());
}

fn publish_game(root: &Path, package: &Path, args: &[&str]) -> ObjectId {
    let result = server(root)
        .arg("add")
        .arg(package)
        .args(args)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn browser_library_links_updates_and_retained_saves() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    let base = root.join("base.nup");
    let update = root.join("update.nup");
    let standalone = root.join("standalone.nro");
    fs::write(&base, BUNDLE).unwrap();
    fs::write(&update, UPDATE).unwrap();
    fs::write(&standalone, GAME).unwrap();
    let bundled = publish_game(root, &base, &[]);
    let external = publish_game(
        root,
        &base,
        &[
            "--update",
            update.to_str().unwrap(),
            "--dlc",
            base.to_str().unwrap(),
        ],
    );
    let unrelated = publish_game(root, &standalone, &[]);
    let profile = ObjectId::digest(b"browser library profile");
    let pair = server(root)
        .args(["pair", "--profile", &profile.to_string(), "--device-saves"])
        .output()
        .unwrap();
    assert!(pair.status.success());
    let token = std::str::from_utf8(&pair.stdout)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let (_server, endpoint) = start_server(root);
    let (_page, page) = start_listener(root, "admin-page");
    let client = Client::new(&endpoint, &token).unwrap();
    let title = client.release(&external).unwrap().application_id;
    let save = root.join("save.zip");
    let upload = |owner: &SaveOwner, bytes, parent| {
        write_save(&save, title, owner, bytes);
        client.upload_save(title, owner, &save, parent).unwrap()
    };
    let owner = SaveOwner::Profile(profile.clone());
    let parent = upload(&owner, &b"parent"[..], None);
    let current = upload(&owner, &b"current"[..], Some(&parent.id));
    let conflict = upload(&owner, &b"conflict"[..], Some(&parent.id));
    let device = upload(&SaveOwner::Device, &b"device"[..], None);

    let bundled_path = format!("/library/{bundled}");
    let external_path = format!("/library/{external}");
    let unrelated_path = format!("/library/{unrelated}");
    let linked = |document: &str, path: &str| document.contains(&format!("href=\"{path}\""));
    let (status, listing) = browser_request(&page, "GET", "/library", "none");
    assert_eq!(status, 200);
    assert!(linked(&listing, &bundled_path));
    assert!(linked(&listing, &external_path));
    assert!(linked(&listing, &unrelated_path));

    let (status, selected) = browser_request(&page, "GET", &external_path, "none");
    assert_eq!(status, 200);
    assert!(linked(&selected, &bundled_path));
    assert!(!linked(&selected, &unrelated_path));
    assert!(selected.contains(&format!("{}.nup", ObjectId::digest(UPDATE))));
    assert!(selected.contains(&profile.to_string()));
    for (revision, class) in [
        (&parent, "save-previous"),
        (&current, "save-current"),
        (&conflict, "save-conflict"),
        (&device, "save-current"),
    ] {
        let row = format!("<tr><th scope=\"row\"><code>{}</code></th>", revision.id);
        let (_, row) = selected.split_once(&row).unwrap();
        let (row, _) = row.split_once("</tr>").unwrap();
        assert!(row.contains(&format!("class=\"{class}\"")));
        assert!(!selected.contains(&revision.snapshot.id.to_string()));
    }
    let (status, standalone) = browser_request(&page, "GET", &unrelated_path, "none");
    assert_eq!(status, 200);
    assert!(!standalone.contains(&profile.to_string()));
    assert_eq!(
        browser_request(&endpoint, "GET", &external_path, "none").0,
        404
    );

    let updated = client.release(&external).unwrap();
    let mut base_content = updated.content.clone();
    base_content.update = Update::BaseOnly;
    base_content.add_ons.clear();
    let base_id = Release::content_id(title, updated.program_index, &base_content).unwrap();
    let action = format!("{external_path}/base");
    assert_eq!(browser_request(&page, "POST", &action, "cross-site").0, 403);
    assert!(matches!(
        client.release(&base_id),
        Err(ClientError::Status(404))
    ));
    assert_eq!(
        browser_request(&page, "POST", &action, "same-origin").0,
        303
    );
    let base = client.release(&base_id).unwrap();
    assert_eq!(base.content, base_content);
    assert_ne!(base.version, client.release(&bundled).unwrap().version);
    assert_eq!(client.release(&external).unwrap(), updated);
    assert_eq!(
        browser_request(
            &page,
            "POST",
            &format!("{bundled_path}/base"),
            "same-origin"
        )
        .0,
        303
    );
    assert_eq!(fetch_library(&client).releases.len(), 4);
    let base_path = format!("/library/{base_id}");
    let (_, updated_page) = browser_request(&page, "GET", &external_path, "none");
    assert!(linked(&updated_page, &base_path));
}
