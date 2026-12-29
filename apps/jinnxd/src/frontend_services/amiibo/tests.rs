use super::*;
use crate::{
    config::Config,
    frontend_services::worker::{ServiceHost, ServiceOptions},
};
use jinnxd_host::frontend::services::Command;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, time::Instant};

#[test]
fn amiibo_catalogue_filters_and_saves_only_changed_settings() {
    let root = std::env::temp_dir().join(format!("amiibo-worker-{}", std::process::id()));
    let pictures = root.join("system/amiibo/pictures");
    fs::create_dir_all(&pictures).unwrap();
    let image_url = "https://example.invalid/figure.png";
    let digest = Sha256::digest(image_url.as_bytes());
    let name: String = digest[..16]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let mut image = vec![0; 18];
    image[2] = 2;
    image[12] = 1;
    image[14] = 1;
    image[16] = 32;
    image[17] = 0x28;
    image.extend_from_slice(&[40, 80, 120, 255]);
    fs::write(pictures.join(format!("amiibo-{name}.tga")), &image).unwrap();
    let mut config = Config::default();
    config.paths.data_directory = Some(root.clone());
    config.network.online_amiibo = false;
    config.audio.volume = 0.42;
    fs::write(
        root.join("settings.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    fs::write(root.join("system/amiibo/Amiibo.json"), serde_json::to_vec(&json!({"amiibo": [
        {"head":"00000000", "tail":"00000001", "name":"First", "amiiboSeries":"One", "image":image_url, "gamesSwitch":[{"gameID":["0000000000000100"]}]},
        {"head":"00000000", "tail":"00000002", "name":"Second", "amiiboSeries":"Two", "gamesSwitch":[]},
        {"head":"invalid", "tail":"00000003", "name":"Bad", "amiiboSeries":"Two"}
    ]})).unwrap()).unwrap();
    let host = ServiceHost::start(ServiceOptions {
        config,
        config_path: Some(root.join("settings.json")),
        overrides: vec![("paths.data_directory".into(), json!(root))],
        directories: Vec::new(),
        controllers: None,
        start: None,
    })
    .unwrap();
    let port = host.port();
    let view = || {
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(Event::Amiibo(AmiiboEvent::View { document, .. })) = port.poll()
                && document.status != AmiiboStatus::Loading
            {
                return document;
            }
            assert!(Instant::now() < until);
            thread::sleep(Duration::from_millis(5));
        }
    };
    let command = |operation| {
        port.try_send(Command::Amiibo {
            visit: 7,
            operation,
        })
        .unwrap()
    };
    command(AmiiboCommand::Open {
        title: 0x100,
        show_all: false,
    });
    let document = view();
    assert_eq!(document.figures.len(), 1);
    assert!(!document.online);
    let until = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(Event::Amiibo(AmiiboEvent::Picture {
            figure, encoded, ..
        })) = port.poll()
        {
            assert_eq!(figure, "0000000000000001");
            assert_eq!(
                jinnxd_rmlui::Texture::decode(&encoded).unwrap().rgba,
                [120, 80, 40, 255]
            );
            break;
        }
        assert!(Instant::now() < until);
        thread::sleep(Duration::from_millis(5));
    }
    command(AmiiboCommand::ShowAll(true));
    assert_eq!(view().figures.len(), 2);
    command(AmiiboCommand::RandomId(true));
    assert!(view().random_id);
    command(AmiiboCommand::LastFigure("0000000000000002".into()));
    assert_eq!(view().last_figure.as_deref(), Some("0000000000000002"));
    command(AmiiboCommand::Close);
    drop(host);
    let saved: Config =
        serde_json::from_slice(&fs::read(root.join("settings.json")).unwrap()).unwrap();
    assert!(saved.amiibo.random_id);
    assert_eq!(saved.amiibo.last_figure, "0000000000000002");
    assert_eq!(saved.audio.volume, 0.42);
    fs::remove_dir_all(root).unwrap();
}
