use super::catalogue::{atomic_write, download, read_bounded};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime},
};
const FILES: usize = 400;
const SIDE: u32 = 160;
const MAX_BYTES: usize = 2 << 20;

pub(super) fn fetch(folder: &Path, url: &str, online: bool) -> io::Result<Arc<[u8]>> {
    let digest = Sha256::digest(url.as_bytes());
    let name: String = digest[..16]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let path = folder.join(format!("amiibo-{name}.tga"));
    if let Ok(bytes) = read_bounded(&path, 18 + SIDE as usize * SIDE as usize * 4)
        && jinnxd_rmlui::Texture::decode(&bytes).is_ok()
    {
        if let Err(error) = fs::File::open(&path)
            .and_then(|file| file.set_times(fs::FileTimes::new().set_modified(SystemTime::now())))
        {
            log::warn!(target: "Application", "Couldn't update Amiibo picture cache age: {error}");
        }
        return Ok(bytes.into());
    }
    if !online {
        return Err(io::Error::other("Online Amiibo catalogue is off"));
    }
    let response = download(url, None, MAX_BYTES)?;
    if response.status != 200 {
        return Err(io::Error::other("Amiibo picture HTTP failure"));
    }
    let texture = jinnxd_rmlui::Texture::decode(&response.bytes).map_err(io::Error::other)?;
    let bytes = tga(&texture);
    atomic_write(&path, &bytes)?;
    prune(folder)?;
    Ok(bytes.into())
}
fn tga(texture: &jinnxd_rmlui::Texture) -> Vec<u8> {
    let longest = texture.width.max(texture.height).max(SIDE);
    let width = (texture.width * SIDE / longest).max(1);
    let height = (texture.height * SIDE / longest).max(1);
    let mut bytes = vec![0; 18];
    bytes[2] = 2;
    bytes[12..14].copy_from_slice(&(width as u16).to_le_bytes());
    bytes[14..16].copy_from_slice(&(height as u16).to_le_bytes());
    bytes[16] = 32;
    bytes[17] = 0x28;
    for y in 0..height {
        for x in 0..width {
            let index = ((y * texture.height / height * texture.width + x * texture.width / width)
                * 4) as usize;
            let pixel = &texture.rgba[index..index + 4];
            let straight = |color: u8| {
                if pixel[3] == 0 {
                    0
                } else {
                    ((u32::from(color) * 255 + u32::from(pixel[3]) / 2) / u32::from(pixel[3]))
                        .min(255) as u8
                }
            };
            bytes.extend_from_slice(&[
                straight(pixel[2]),
                straight(pixel[1]),
                straight(pixel[0]),
                pixel[3],
            ]);
        }
    }
    bytes
}
fn prune(folder: &Path) -> io::Result<()> {
    let mut files: Vec<(SystemTime, PathBuf)> = fs::read_dir(folder)?
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name();
            let name = name.to_str()?;
            if !name.starts_with("amiibo-") || !name.ends_with(".tga") {
                return None;
            }
            Some((entry.metadata().ok()?.modified().ok()?, entry.path()))
        })
        .collect();
    files.sort_by_key(|(time, _)| std::cmp::Reverse(*time));
    for (index, (time, path)) in files.into_iter().enumerate() {
        if index >= FILES
            || time.elapsed().unwrap_or_default() > Duration::from_secs(30 * 24 * 60 * 60)
        {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}
