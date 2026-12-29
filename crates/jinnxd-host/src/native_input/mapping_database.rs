use std::{io::Read, path::Path, time::Duration};

const DATABASE_URL: &str = "https://raw.githubusercontent.com/mdqinc/SDL_GameControllerDB/refs/heads/master/gamecontrollerdb.txt";

// Refresh runs once during controller-driver startup. Network/file
// failures preserve the existing local database and do not prevent input.
pub(super) fn refresh(path: &Path) -> Result<bool, Box<dyn std::error::Error>> {
    let url = url::Url::parse(DATABASE_URL)?;
    let agent: ureq::Agent = jinnxd_services::network::http::agent_config(&url)
        .max_redirects(5)
        .timeout_global(Some(Duration::from_secs(100)))
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(30)))
        .build()
        .into();
    // Statuses from 400 are errors; the body has no size limit.
    let mut bytes = Vec::new();
    agent
        .get(url.as_str())
        .call()?
        .body_mut()
        .as_reader()
        .read_to_end(&mut bytes)?;
    Ok(replace_if_changed(path, &bytes)?)
}
pub(super) fn replace_if_changed(path: &Path, bytes: &[u8]) -> std::io::Result<bool> {
    if path.exists() && std::fs::read(path)? == bytes {
        return Ok(false);
    }
    std::fs::write(path, bytes)?;
    Ok(true)
}
