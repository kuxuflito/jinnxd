//! Loopback TLS server and its certificates for network boundary tests.
use rustls::{
    ServerConfig, ServerConnection, StreamOwned, SupportedProtocolVersion,
    pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject},
};
use std::{
    io::{Read, Write},
    path::Path,
    sync::Arc,
};

/// Runs `test` in a child process that trusts only the loopback CA. The child
/// finds the certificates through `JINNXD_SSL_FIXTURE`.
pub fn run(test: &str) {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tls");
    let output = std::process::Command::new("timeout")
        .arg("15")
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env("JINNXD_SSL_FIXTURE", &root)
        .env("SSL_CERT_FILE", root.join("ca.pem"))
        .env_remove("SSL_CERT_DIR")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "TLS child status {:?}\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The server certificate as the client receives it.
pub fn server_certificate(root: &Path) -> Vec<u8> {
    CertificateDer::from_pem_file(root.join("server.pem"))
        .unwrap()
        .to_vec()
}

/// Completes the server side of one handshake on `transport`. The server sends
/// no TLS 1.3 session tickets, so only application records follow the handshake.
pub fn accept<T: Read + Write>(
    root: &Path,
    versions: &[&'static SupportedProtocolVersion],
    mut transport: T,
) -> std::io::Result<StreamOwned<ServerConnection, T>> {
    let mut config =
        ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
            .with_protocol_versions(versions)
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(
                vec![CertificateDer::from_pem_file(root.join("server.pem")).unwrap()],
                PrivateKeyDer::from_pem_file(root.join("server.key")).unwrap(),
            )
            .unwrap();
    config.send_tls13_tickets = 0;
    let mut connection = ServerConnection::new(Arc::new(config)).unwrap();
    connection.complete_io(&mut transport)?;
    assert!(!connection.is_handshaking());
    Ok(StreamOwned::new(connection, transport))
}
