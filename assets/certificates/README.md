# SSL certificate export assets

These 63 DER certificates supply the normal guest CertStore inventory when its
installed archive is absent. They are exported to the guest; they do not change
the host TLS verifier or operating system trust store.

`manifest.json` records each guest ID, status, override filename, exact identity
and independent public source. Statuses follow the observed CertStore archive
identified in the manifest, not current NSS trust flags or a claimed firmware
release. The exact DER matters: identical subjects can have different validity
periods and signatures.

Run `python3 tools/certificates/generate.py` to verify assets and
regenerate the private Rust table. `--fetch` reacquires them from pinned public sources before
generation. This maintenance command has no role in the runtime or Cargo build.
It needs Python 3.10+ and rustfmt; fetching needs HTTPS access. Source digests are
acquisition checks, not regression assertions over fixture bytes.

Licenses, source availability and attribution are in
[third-party/certificates](../../third-party/certificates/README.md).
