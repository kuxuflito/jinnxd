# Loopback TLS certificates

The SSL tests run a local TLS server with `server.pem` and `server.key` (ECDSA
P-256, `DNS:localhost`), issued by `ca.pem`. Their child test processes trust
`ca.pem` alone through `SSL_CERT_FILE`, which the platform verifier reads on
Linux. Both certificates are valid from 2026-10-27 to 2126-10-03. The CA key
was discarded.

They were made with OpenSSL 3.5:

```sh
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes \
    -keyout ca.key -out ca.pem -days 36500 -subj "/CN=jinnxd loopback CA" \
    -addext "basicConstraints=critical,CA:TRUE" \
    -addext "keyUsage=critical,keyCertSign,cRLSign"
openssl req -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes \
    -keyout server.key -out server.csr -subj "/CN=localhost"
printf 'subjectAltName=DNS:localhost\nbasicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\n' > server.ext
openssl x509 -req -in server.csr -CA ca.pem -CAkey ca.key -CAcreateserial \
    -days 36500 -extfile server.ext -out server.pem
```
