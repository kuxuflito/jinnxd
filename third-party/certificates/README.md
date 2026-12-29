# Guest SSL certificate assets

The files in `assets/certificates/` come from independent public sources. They
provide guest certificate export and are not installed in the host trust store.
The manifest records exact source URLs, revisions, certificate digests and source
digests. `tools/certificates/generate.py --fetch` reproduces the assets using those
public sources; it requires no firmware or console keys.

## Mozilla NSS

58 certificates are extracted without changing their DER from `CKA_VALUE` in
Mozilla NSS `lib/ckfw/builtins/certdata.txt`, under the Mozilla Public License 2.0.
The full license is in [MPL-2.0.txt](MPL-2.0.txt). The covered source and changes
needed to produce the DER are available at the pinned URLs below and in the
manifest and maintenance generator distributed with jinnxd's source.

- [NSS source 20b640dd2fff11559d859bb82aa629846a88bdaa](https://raw.githubusercontent.com/nss-dev/nss/20b640dd2fff11559d859bb82aa629846a88bdaa/lib/ckfw/builtins/certdata.txt)
- [NSS source 7b993ff51a09a097a63d9196925a263dcfec95fe](https://raw.githubusercontent.com/nss-dev/nss/7b993ff51a09a097a63d9196925a263dcfec95fe/lib/ckfw/builtins/certdata.txt)
- [NSS source f4b4f1bbf86d192f90cbff5ff410ff95f28eae0b](https://raw.githubusercontent.com/nss-dev/nss/f4b4f1bbf86d192f90cbff5ff410ff95f28eae0b/lib/ckfw/builtins/certdata.txt)
- [NSS source 4ecdcd625e17e00310975050c68d6ec958e2a7b0](https://raw.githubusercontent.com/nss-dev/nss/4ecdcd625e17e00310975050c68d6ec958e2a7b0/lib/ckfw/builtins/certdata.txt)

NSS marks each source file as subject to MPL-2.0. These historical sources retain
the required certificate variants; their trust settings are not copied into the
host or used to determine the guest status fields.

## NintendoClients

IDs 1, 2 and 3 come from the
[NintendoClients source distribution](https://github.com/kinnay/NintendoClients/tree/be5a8bd36e7c1dd5407fe6ba53a8b875e99134cc/nintendo/files/cert)
at `be5a8bd36e7c1dd5407fe6ba53a8b875e99134cc`, under its repository MIT license.
Copyright (c) 2017 Yannik Marchand. The full upstream notice is in
[NINTENDOCLIENTS-LICENSE.txt](NINTENDOCLIENTS-LICENSE.txt).

The files are `Nintendo_CA_G3.der`, `Nintendo_Class_2_CA_G3.der` and
`Nintendo_Root_CA_G4.der`. This attribution relies on upstream's MIT distribution;
it does not assert a separate Nintendo license grant. No certificate exclusion
or conflicting notice was found in the inspected source distribution.

## COMODO and Verizon

ID 1003 is the 2011-2030 COMODO Certification Authority certificate from the
[Chromium root bundle](https://chromium.googlesource.com/chromium/src/+/8c9c569064da5038d88ae12f49171ff988e4dd98/net/data/ssl/chrome_root_store/root_store.certs)
at `8c9c569064da5038d88ae12f49171ff988e4dd98`. Chromium's full notice is in
[CHROMIUM-LICENSE.txt](CHROMIUM-LICENSE.txt). Sectigo's
[TLS CP/CPS section 9.17.3](https://github.com/sectigo/policy-documentation/blob/6bb9779b8edeef43eefc55dbce9938a0136b3849/Sectigo%20TLS%20CP%20CPS.md)
permits reproduction and distribution of complete certificates on a nonexclusive,
royalty-free basis. The DER is unchanged.

ID 1008 is [Verizon Global Root CA](https://cacerts.digicert.com/VerizonGlobalRootCA.crt),
published by DigiCert. [DigiCert Public Trust CP/CPS 7.09, section 9.5](https://www.digicert.com/content/dam/digicert/pdfs/legal/digicert-public-trust-cp-cps-v7-09.pdf)
permits reproduction and distribution of complete certificates on a nonexclusive,
royalty-free basis. Its use terms refer to the Relying Party Agreement. The
[DigiCert root page](https://knowledge.digicert.com/general-information/digicert-trusted-root-authority-certificates)
publishes the certificate fingerprint. No SPDX identifier is substituted for
these issuer terms, and no right to modify their certificates is asserted.
