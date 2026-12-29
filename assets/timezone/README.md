# IANA time-zone rules

`timezones.pfs` embeds the public-domain IANA Time Zone Database 2026f. It serves
locations and rules when the installed TimeZoneBinary title is absent. Installed
content keeps precedence. Both platform binaries include this asset; no host
zoneinfo directory or runtime download is needed.

Sources are `tzcode2026f.tar.gz` and `tzdata2026f.tar.gz` from
<https://data.iana.org/time-zones/releases/>. SHA-256 input digests are pinned in
`tools/timezone/generate.py`; the original public-domain notice is in
`third-party/timezone/LICENSE`. The compiler is a preparation tool and does not
ship. The data has no leap records, as required by the guest POSIX-time contract.

From the repository root, with Python 3.12+, make and a C compiler:

```sh
python3 tools/timezone/generate.py --fetch
```

The tool builds the matching zic, compiles slim TZif rules and backward links,
removes the 32-bit header/block, checks guest limits and writes an uncompressed
PFS archive. UTC precedes the other locations, which are sorted by ASCII name.
The rule-version field is the opaque identifier `IANA-2026f` padded to 16 bytes.
Civil-time rules follow this IANA revision, including historical offsets and
future POSIX recurrence; they need not match a particular console firmware date.
