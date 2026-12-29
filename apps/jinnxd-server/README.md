# jinnxd local server

Build the server and the emulator from the workspace root.

```sh
cargo build --release -p jinnxd -p jinnxd-server
```

Import a game and start a loopback server in one terminal.

```sh
target/release/jinnxd-server --data-directory ./server-data add /path/to/game.nup
target/release/jinnxd-server --data-directory ./server-data serve
```

Grant the local emulator access, list the library, and download a release
using its ID from the catalog.

```sh
target/release/jinnxd-server --data-directory ./server-data pair \
  | target/release/jinnxd remote pair http://127.0.0.1:8787
target/release/jinnxd remote library
target/release/jinnxd remote fetch RELEASE
target/release/jinnxd remote play RELEASE
```

A server on a LAN host such as a NAS uses a TLS certificate and key. To
advertise it, pass `--hostname` with the server's `.local` name. Connect using
the bound IP address or advertised name. Select the server in the Library
and compare its public-key fingerprint with `jinnxd-server fingerprint
CERTIFICATE`. Confirm **Pair** in the Library. Run `jinnxd-server requests`
and `jinnxd-server approve REQUEST` on the server, matching the request code
shown in the Library. The emulator remembers the approved key and loads the
catalog. Renewing the certificate with the same key preserves pairing.
The approve command prints the full request ID for `jinnxd-server
revoke-request REQUEST`.
`jinnxd remote discover` lists the same servers in a terminal.
When discovery is unavailable, open the library's menu with Minus or Tab, choose
**Local servers** > **Enter server address** and enter the server's HTTPS
address and public-key fingerprint. Approve the request on the server.

For Library administration and browser approval, run
`jinnxd-server --data-directory ./server-data
admin-page --certificate PATH` beside the server with the same data
directory. By default, open `http://127.0.0.1:8788` on the host. Use
`--bind ADDRESS` to listen on a trusted local network. Open **Server
fingerprint** to verify the server in the emulator. Match the request code
and select **Approve** or **Deny**. Page approvals grant basic Library and
cache access.

Open a Library release to see its selected update, add-ons and retained
save revisions. **Publish base version** adds a separate playable release
from the stored base package and opens its page. Under **Cache preparation**,
enter a cache target from a worker and select **Queue preparation**. The page
and the server's `jobs` command show the same job status.

`jinnxd-server prepare RELEASE` invokes the
emulator beside the server executable. Use `--cpu` or `--shaders` to prepare
one part. The server reads local content keys from its `system` folder. The
Library queues compatible cache downloads when a release is installed or
when the player selects **Sync** in its details. In a terminal, use
`jinnxd remote fetch-cache RELEASE cpu` or
`jinnxd remote fetch-cache RELEASE shader`.
Run `jinnxd remote sync RELEASE` to sync the saves and caches for an installed
release in one command.

Use `approve REQUEST --profile PROFILE` to grant access to the specified
64-digit hex server profile. Approve each client with the same profile to
share it across devices. Each emulator maps the server profile to its
playing user at pairing. `--device-saves` grants access to game-wide device
saves. Use **Sync** in the game's details to queue work immediately. When
versions diverge, **Resolve save conflict** offers the two versions. Run
`jinnxd remote --help` for the archive and revision commands.

Approve a client with `--contribute-profiles` to merge the program addresses
and compilation tiers it learns while playing. The next CPU preparation for
the same release can use those profiles. Approve `--contribute-shaders` to
collect guest shader inputs and use them in later shader preparation. The
emulator compiles locally
when a compatible native cache is unavailable. Shader scans and translations
have their own compatibility checks, so changing drivers can leave them usable.

Pending cache contribution uploads are scoped to their pairing, release and
cache type. The server removes them after publication or when a later upload
finds them at least 24 hours old. Pending contributions can occupy up to 16 GiB
and 16,384 files. Each API process accepts up to eight concurrent contribution
uploads. Published generations and their objects are retained so clients and
workers can finish downloads across newer publications.

Paired clients send cache diagnostics for server releases. The Library syncs
a small report after play.
Terminal `remote play` submits it after the game closes. An offline client
keeps the latest unsent session per release. Open **Cache diagnostics** on the
release page to see CPU restores and local compilation work, shader cache
activity, and cache target IDs. The server keeps the latest 32 reports per
release. Shader statistics cover the emulated graphics path.

Run `jinnxd remote cache-target cpu` or `jinnxd remote cache-target shader`
on the worker to get its targets. For shader output, choose one object from
the JSON list. Paste the target into **Cache target JSON** on the release
page, or save it to a file and run `jinnxd-server queue RELEASE TARGET_JSON`
on the server. Grant the worker its own credential with
`pair --build-worker`. On the worker, run
`jinnxd-server work ENDPOINT --fingerprint SHA256`, passing the credential
on standard input. Add `--watch` to keep checking for jobs. The worker uses
its own keys and a private preparation directory. The server's `jobs` and
`cancel JOB` commands show and control the queue.
Pass the same `--config PATH` to `cache-target` and `work` when selecting
a specific GPU or compilation settings. `prepare` also accepts `--config`.
In a container, expose the Vulkan drivers and render devices to the worker
or preparation command.

A build worker can publish native code and shader artifacts. Grant this
permission only to machines you trust to build caches for your clients.
An emulator with the same grant can contribute the compatible shader records
it creates while playing.

With a `pair --library-upload` grant, `jinnxd remote upload-game PACKAGE`
submits a game backup. `jinnxd-server imports` lists submitted packages. An
operator publishes one by passing its listed path to `jinnxd-server add`.

## Known limits

The administration page has no login. Anyone who can reach it can approve a
pairing, administer the Library and download it. A website open in a browser
that can reach the page can do the same. Serve the page only on a trusted
local network.

On loopback, each listener accepts only a Host header that names a loopback
address or `localhost` on the listener's port. Listeners bound to any other
address apply no Host check.
