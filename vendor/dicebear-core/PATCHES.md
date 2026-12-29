# Local dicebear-core changes

This directory contains the crates.io `dicebear-core` 11.0.0-rc.2 package from
https://github.com/dicebear/dicebear (tag `v11.0.0-rc.2`). The upstream MIT
license is retained in LICENSE.

jinnxd renders only the style definitions it bundles, with options it builds
itself. The local changes are:

- The JSON Schema validation of definitions and options (`src/validate.rs`)
  is removed with its `jsonschema` and `dicebear-schema` dependencies. Alias
  and animation checks that the schema cannot express stay.
- The manifest does not request serde_json's `float_roundtrip`, which would
  change JSON number parsing for the whole jinnxd build. The package's
  cross-language parity fixtures (`tests/fixtures/parity` at the same tag, 151
  avatars) render byte for byte without it.
- The manifest lists none of the upstream test targets, which the published
  package does not ship, and declares an empty workspace so the package does
  not join jinnxd's.

Remove the changes when an upstream release makes schema validation optional.
