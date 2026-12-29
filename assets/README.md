# Assets

- `ui/`: the menu's documents, stylesheets, fonts and images, which every
  package carries beside the executable ([provenance](ui/PROVENANCE.txt)).
- `brand/`: the 魔神 mark on its tile (`mark-tile.svg`, the scalable
  application icon), the mark beside the JINNXD wordmark (`lockup.svg`, the
  README header), the hicolor rasters of the tile, the Windows icon resource
  (`jinnxd.res`) and the window icon (`window-icon-64.rgba`, straight RGBA8).
  The default profile picture,
  `crates/jinnxd-services/src/application/assets/default-user.jpg`, is the
  mark on a square of the tile colour.
- `art/`: vector sources of menu images: the game-card file icons, whose
  rasters are `ui/cartridges/`, and the controller drawing, whose vector base
  and highlight overlays are `ui/controller/`.

Generate every file in `brand/`, `art/cartridges/`, `ui/cartridges/`,
`ui/prep/`, `ui/controller/` and the default profile picture with
`python3 tools/brand/generate.py`. The files in `brand/`, `art/cartridges/`,
`ui/cartridges/` and the default profile picture need resvg 0.49.0
(`cargo install resvg --version 0.49.0 --locked`), fontTools 4.66.1 and
Pillow 12.3.0, and the script warns when the libraries are other versions.
`ui/prep/` and `ui/controller/` are SVG text the script writes without
rendering.
