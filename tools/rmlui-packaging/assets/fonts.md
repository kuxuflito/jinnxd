# Font provenance and test use

These four font files match the copies shipped in `assets/ui`. The
`jinnxd-rmlui` document tests load Noto Sans Regular and Bold, then the emoji
and CJK fallback faces, and render `probe.svg`.

- `font.ttf`: Noto Sans Regular (2.015). See `OFL.txt`.
- `font-bold.ttf`: Noto Sans Bold (2.015), the static hinted face
  (ttfautohint 1.8.4.7), SHA-256
  `1df075a380fc7cb898acf64c1f7b3b4dd780de3caa860178bf929de35817a913`.
  It is the member `NotoSans/hinted/ttf/NotoSans-Bold.ttf` of release
  `NotoSans-v2.015` of https://github.com/notofonts/latin-greek-cyrillic,
  unchanged. See `OFL.txt`.
- `emoji.ttf`: Noto Emoji Regular, monochrome, copyright 2013 Google LLC.
  The original frontend obtained it from the google-noto-emoji-fonts package.
  See `emoji-OFL.txt` and https://github.com/googlefonts/noto-emoji.
- `cjk.otf`: modified static subset of Noto Sans CJK JP Regular 2.004,
  copyright 2014–2021 Adobe, with Reserved Font Name “Source”. See `cjk-OFL.txt`
  and https://github.com/notofonts/noto-cjk (Sans2.004).

The original frontend generated the CJK subset with fontTools 4.66.1 from the
Fedora google-noto-sans-cjk-vf-fonts 2.004 `NotoSansCJK-VF.ttc` collection.
Its recorded input SHA-256 is
`d3d8256cdec8dbcb3552284bc6b20c734dd60c2ee9df83b5758e34807c4bac32`.
The subset's SHA-256 is
`3463c1336b4dc5ff56a123ee6e02bba852560fb99cc35f03fdd676ef591baf45`.
The tests use that subset; nothing here regenerates fonts.

The subset fixes the Japanese face at weight 400, converts CFF2 outlines to
CFF, and removes OpenType layout features. Its recorded coverage includes
30,245 characters: kana, Hangul, common punctuation and symbols, and the Han
characters represented by JIS X 0208, GB 2312, Big5 and KS X 1001. It does not
cover every CJK character. Chinese and Korean text uses Japanese glyph forms
where regional forms differ. These are inherited asset limits, not a claim of
complete localization or shaping support.

The tests are not the original frontend's full font regression suite. They do
not validate IME behavior, emoji sequences, every supported character or
regional typography.
