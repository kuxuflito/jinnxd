# Test fixtures

The `.jsonl`, `.json` and `.tsv` fixtures were recorded from a reference
implementation, except `texture-console.jsonl`, which is decoded from a capture
on a real console: each case holds its run identity, geometry, SDK image size,
initialized extent and sampled 32-bit words.

`codec-smoke/intra.h264`, `codec-smoke/vp8.ivf`, `codec-smoke/vp9.ivf` and
`codec-smoke/av1.ivf` are FFmpeg encodes of its `testsrc2` pattern. FFmpeg 8.1.2
with libopenh264, libvpx and libaom reproduces the files byte for byte:

```sh
ffmpeg -f lavfi -i testsrc2=size=96x64:rate=10 -frames:v 6 -c:v libopenh264 \
  -g 1 -threads 1 -f h264 intra.h264
for pass in 1 2; do
  ffmpeg -y -f lavfi -i testsrc2=size=90x62:rate=10 -frames:v 16 -c:v libvpx \
    -auto-alt-ref 1 -lag-in-frames 8 -g 8 -b:v 300k -pass "$pass" \
    -passlogfile vp8-pass -f ivf vp8.ivf
done
ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10 -frames:v 4 -pix_fmt yuv420p \
  -c:v libvpx-vp9 -deadline realtime -cpu-used 8 -crf 50 -b:v 0 -g 4 \
  -lag-in-frames 0 -threads 1 -f ivf vp9.ivf
ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10 -frames:v 4 -pix_fmt yuv420p \
  -c:v libaom-av1 -cpu-used 8 -crf 50 -g 4 -lag-in-frames 0 -threads 1 \
  -f ivf av1.ivf
```
