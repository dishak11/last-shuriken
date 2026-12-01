#!/bin/zsh
# Finishing: bloom, vignette, fine grain, fade in/out, title card, final mix mux.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
FR=$ROOT/out/frames
OUT=$ROOT/out/The_Last_Shuriken.mp4
FONT=/System/Library/Fonts/Supplemental/Didot.ttc
ffmpeg -y -loglevel error -framerate 24 -i "$FR/%04d.png" -i "$ROOT/audio/final_mix.wav" -loop 1 -framerate 24 -i "$ROOT/out/title.png" -filter_complex "
[0:v]format=gbrpf32le,split=2[a][b];
[b]curves=all='0/0 0.6/0 1/1',gblur=sigma=18[gl];
[a][gl]blend=all_mode=screen:all_opacity=0.18,format=yuv444p16le[bl];
[bl]vignette=angle=0.55:mode=forward,noise=alls=3:allf=t,
fade=t=in:st=0:d=0.8,format=yuv444p[g];
[2:v]format=rgba,trim=duration=20.5,fade=t=in:st=19.05:d=0.7:alpha=1[ti];
[g][ti]overlay=0:0:shortest=1,fade=t=out:st=20.0:d=0.5,format=yuv420p[v]" \
-map "[v]" -map 1:a -c:v libx264 -preset slow -crf 14 -profile:v high -pix_fmt yuv420p -c:a aac -b:a 320k -shortest -movflags +faststart "$OUT"
echo "$OUT"
