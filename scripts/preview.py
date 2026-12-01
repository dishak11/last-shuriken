import bpy, sys, os
args = sys.argv[sys.argv.index('--') + 1:]
tag, frames = args[0], [int(x) for x in args[1].split(',')]
pct = int(args[2]) if len(args) > 2 else 40
spp = int(args[3]) if len(args) > 3 else 12
sc = bpy.context.scene
sc.render.resolution_percentage = pct
sc.cycles.samples = spp
sc.render.image_settings.file_format = 'JPEG'
sc.render.image_settings.quality = 90
out = f'./out/pv_{tag}'
os.makedirs(out, exist_ok=True)
for f in frames:
    sc.frame_set(f)
    sc.render.filepath = f'{out}/{f:04d}.jpg'
    bpy.ops.render.render(write_still=True)
