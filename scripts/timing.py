import bpy, time, sys
sc = bpy.context.scene
frames = [int(x) for x in sys.argv[sys.argv.index('--')+1].split(',')]
spp = int(sys.argv[sys.argv.index('--')+2])
sc.cycles.samples = spp
for f in frames:
    sc.frame_set(f)
    sc.render.filepath = f'./out/time_{f:04d}.png'
    t = time.time(); bpy.ops.render.render(write_still=True); print('TIME', f, round(time.time()-t, 1))
