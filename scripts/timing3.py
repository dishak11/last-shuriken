import bpy, time, sys
exec(open('./scripts/final_settings.py').read())
exec(open('./scripts/hair_fast.py').read())
sc = bpy.context.scene
for f in [int(x) for x in sys.argv[sys.argv.index('--')+1].split(',')]:
    sc.frame_set(f)
    sc.render.filepath = f'./out/t3_{f:04d}.png'
    t = time.time(); bpy.ops.render.render(write_still=True); print('TIME', f, round(time.time()-t, 1))
