import bpy
exec(open('./scripts/final_settings.py').read())
sc = bpy.context.scene
sc.render.use_overwrite = True
sc.render.use_placeholder = False
sc.frame_start, sc.frame_end = 85, 132

