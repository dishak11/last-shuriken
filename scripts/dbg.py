import bpy
dg = bpy.context.evaluated_depsgraph_get()
pc = bpy.data.objects['BlossomPoints']
print('pts', len(pc.data.vertices), [m.name for m in pc.modifiers])
n=0
for inst in dg.object_instances:
    if inst.is_instance and inst.parent and inst.parent.name=='BlossomPoints': n+=1
print('inst', n)
fl=bpy.data.objects['Flower']; print('flower dims', fl.dimensions[:], len(fl.data.polygons))
tr=bpy.data.objects['CherryTree']; print('tree dims', tr.dimensions[:], tr.location[:])
