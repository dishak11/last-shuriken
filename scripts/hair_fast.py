import bpy
m = bpy.data.materials['M_Hair']
nt = m.node_tree
for n in list(nt.nodes):
    if n.type == 'BSDF_HAIR_PRINCIPLED':
        p = nt.nodes.new('ShaderNodeBsdfPrincipled')
        p.inputs['Base Color'].default_value = (0.86, 0.83, 0.78, 1)
        p.inputs['Roughness'].default_value = 0.42
        p.inputs['Sheen Weight'].default_value = 0.6
        p.inputs['Subsurface Weight'].default_value = 0.0
        tr = nt.nodes.new('ShaderNodeBsdfTranslucent'); tr.inputs[0].default_value = (0.9, 0.85, 0.78, 1)
        mx = nt.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = 0.25
        nt.links.new(p.outputs[0], mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2])
        out = [o for o in nt.nodes if o.type == 'OUTPUT_MATERIAL'][0]
        nt.links.new(mx.outputs[0], out.inputs['Surface'])
        nt.nodes.remove(n)
