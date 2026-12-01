"""Props and effects: hero shuriken, petal fields (ambient + gust released from the canopy), straw bits."""
import bpy, math
import numpy as np
from mathutils import Vector, Matrix
from lib import *
import world


def hero_shuriken(src):
    ob = bpy.data.objects.new('HeroShuriken', src.data)
    coll('Props').objects.link(ob)
    ob.rotation_mode = 'QUATERNION'
    return ob


def petal_mesh(C):
    V, F, UV = [], [], []
    rows, cols = 5, 4
    for i in range(rows + 1):
        u = i / rows
        for j in range(cols + 1):
            v = j / cols - 0.5
            w = 0.011 * math.sin(math.pi * min(u * 0.92 + 0.08, 1)) ** 0.7
            notch = 0.002 * math.exp(-(v * 7) ** 2) if i == rows else 0
            V.append((v * 2 * w, 0.016 * u - notch, 0.003 * (2 * v) ** 2 + 0.002 * u * u))
            UV.append((u, v + 0.5))
    for i in range(rows):
        for j in range(cols):
            a = i * (cols + 1) + j
            F.append((a, a + 1, a + cols + 2, a + cols + 1))
    ob = mesh_obj('PetalSingle', V, F, C)
    uvl = ob.data.uv_layers.new(name='UVMap')
    for li, lp in enumerate(ob.data.loops):
        uvl.data[li].uv = UV[lp.vertex_index]
    ob.data.materials.append(bpy.data.materials['Petal'])
    return ob


def _attr(n, name, kind='FLOAT_VECTOR'):
    a = n.node('GeometryNodeInputNamedAttribute', props={'data_type': kind})
    n.set(a.inputs['Name'], name)
    return a.outputs['Attribute']


def petal_field(name, pts, attrs, inst, box=None):
    """Points mesh with per-point attributes; GN moves them as a closed-form function of scene time."""
    C = coll('FX')
    ob = mesh_obj(name, pts, [], C, smooth=False)
    for k, (kind, arr) in attrs.items():
        a = ob.data.attributes.new(k, kind, 'POINT')
        if kind == 'FLOAT_VECTOR':
            a.data.foreach_set('vector', np.asarray(arr, np.float32).reshape(-1))
        else:
            a.data.foreach_set('value', np.asarray(arr, np.float32))
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    n = NB(ng)
    gi, go = n.node('NodeGroupInput'), n.node('NodeGroupOutput')
    T = n.node('GeometryNodeInputSceneTime').outputs['Seconds']
    trel = _attr(n, 'trel', 'FLOAT')
    ph = _attr(n, 'phase', 'FLOAT')
    tau = n.math('MAXIMUM', n.math('SUBTRACT', T, trel), 0.0)
    p0, vel, spin = _attr(n, 'p0'), _attr(n, 'vel'), _attr(n, 'spin')
    drift = n.vmath('SCALE', vel, None)
    n.set(drift.node.inputs['Scale'], tau)
    a1 = n.math('ADD', n.math('MULTIPLY', tau, 2.1), ph)
    a2 = n.math('ADD', n.math('MULTIPLY', tau, 1.6), n.math('MULTIPLY', ph, 1.7))
    a3 = n.math('ADD', n.math('MULTIPLY', tau, 2.9), n.math('MULTIPLY', ph, 0.6))
    flut = n.node('ShaderNodeCombineXYZ', n.math('MULTIPLY', n.math('SINE', a1), 0.12),
                  n.math('MULTIPLY', n.math('COSINE', a2), 0.12), n.math('MULTIPLY', n.math('SINE', a3), 0.06)).outputs[0]
    flut = n.vmath('SCALE', flut, None)
    n.set(flut.node.inputs['Scale'], n.math('MINIMUM', tau, 1.0))
    pos = n.vmath('ADD', n.vmath('ADD', p0, drift), flut)
    if box is not None:
        wr = n.node('ShaderNodeVectorMath', props={'operation': 'WRAP'})
        n.set(wr.inputs[0], pos)
        wr.inputs[1].default_value = box[1]
        wr.inputs[2].default_value = box[0]
        pos = wr.outputs[0]
    sp = n.node('GeometryNodeSetPosition')
    n.set(sp.inputs['Geometry'], gi.outputs[0])
    n.set(sp.inputs['Position'], pos)
    m2p = n.node('GeometryNodeMeshToPoints')
    n.set(m2p.inputs['Mesh'], sp.outputs[0])
    oi = n.node('GeometryNodeObjectInfo')
    oi.inputs['Object'].default_value = inst
    io = n.node('GeometryNodeInstanceOnPoints')
    n.set(io.inputs['Points'], m2p.outputs[0])
    n.set(io.inputs['Instance'], oi.outputs['Geometry'])
    rot = n.vmath('ADD', n.node('ShaderNodeCombineXYZ', ph, n.math('MULTIPLY', ph, 2.3), n.math('MULTIPLY', ph, 0.7)).outputs[0],
                  n.vmath('SCALE', spin, None))
    # scale spin by time
    spn = [l.from_node for l in rot.node.inputs[1].links][0]
    n.set(spn.inputs['Scale'], T)
    n.set(io.inputs['Rotation'], rot)
    scl = _attr(n, 'size', 'FLOAT')
    n.set(io.inputs['Scale'], scl)
    rv = n.node('FunctionNodeRandomValue', props={'data_type': 'FLOAT'})
    st = n.node('GeometryNodeStoreNamedAttribute', props={'data_type': 'FLOAT', 'domain': 'INSTANCE'})
    n.set(st.inputs['Geometry'], io.outputs[0])
    n.set(st.inputs['Name'], 'rnd')
    n.set(st.inputs['Value'], rv.outputs['Value'])
    n.set(go.inputs[0], st.outputs[0])
    mod = ob.modifiers.new(name, 'NODES')
    mod.node_group = ng
    return ob


def petals(tree_tips=None, gust_t=17.45):
    C = coll('FX')
    pm = petal_mesh(bpy.data.collections.new('PetalSrc'))
    r = np.random.default_rng(17)
    # ambient: slow drift through a box around the tree and clearing
    N = 700
    lo, hi = np.array([-6.0, -4.0, -0.2]), np.array([8.0, 10.0, 5.0])
    p0 = r.uniform(lo, hi, (N, 3))
    vel = np.c_[r.uniform(0.15, 0.4, N), r.uniform(-0.25, -0.05, N), r.uniform(-0.35, -0.2, N)]
    petal_field('PetalsAmbient', np.zeros((N, 3)), {
        'p0': ('FLOAT_VECTOR', p0), 'vel': ('FLOAT_VECTOR', vel), 'spin': ('FLOAT_VECTOR', r.normal(0, 2.5, (N, 3))),
        'trel': ('FLOAT', np.full(N, -60.0)), 'phase': ('FLOAT', r.uniform(0, 6.28, N)),
        'size': ('FLOAT', r.uniform(0.8, 1.3, N))}, pm, box=(tuple(lo), tuple(hi)))
    # gust: petals released from the canopy, blown across the clearing toward the camera side
    pts = np.array([v.co[:] for v in bpy.data.objects['BlossomPoints'].data.vertices])
    idx = r.choice(len(pts), min(4500, len(pts) * 2), replace=True)
    p0 = pts[idx] + r.normal(0, 0.08, (len(idx), 3))
    N = len(p0)
    trel = gust_t + r.gamma(2.0, 0.22, N)
    vel = np.c_[r.uniform(-2.6, -1.2, N), r.uniform(-2.2, -0.9, N), r.uniform(-0.25, 0.5, N)]
    petal_field('PetalsGust', np.zeros((N, 3)), {
        'p0': ('FLOAT_VECTOR', p0), 'vel': ('FLOAT_VECTOR', vel), 'spin': ('FLOAT_VECTOR', r.normal(0, 4.0, (N, 3))),
        'trel': ('FLOAT', trel), 'phase': ('FLOAT', r.uniform(0, 6.28, N)),
        'size': ('FLOAT', r.uniform(0.85, 1.35, N))}, pm)


def straw_bits(hit, t_hit, n=26):
    """Short straw slivers knocked loose by the hit: ballistic, keyed per frame, settle on the ground."""
    C = coll('FX')
    r = np.random.default_rng(23)
    m = bpy.data.materials['Straw']
    obs = []
    for i in range(n):
        L = r.uniform(0.02, 0.05)
        V, F = [], []
        for k in range(5):
            u = k / 4
            for s in range(4):
                a = s * math.pi / 2
                V.append((0.0012 * math.cos(a), L * (u - 0.5), 0.0012 * math.sin(a)))
        for k in range(4):
            for s in range(4):
                a, b = k * 4 + s, k * 4 + (s + 1) % 4
                F.append((a, b, b + 4, a + 4))
        ob = mesh_obj(f'Straw{i:02d}', V, F, C)
        ob.data.materials.append(m)
        ob.rotation_mode = 'XYZ'
        v = np.array([r.normal(0, 0.6), r.uniform(-1.4, -0.4), r.uniform(0.2, 1.3)])
        w = r.normal(0, 18, 3)
        p = np.array(hit) + r.normal(0, 0.03, 3) + np.array([0, -0.02, 0])
        for f in range(int(T(t_hit)) - 1, int(T(t_hit + 1.4))):
            t = (f - 1) / FPS - t_hit
            if t < 0:
                ob.scale = (0, 0, 0)
                ob.keyframe_insert('scale', frame=f)
                continue
            q = p + v * t + np.array([0, 0, -4.9 * t * t]) * 0.6
            gz = world.ground_z(q[0], q[1]) + 0.004
            landed = q[2] <= gz
            if landed:
                q[2] = gz
            ob.location = q
            ob.rotation_euler = tuple(w * min(t, 0.5))
            ob.scale = (1, 1, 1)
            ob.keyframe_insert('location', frame=f)
            ob.keyframe_insert('rotation_euler', frame=f)
            ob.keyframe_insert('scale', frame=f)
        obs.append(ob)
    return obs
