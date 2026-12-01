"""Character toolkit: SDF parts -> clean quad meshes, armature, smooth skin weights, shared materials."""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector, Matrix
from lib import *


# ------------------------------------------------------------------ armature
class Rig:
    def __init__(self, name, coll_):
        ad = bpy.data.armatures.new(name)
        self.ob = bpy.data.objects.new(name, ad)
        coll_.objects.link(self.ob)
        self.bones = {}
        self.coll = coll_

    def bone(self, name, head, tail, parent=None, roll=0.0, deform=True):
        self.bones[name] = (np.array(head, float), np.array(tail, float), parent, roll, deform)

    def build(self):
        bpy.context.view_layer.objects.active = self.ob
        self.ob.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        eb = self.ob.data.edit_bones
        for name, (h, t, p, roll, dfm) in self.bones.items():
            b = eb.new(name)
            b.head, b.tail, b.roll = Vector(h), Vector(t), roll
            b.use_deform = dfm
        for name, (h, t, p, roll, dfm) in self.bones.items():
            if p:
                eb[name].parent = eb[p]
        bpy.ops.object.mode_set(mode='OBJECT')
        for pb in self.ob.pose.bones:
            pb.rotation_mode = 'XYZ'
        return self.ob


def skin(ob, rig, weights):
    """weights: dict bone -> array(nverts)."""
    for bn, w in weights.items():
        vg = ob.vertex_groups.get(bn) or ob.vertex_groups.new(name=bn)
        for i, x in enumerate(w):
            if x > 1e-4:
                vg.add([i], float(x), 'REPLACE')
    ob.parent = rig.ob
    m = ob.modifiers.new('Armature', 'ARMATURE')
    m.object = rig.ob
    # keep armature first
    while ob.modifiers[0].name != 'Armature':
        bpy.ops.object.modifier_move_up({'object': ob}, modifier='Armature') if False else None
        ob.modifiers.move(len(ob.modifiers) - 1, 0)
    return m


def seg_dist(P, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    h = np.clip(((P - a) @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(P - a - h[:, None] * ba, axis=1), h


def chain_weights(P, segs, power=8.0):
    """segs: list of (bone, head, tail). Inverse-distance^power blend -> smooth joints."""
    D = np.stack([seg_dist(P, a, b)[0] for _, a, b in segs], 1) + 1e-3
    W = 1.0 / D ** power
    W /= W.sum(1, keepdims=True)
    return {segs[i][0]: W[:, i] for i in range(len(segs))}


def rigid(P, bone):
    return {bone: np.ones(len(P))}


def part(name, sdf, center, coll_, n=40, radius=1.0, relax=25, mats=(), subd=(1, 2)):
    P, F = sdf_mesh(sdf, center, n=n, radius=radius, relax=relax)
    ob = mesh_obj(name, P, F, coll_)
    for m in mats:
        ob.data.materials.append(m)
    if subd:
        add_subsurf(ob, *subd)
    return ob, P


def verts(ob):
    return np.array([v.co[:] for v in ob.data.vertices])


# ------------------------------------------------------------------ materials
def rest_coords(n):
    """Undeformed rest position stored per vertex: textures stick to the skin while it bends."""
    return n.node('ShaderNodeAttribute', props={'attribute_name': 'rest'}).outputs['Vector']


def store_rest(ob):
    P = verts(ob)
    a = ob.data.attributes.get('rest') or ob.data.attributes.new('rest', 'FLOAT_VECTOR', 'POINT')
    a.data.foreach_set('vector', P.reshape(-1).astype(np.float32))


def fabric_mat(name, base, dark, weave=320.0, sheen=0.6, wear='#ffffff', wear_amt=0.12, rough=0.82):
    m, n = new_mat(name)
    tc = rest_coords(n)
    w1 = n.node('ShaderNodeTexWave', n.node('ShaderNodeMapping', tc, Scale=(weave, weave, weave)).outputs[0],
                Scale=1.0, Distortion=0.6, Detail=1.0, props={'bands_direction': 'X'})
    w2 = n.node('ShaderNodeTexWave', n.node('ShaderNodeMapping', tc, Scale=(weave, weave, weave)).outputs[0],
                Scale=1.0, Distortion=0.6, Detail=1.0, props={'bands_direction': 'Z'})
    weavev = n.math('MULTIPLY', w1.outputs[1], w2.outputs[1])
    big = n.noise(tc, 6.0, 6, 0.6)
    mid = n.noise(tc, 40.0, 4, 0.55)
    col = n.mix(big.outputs[0], hexc(dark), hexc(base))
    col = n.mix(n.math('MULTIPLY', mid.outputs[0], 0.35), col, hexc(dark))
    # dust / sun-bleach on high-curvature areas via pointiness
    pt = n.node('ShaderNodeNewGeometry').outputs['Pointiness']
    wearf = n.math('MULTIPLY', n.smooth(pt, 0.52, 0.6), wear_amt)
    col = n.mix(wearf, col, hexc(wear))
    col = n.mix(n.math('MULTIPLY', weavev, 0.18), col, hexc(dark))
    bump = n.node('ShaderNodeBump', Strength=0.35, Distance=0.0015, Height=weavev)
    bump2 = n.node('ShaderNodeBump', Strength=0.2, Distance=0.004, Height=mid.outputs[0], Normal=bump.outputs[0])
    sh = principled(n, **{'Base Color': col, 'Roughness': rough, 'Normal': bump2.outputs[0],
                          'Sheen Weight': sheen, 'Sheen Roughness': 0.45, 'Sheen Tint': (1, 1, 1, 1),
                          'Specular IOR Level': 0.3})
    n.out(sh)
    return m


def skin_mat(name, base='#f1c3a0', blush='#e98a7c', blush_amt=0.0):
    m, n = new_mat(name)
    tc = rest_coords(n)
    ns = n.noise(tc, 18.0, 6, 0.55)
    pores = n.noise(tc, 900.0, 2, 0.5)
    col = n.mix(n.math('MULTIPLY', ns.outputs[0], 0.35), hexc(base), hexc(blush))
    if blush_amt:
        bl = n.node('ShaderNodeAttribute', props={'attribute_name': 'blush'}).outputs['Fac']
        col = n.mix(n.math('MULTIPLY', bl, blush_amt), col, hexc(blush))
    bump = n.node('ShaderNodeBump', Strength=0.08, Distance=0.0005, Height=pores.outputs[0])
    sh = principled(n, **{'Base Color': col, 'Roughness': 0.48, 'Normal': bump.outputs[0],
                          'Subsurface Weight': 1.0, 'Subsurface Radius': (1.0, 0.42, 0.25),
                          'Subsurface Scale': 0.012, 'Specular IOR Level': 0.45,
                          'Coat Weight': 0.05, 'Coat Roughness': 0.35})
    try:
        sh.subsurface_method = 'RANDOM_WALK_SKIN'
    except Exception:
        pass
    n.out(sh)
    return m


def eye_mat(name, iris='#7a4a22', iris2='#c08a3e'):
    """Procedural eye on a sphere whose forward axis is -Y in object space: sclera, limbal ring,
    radial iris fibres, pupil, clear coat for the catch-light."""
    m, n = new_mat(name)
    tc = n.node('ShaderNodeTexCoord').outputs['Object']
    nv = n.vmath('NORMALIZE', tc)
    sep = n.node('ShaderNodeSeparateXYZ', nv)
    # angle from forward (-Y)
    ang = n.math('ARCCOSINE', n.math('MULTIPLY', sep.outputs[1], -1.0))
    az = n.math('ARCTAN2', sep.outputs[2], sep.outputs[0])
    IR, PR = 0.62, 0.27   # iris / pupil angular radius (rad)
    fib = n.node('ShaderNodeTexNoise', n.node('ShaderNodeCombineXYZ', n.math('MULTIPLY', az, 14.0), n.math('MULTIPLY', ang, 3.0), 0.0).outputs[0],
                 Scale=3.0, Detail=6.0, Roughness=0.6)
    radial = n.math('DIVIDE', n.math('SUBTRACT', ang, PR), IR - PR)
    irisc = n.mix(n.math('ADD', n.math('MULTIPLY', fib.outputs[0], 0.9), n.math('MULTIPLY', radial, -0.35)), hexc(iris), hexc(iris2))
    irisc = n.mix(n.math('MULTIPLY', n.smooth(radial, 0.75, 1.0), 0.8), irisc, hexc('#2a1a10'))
    pupil = n.smooth(ang, PR + 0.02, PR - 0.02)
    col = n.mix(pupil, irisc, hexc('#050404'))
    vein = n.noise(tc, 60.0, 8, 0.7).outputs[0]
    sclera = n.mix(n.math('MULTIPLY', n.math('MULTIPLY', n.smooth(vein, 0.62, 0.7), n.smooth(ang, 1.0, 1.6)), 0.25),
                   hexc('#f4eee8'), hexc('#d99a90'))
    sclera = n.mix(n.math('MULTIPLY', n.smooth(ang, 1.1, 1.9), 0.35), sclera, hexc('#c9b5ac'))
    irism = n.smooth(ang, IR + 0.03, IR - 0.03)
    col = n.mix(irism, sclera, col)
    sh = principled(n, **{'Base Color': col, 'Roughness': 0.3, 'Subsurface Weight': n.math('MULTIPLY', n.math('SUBTRACT', 1, irism), 0.5),
                          'Subsurface Radius': (1.0, 0.5, 0.4), 'Subsurface Scale': 0.004,
                          'Coat Weight': 1.0, 'Coat Roughness': 0.02, 'Coat IOR': 1.38})
    n.out(sh)
    return m


def hair_mat(name, melanin=0.05, rough=0.35, tint='#ffffff'):
    m, n = new_mat(name)
    try:
        h = n.node('ShaderNodeBsdfHairPrincipled', props={'parametrization': 'MELANIN'})
        n.set(h.inputs['Melanin'], melanin)
        n.set(h.inputs['Melanin Redness'], 0.3)
        n.set(h.inputs['Tint'], hexc(tint))
        n.set(h.inputs['Roughness'], rough)
        n.set(h.inputs['Radial Roughness'], 0.5)
        n.set(h.inputs['Coat'], 0.15)
        n.set(h.inputs['Random Roughness'], 0.2)
        n.set(h.inputs['Random Color'], 0.15)
    except Exception as e:
        print('hair bsdf fallback', e)
        h = principled(n, **{'Base Color': hexc(tint), 'Roughness': rough})
    n.out(h)
    return m


def solid_mat(name, col, rough=0.6, sss=0.0, sheen=0.0, metal=0.0):
    m, n = new_mat(name)
    tc = rest_coords(n)
    ns = n.noise(tc, 30.0, 6, 0.6)
    c = n.mix(n.math('MULTIPLY', ns.outputs[0], 0.25), hexc(col), (0.05, 0.04, 0.03))
    bump = n.node('ShaderNodeBump', Strength=0.1, Distance=0.002, Height=ns.outputs[0])
    n.out(principled(n, **{'Base Color': c, 'Roughness': rough, 'Subsurface Weight': sss, 'Sheen Weight': sheen,
                           'Metallic': metal, 'Normal': bump.outputs[0]}))
    return m


# ------------------------------------------------------------------ geometry helpers
def snap_opening(ob, sdf, inside_fn, to_edge_fn, relax=12):
    """Delete faces inside an opening, then slide boundary verts exactly onto the opening contour
    (along the surface) and relax them so the cut edge is a smooth curve, not stair steps."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.faces.ensure_lookup_table()
    kill = [f for f in bm.faces if inside_fn(np.array(f.calc_center_median()[:])[None])[0]]
    bmesh.ops.delete(bm, geom=kill, context='FACES')
    bm.verts.ensure_lookup_table()
    bnd = [v for v in bm.verts if v.is_boundary]
    for it in range(relax):
        P = np.array([v.co[:] for v in bnd])
        Q = to_edge_fn(P)
        Q = Q - sdf(Q)[:, None] * sdf_grad(sdf, Q)
        for v, q in zip(bnd, Q):
            v.co = Vector(q)
        # tangential smoothing of the ring
        new = []
        for v in bnd:
            nb = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            new.append((np.array(v.co[:]) * 0.5 + 0.25 * sum(np.array(x.co[:]) for x in nb)) if len(nb) == 2 else np.array(v.co[:]))
        for v, q in zip(bnd, new):
            v.co = Vector(q)
    # final exact snap
    P = np.array([v.co[:] for v in bnd])
    Q = to_edge_fn(P)
    Q = Q - sdf(Q)[:, None] * sdf_grad(sdf, Q)
    for v, q in zip(bnd, Q):
        v.co = Vector(q)
    # relax the first interior ring so quads near the edge are even
    ring = set()
    for v in bnd:
        for e in v.link_edges:
            o = e.other_vert(v)
            if not o.is_boundary:
                ring.add(o)
    for _ in range(4):
        for v in ring:
            nb = [e.other_vert(v) for e in v.link_edges]
            avg = sum((x.co for x in nb), Vector()) / len(nb)
            v.co = v.co.lerp(avg, 0.5)
        P = np.array([v.co[:] for v in ring])
        P = P - sdf(P)[:, None] * sdf_grad(sdf, P)
        for v, q in zip(ring, P):
            v.co = Vector(q)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def sphere_patch(name, coll_, r, el0, el1, az0, az1, nu=24, nv=10):
    """Lat-long spherical patch in a frame where forward is -Y, up is +Z.
    Elevation el (rad, + up), azimuth az (rad, + toward +X)."""
    V, F = [], []
    for i in range(nv + 1):
        el = el0 + (el1 - el0) * i / nv
        for j in range(nu + 1):
            az = az0 + (az1 - az0) * j / nu
            V.append((r * math.cos(el) * math.sin(az), -r * math.cos(el) * math.cos(az), r * math.sin(el)))
    for i in range(nv):
        for j in range(nu):
            a = i * (nu + 1) + j
            F.append((a, a + 1, a + nu + 2, a + nu + 1))
    return mesh_obj(name, V, F, coll_)


def ribbon(name, coll_, path, width, nw=3, normal=(0, 1, 0)):
    path = np.asarray(path, float)
    T_ = np.gradient(path, axis=0)
    T_ /= np.linalg.norm(T_, axis=1, keepdims=True)
    V, F, UV = [], [], []
    nrm = np.array(normal, float)
    for i, p in enumerate(path):
        side = np.cross(T_[i], nrm)
        side /= np.linalg.norm(side)
        w = width(i / (len(path) - 1)) if callable(width) else width
        for j in range(nw + 1):
            s = (j / nw - 0.5) * w
            V.append(p + side * s)
            UV.append((j / nw, i / (len(path) - 1)))
    for i in range(len(path) - 1):
        for j in range(nw):
            a = i * (nw + 1) + j
            F.append((a, a + 1, a + nw + 2, a + nw + 1))
    ob = mesh_obj(name, V, F, coll_)
    uvl = ob.data.uv_layers.new(name='UVMap')
    for li, lp in enumerate(ob.data.loops):
        uvl.data[li].uv = UV[lp.vertex_index]
    return ob


def join(obs, name):
    ctx = bpy.context
    for o in ctx.selected_objects:
        o.select_set(False)
    for o in obs:
        o.select_set(True)
    ctx.view_layer.objects.active = obs[0]
    bpy.ops.object.join()
    obs[0].name = name
    return obs[0]


def apply_mods(ob):
    ctx = bpy.context
    ctx.view_layer.objects.active = ob
    for m in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)


def hair_curves(name, coll_, roots, dirs, lengths, segs=5, radius=0.0012, curl=None, droop=0.0, seed=0, clump=0.75, nclump=None):
    """Create a Curves (hair) object: strands grown from roots along dirs, with gravity droop and clumped noise."""
    r = np.random.default_rng(seed)
    cv = bpy.data.hair_curves.new(name)
    N = len(roots)
    cv.add_curves([segs + 1] * N)
    pos = np.zeros((N, segs + 1, 3))
    jit = r.normal(0, 0.05, (N, 3))
    for k in range(segs + 1):
        u = k / segs
        bend = np.array([0, 0, -droop]) * u ** 2
        jitter = jit * u
        d = dirs + jitter + (curl(u) if curl else 0)
        pos[:, k] = roots + d * (lengths[:, None] * u) + bend * lengths[:, None]
    # clumping: strands converge toward their clump guide toward the tips
    K = nclump or max(8, N // 60)
    gi = r.choice(N, K, replace=False)
    D2 = ((roots[:, None, :] - roots[None, gi, :]) ** 2).sum(-1)
    own = gi[np.argmin(D2, 1)]
    amt = clump * r.uniform(0.6, 1.0, N)
    for k in range(segs + 1):
        u = k / segs
        w = (amt * u ** 1.3)[:, None]
        g = pos[own, k] - roots[own] + roots     # guide shape translated to this root
        pos[:, k] = pos[:, k] * (1 - w) + (g * 0.5 + pos[own, k] * 0.5) * w
    cv.attributes['position'].data.foreach_set('vector', pos.reshape(-1).astype(np.float32))
    rad = np.zeros((N, segs + 1))
    for k in range(segs + 1):
        rad[:, k] = radius * (1 - 0.85 * k / segs)
    try:
        cv.attributes['radius'].data.foreach_set('value', rad.reshape(-1).astype(np.float32))
    except KeyError:
        a = cv.attributes.new('radius', 'FLOAT', 'POINT')
        a.data.foreach_set('value', rad.reshape(-1).astype(np.float32))
    ob = bpy.data.objects.new(name, cv)
    coll_.objects.link(ob)
    return ob


def parent_to_bone(ob, rig, bone):
    bpy.context.view_layer.update()
    mw = ob.matrix_world.copy()
    ob.parent = rig.ob
    ob.parent_type = 'BONE'
    ob.parent_bone = bone
    b = rig.ob.data.bones[bone]
    ob.matrix_parent_inverse = (rig.ob.matrix_world @ b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted()
    ob.matrix_world = mw
