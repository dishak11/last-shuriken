"""World: mountain clearing at dawn. Terrain, grass, cherry tree, blossoms, rocks, target, shuriken, sky, mist."""
import bpy, math
import numpy as np
from mathutils import Vector, Matrix, Euler
from lib import *

RNG = np.random.default_rng(7)
TARGET = Vector((0.0, 6.5, 0.0))       # post base
TARGET_C = Vector((0.0, 6.42, 0.92))   # centre of target face
ROCK = Vector((-2.7, 3.1, 0.0))        # master's rock

# ------------------------------------------------------------------ noise
class Fbm:
    """Smooth deterministic 2D/3D noise from random sinusoids (cheap, no grid artefacts)."""

    def __init__(self, seed, n=48, f0=0.1, f1=3.0):
        r = np.random.default_rng(seed)
        self.k = r.normal(size=(n, 3))
        self.k /= np.linalg.norm(self.k, axis=1, keepdims=True)
        f = np.exp(r.uniform(np.log(f0), np.log(f1), n))
        self.k *= f[:, None] * 2 * np.pi
        self.a = 1.0 / f ** 1.0
        self.a /= np.sqrt((self.a ** 2).sum() / 2)
        self.p = r.uniform(0, 2 * np.pi, n)

    def __call__(self, P):
        P = np.atleast_2d(P)
        if P.shape[1] == 2:
            P = np.c_[P, np.zeros(len(P))]
        return np.sin(P @ self.k.T + self.p) @ self.a


HN = Fbm(11, f0=0.02, f1=0.6)
HN2 = Fbm(12, f0=0.3, f1=4.0)


def height(x, y):
    P = np.c_[x, y]
    h = 0.25 * HN(P) + 0.03 * HN2(P)
    r = np.hypot(x - 0.0, y - 3.5)
    flat = np.clip((r - 5.0) / 6.0, 0, 1) ** 2
    h = h * (0.25 + 0.75 * flat)
    # ledge: ground drops away into the valley beyond y ~ 13
    drop = np.clip((y - 13.0) / 10.0, 0, None)
    h -= 9.0 * drop ** 1.6
    # gentle rise behind camera and to the sides
    h += 0.05 * np.clip(-y - 3, 0, None) ** 1.3 + 0.04 * np.clip(abs(x) - 9, 0, None) ** 1.4
    return h


def ground_z(x, y):
    return float(height(np.array([x]), np.array([y]))[0])


# ------------------------------------------------------------------ terrain
def terrain(C):
    # non-uniform grid: dense near the action, sparse far away
    def axis(lo, hi, c, n):
        u = np.linspace(-1, 1, n)
        s = np.sign(u) * np.abs(u) ** 1.8
        return c + s * (hi - lo) / 2
    xs = axis(-60, 60, 0, 260)
    ys = np.linspace(0, 1, 300) ** 1.6 * 95 - 25
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    Z = height(X.ravel(), Y.ravel()).reshape(X.shape)
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    nx, ny = X.shape
    F = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            F.append((a, a + ny, a + ny + 1, a + 1))
    ob = mesh_obj('Terrain', V, F, C)
    me = ob.data
    # grass density: bare packed dirt around the throwing line + under target
    x, y = V[:, 0], V[:, 1]
    path = np.exp(-((x * 1.3) ** 2) / 1.0) * ((y > -1.5) & (y < 7.2))
    spot = np.exp(-((x) ** 2 + (y - 0.0) ** 2) / 1.6)
    tgt = np.exp(-((x) ** 2 + (y - 6.5) ** 2) / 0.9)
    rock = np.exp(-((x - ROCK.x) ** 2 + (y - ROCK.y) ** 2) / 1.2)
    far = np.clip(1 - (np.hypot(x, y - 4) - 22) / 6, 0, 1)
    dens = np.clip(1 - 0.85 * path - spot - tgt - 0.7 * rock, 0, 1) * far
    dens *= np.clip(0.55 + 0.6 * Fbm(31, f0=0.15, f1=1.0)(np.c_[x, y]), 0, 1)
    at = me.attributes.new('grass', 'FLOAT', 'POINT')
    at.data.foreach_set('value', dens.astype(np.float32))
    dirt = me.attributes.new('dirt', 'FLOAT', 'POINT')
    dirt.data.foreach_set('value', np.clip(0.9 * path + spot + tgt + 0.4 * rock, 0, 1).astype(np.float32))
    ob.data.materials.append(ground_mat())
    return ob


def ground_mat():
    m, n = new_mat('Ground')
    tc = n.node('ShaderNodeTexCoord').outputs['Object']
    dirt = n.node('ShaderNodeAttribute', props={'attribute_name': 'dirt'}).outputs['Fac']
    n1 = n.noise(tc, 0.8, 6, 0.6)
    n2 = n.noise(tc, 9.0, 8, 0.65)
    n3 = n.noise(tc, 45.0, 4, 0.5)
    grassc = n.mix(n1.outputs[0], hexc('#3d5a26'), hexc('#5d6e2c'))
    grassc = n.mix(n.math('MULTIPLY', n2.outputs[0], 0.6), grassc, hexc('#4a3f25'))
    soil = n.mix(n2.outputs[0], hexc('#5a4632'), hexc('#7a6247'))
    soil = n.mix(n.math('MULTIPLY', n3.outputs[0], 0.5), soil, hexc('#3b2e22'))
    dmask = n.smooth(n.math('ADD', dirt, n.math('MULTIPLY', n.math('SUBTRACT', n1.outputs[0], 0.5), 0.5)), 0.2, 0.75)
    col = n.mix(dmask, grassc, soil)
    bump1 = n.node('ShaderNodeBump', Strength=0.35, Distance=0.02, Height=n3.outputs[0])
    bump = n.node('ShaderNodeBump', Strength=0.25, Distance=0.05, Height=n2.outputs[0], Normal=bump1.outputs[0])
    sh = principled(n, **{'Base Color': col, 'Roughness': 0.92, 'Normal': bump.outputs[0]})
    n.out(haze(n, sh, 70.0, 22.0, 0.8))
    return m


def fix_smoothstep(m):
    pass


# ------------------------------------------------------------------ geometry-node scatter
def gn_input(node, name):
    for s in node.inputs:
        if s.name == name and s.enabled:
            return s
    raise KeyError(name)


def scatter(target_ob, inst_coll, density, attr=None, seed=0, scale=(0.8, 1.3), dist_min=0.0,
            align_up=True, name='Scatter', tilt=0.25):
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    n = NB(ng)
    gi = n.node('NodeGroupInput')
    go = n.node('NodeGroupOutput')
    dp = n.node('GeometryNodeDistributePointsOnFaces', props={'distribute_method': 'POISSON'})
    n.set(dp.inputs['Mesh'], gi.outputs[0])
    n.set(gn_input(dp, 'Distance Min'), dist_min or 0.5 / math.sqrt(density))
    n.set(gn_input(dp, 'Density Max'), density)
    if attr:
        na = n.node('GeometryNodeInputNamedAttribute', props={'data_type': 'FLOAT'})
        n.set(na.inputs['Name'], attr)
        n.set(gn_input(dp, 'Density Factor'), na.outputs['Attribute'])
    n.set(dp.inputs['Seed'], seed)
    ci = n.node('GeometryNodeCollectionInfo', props={'transform_space': 'ORIGINAL'})
    ci.inputs['Collection'].default_value = inst_coll
    ci.inputs['Separate Children'].default_value = True
    ci.inputs['Reset Children'].default_value = True
    io = n.node('GeometryNodeInstanceOnPoints')
    n.set(io.inputs['Points'], dp.outputs['Points'])
    n.set(io.inputs['Instance'], ci.outputs[0])
    io.inputs['Pick Instance'].default_value = True
    rid = n.node('FunctionNodeRandomValue', props={'data_type': 'INT'})
    n.set(gn_input(rid, 'Min'), 0)
    n.set(gn_input(rid, 'Max'), 100)
    n.set(gn_input(rid, 'Seed'), seed + 1)
    n.set(io.inputs['Instance Index'], rid.outputs['Value'])
    rr = n.node('FunctionNodeRandomValue', props={'data_type': 'FLOAT_VECTOR'})
    n.set(gn_input(rr, 'Min'), (-tilt, -tilt, 0))
    n.set(gn_input(rr, 'Max'), (tilt, tilt, 2 * math.pi))
    n.set(gn_input(rr, 'Seed'), seed + 2)
    n.set(io.inputs['Rotation'], rr.outputs[0])
    rs = n.node('FunctionNodeRandomValue', props={'data_type': 'FLOAT'})
    n.set(gn_input(rs, 'Min'), scale[0])
    n.set(gn_input(rs, 'Max'), scale[1])
    n.set(gn_input(rs, 'Seed'), seed + 3)
    n.set(io.inputs['Scale'], [o for o in rs.outputs if o.enabled][0])
    rv = n.node('FunctionNodeRandomValue', props={'data_type': 'FLOAT'})
    n.set(gn_input(rv, 'Seed'), seed + 4)
    st = n.node('GeometryNodeStoreNamedAttribute', props={'data_type': 'FLOAT', 'domain': 'INSTANCE'})
    n.set(st.inputs['Geometry'], io.outputs[0])
    n.set(st.inputs['Name'], 'rnd')
    n.set(gn_input(st, 'Value'), [o for o in rv.outputs if o.enabled][0])
    jg = n.node('GeometryNodeJoinGeometry')
    n.set(jg.inputs[0], gi.outputs[0])
    n.links.new(st.outputs[0], jg.inputs[0])
    n.set(go.inputs[0], jg.outputs[0])
    mod = target_ob.modifiers.new(name, 'NODES')
    mod.node_group = ng
    return mod


# ------------------------------------------------------------------ grass
def grass_mat():
    m, n = new_mat('Grass')
    rnd = n.node('ShaderNodeAttribute', props={'attribute_name': 'rnd', 'attribute_type': 'INSTANCER'}).outputs['Fac']
    uv = n.node('ShaderNodeUVMap').outputs[0]
    sep = n.node('ShaderNodeSeparateXYZ', uv)
    tip = sep.outputs[1]
    base = n.ramp(rnd, [(0.0, hexc('#3e5c22')), (0.45, hexc('#58702a')), (0.8, hexc('#6f7a33')), (1.0, hexc('#8a7d45'))])
    col = n.mix(n.math('POWER', tip, 1.5), n.mix(0.6, base, hexc('#1f2d12')), base)
    col = n.mix(n.math('MULTIPLY', n.math('POWER', tip, 6), 0.5), col, hexc('#a99a5a'))
    sh = principled(n, **{'Base Color': col, 'Roughness': 0.55, 'Specular IOR Level': 0.35,
                          'Subsurface Weight': 0.0})
    tr = n.node('ShaderNodeBsdfTranslucent', n.mix(0.3, col, hexc('#9fbf3a')))
    mx = n.node('ShaderNodeMixShader', 0.3, sh, tr)
    n.out(mx)
    return m


def grass_blades(C):
    """A few clump variants, each 9-15 curved tapered blades with UV.y = 0 root .. 1 tip."""
    r = np.random.default_rng(3)
    mat = grass_mat()
    obs = []
    for v in range(6):
        V, F, UV = [], [], []
        nb = r.integers(9, 16)
        for b in range(nb):
            ang = r.uniform(0, 2 * np.pi)
            off = r.normal(0, 0.025, 2)
            h = r.uniform(0.07, 0.17)
            w = r.uniform(0.003, 0.006)
            lean = r.uniform(0.05, 0.5)
            d = np.array([np.cos(ang), np.sin(ang), 0])
            side = np.array([-d[1], d[0], 0])
            seg = 5
            base_i = len(V)
            for s in range(seg + 1):
                u = s / seg
                p = np.array([off[0], off[1], 0]) + d * lean * h * u ** 2 + np.array([0, 0, h * u * (1 - 0.15 * lean * u)])
                ww = w * (1 - u ** 1.6) + 0.0004
                for k in (-1, 1):
                    V.append(p + side * ww * k)
                    UV.append((0.5 + 0.5 * k, u))
            for s in range(seg):
                a = base_i + 2 * s
                F.append((a, a + 1, a + 3, a + 2))
        ob = mesh_obj(f'GrassClump{v}', V, F, C)
        uvl = ob.data.uv_layers.new(name='UVMap')
        loops = ob.data.loops
        for li, lp in enumerate(loops):
            uvl.data[li].uv = UV[lp.vertex_index]
        ob.data.materials.append(mat)
        obs.append(ob)
    return obs


# ------------------------------------------------------------------ cherry tree
def tube(name, path, radii, C, sides=10, mat=None):
    """Tapered tube along polyline path (Nx3) with parallel-transport frames, capped tip."""
    path = np.asarray(path, float)
    T_ = np.gradient(path, axis=0)
    T_ /= np.linalg.norm(T_, axis=1, keepdims=True)
    up = np.array([0, 0, 1.0]) if abs(T_[0][2]) < 0.9 else np.array([1.0, 0, 0])
    N = np.cross(T_[0], up); N /= np.linalg.norm(N)
    V, F = [], []
    for i, p in enumerate(path):
        if i:
            b = np.cross(T_[i - 1], T_[i])
            if np.linalg.norm(b) > 1e-6:
                b /= np.linalg.norm(b)
                ang = math.acos(np.clip(T_[i - 1] @ T_[i], -1, 1))
                N = np.array(Matrix.Rotation(ang, 3, Vector(b)) @ Vector(N))
        B = np.cross(T_[i], N)
        for s in range(sides):
            a = 2 * np.pi * s / sides
            V.append(p + radii[i] * (np.cos(a) * N + np.sin(a) * B))
    n = len(path)
    for i in range(n - 1):
        for s in range(sides):
            a, b = i * sides + s, i * sides + (s + 1) % sides
            F.append((a, b, b + sides, a + sides))
    tipc = len(V)
    V.append(path[-1] + T_[-1] * radii[-1] * 0.5)
    for s in range(sides):
        a, b = (n - 1) * sides + s, (n - 1) * sides + (s + 1) % sides
        F.append((a, b, tipc))
    return V, F


def cherry_tree(C, base=(4.3, 5.6)):
    r = np.random.default_rng(21)
    bz = ground_z(*base)
    allV, allF, tips = [], [], []

    def grow(p0, d, length, rad, depth):
        steps = max(4, int(length / 0.12))
        pts, rads = [np.array(p0)], [rad]
        dd = np.array(d, float)
        p = np.array(p0, float)
        for s in range(steps):
            dd = dd + r.normal(0, 0.13, 3) + np.array([0, 0, 0.02 if depth > 1 else -0.01])
            dd /= np.linalg.norm(dd)
            p = p + dd * length / steps
            pts.append(p.copy())
            rads.append(rad * (1 - 0.55 * (s + 1) / steps))
        V, F = tube('b', pts, rads, C, sides=max(6, 14 - 2 * depth))
        o = sum(len(x) for x in allV)
        allV.append(V)
        allF.extend([tuple(i + o for i in f) for f in F])
        if depth >= 5 or rad < 0.008:
            tips.append((np.array(pts), dd))
            return
        nkids = 3 if depth < 2 else r.integers(2, 5)
        for k in range(nkids):
            at = r.uniform(0.55, 1.0)
            idx = int(at * (len(pts) - 1))
            ax = np.cross(dd, r.normal(size=3)); ax /= np.linalg.norm(ax)
            nd = np.array(Matrix.Rotation(r.uniform(0.35, 0.8), 3, Vector(ax)) @ Vector(dd))
            nd[2] = nd[2] * 0.8 + 0.1
            grow(pts[idx], nd, length * r.uniform(0.6, 0.78), rads[idx] * 0.68, depth + 1)
        # lateral twigs for blossom density
        if depth >= 2:
            tips.append((np.array(pts), dd))

    grow((base[0], base[1], bz - 0.15), (-0.35, -0.05, 1.0), 2.4, 0.26, 0)
    grow((base[0] + 0.05, base[1], bz + 1.6), (0.5, 0.25, 0.8), 1.8, 0.16, 1)
    V = np.vstack(allV)
    ob = mesh_obj('CherryTree', V, allF, C)
    add_subsurf(ob, 1, 1)
    ob.data.materials.append(bark_mat())
    # roots flare
    blossoms(C, tips, r)
    return ob


def bark_mat():
    m, n = new_mat('Bark')
    tc = n.node('ShaderNodeTexCoord').outputs['Object']
    mp = n.node('ShaderNodeMapping', tc, Scale=(6, 6, 1.4)).outputs[0]
    w = n.node('ShaderNodeTexWave', mp, Scale=1.5, Distortion=6, Detail=6, props={'wave_type': 'BANDS', 'bands_direction': 'Z'})
    ns = n.noise(tc, 14, 8, 0.65)
    lent = n.node('ShaderNodeTexVoronoi', n.node('ShaderNodeMapping', tc, Scale=(3, 3, 22)).outputs[0], Scale=4)
    col = n.mix(w.outputs[1], hexc('#2d211b'), hexc('#4e3a2f'))
    col = n.mix(n.math('MULTIPLY', ns.outputs[0], 0.7), col, hexc('#5f5a4a'))
    moss = n.smooth(n.math('ADD', ns.outputs[0], n.node('ShaderNodeSeparateXYZ', n.node('ShaderNodeNewGeometry').outputs['Normal']).outputs[2]), 0.85, 1.25)
    col = n.mix(moss, col, hexc('#4d5f2a'))
    hgt = n.math('ADD', n.math('MULTIPLY', w.outputs[1], 0.6), n.math('MULTIPLY', lent.outputs[0], 0.3))
    bump = n.node('ShaderNodeBump', Strength=0.6, Distance=0.02, Height=hgt)
    sh = principled(n, **{'Base Color': col, 'Roughness': 0.85, 'Normal': bump.outputs[0]})
    n.out(sh)
    return m


def flower_mesh(C):
    """5-petal sakura flower (~3 cm) with notched petals, slightly cupped, plus a bud variant."""
    V, F, UV = [], [], []
    for p in range(5):
        a0 = 2 * np.pi * p / 5
        base = len(V)
        rows, cols = 4, 4
        for i in range(rows + 1):
            u = i / rows
            for j in range(cols + 1):
                v = j / cols - 0.5
                width = 0.55 * np.sin(np.pi * min(u * 0.9 + 0.1, 1)) ** 0.6
                rr = 0.015 * u
                notch = 0.0025 * np.exp(-(v * 8) ** 2) if i == rows else 0
                rr -= notch
                ang = a0 + v * width
                x, y = rr * np.cos(ang), rr * np.sin(ang)
                z = 0.004 * u ** 1.5 + 0.0015 * np.cos(v * np.pi)
                V.append((x, y, z))
                UV.append((u, v + 0.5))
        for i in range(rows):
            for j in range(cols):
                a = base + i * (cols + 1) + j
                F.append((a, a + 1, a + cols + 2, a + cols + 1))
    ob = mesh_obj('Flower', V, F, C)
    uvl = ob.data.uv_layers.new(name='UVMap')
    for li, lp in enumerate(ob.data.loops):
        uvl.data[li].uv = UV[lp.vertex_index]
    ob.data.materials.append(petal_mat())
    return ob


def petal_mat():
    m, n = new_mat('Petal')
    uv = n.node('ShaderNodeUVMap').outputs[0]
    u = n.node('ShaderNodeSeparateXYZ', uv).outputs[0]
    rnd = n.node('ShaderNodeAttribute', props={'attribute_name': 'rnd', 'attribute_type': 'INSTANCER'}).outputs['Fac']
    tipc = n.mix(rnd, hexc('#fbe7ee'), hexc('#f7cfdc'))
    col = n.mix(n.math('POWER', n.math('SUBTRACT', 1, u), 3), tipc, hexc('#e88aa6'))
    sh = principled(n, **{'Base Color': col, 'Roughness': 0.45, 'Sheen Weight': 0.3,
                          'Subsurface Weight': 0.0})
    tr = n.node('ShaderNodeBsdfTranslucent', n.mix(0.4, col, hexc('#ffd1dc')))
    n.out(n.node('ShaderNodeMixShader', 0.42, sh, tr))
    m.use_backface_culling = False
    return m


def blossoms(C, tips, r):
    pts = []
    for path, d in tips:
        n_ = len(path)
        for k in range(int(n_ * 0.35), n_):
            c = path[k]
            for _ in range(int(r.integers(2, 4))):
                off = r.normal(0, 0.07, 3)
                off[2] = abs(off[2]) * 0.5 + 0.02
                pts.append(c + off)
    pts = np.array(pts)
    pc = mesh_obj('BlossomPoints', pts, [], C, smooth=False)
    fc = bpy.data.collections.new('FlowerInst')
    fl = flower_mesh(fc)
    cl = flower_cluster(fc, fl, r)
    point_instancer(pc, cl, scale=(0.8, 1.35), name='Blossoms')
    print('blossom clusters', len(pts))
    return pc


def flower_cluster(C, fl, r):
    me = fl.data
    V0 = np.array([v.co[:] for v in me.vertices])
    F0 = [list(p.vertices) for p in me.polygons]
    UV0 = np.array([me.uv_layers[0].data[i].uv[:] for i in range(len(me.loops))])
    V, F, UVs = [], [], []
    for k in range(16):
        d = r.normal(size=3); d[2] = abs(d[2]) + 0.3; d /= np.linalg.norm(d)
        R = np.array(Vector((0, 0, 1)).rotation_difference(Vector(d)).to_matrix()) @ np.array(Matrix.Rotation(r.uniform(0, 6.28), 3, 'Z'))
        s = r.uniform(0.8, 1.15) * (0.55 if k >= 13 else 1.0)
        o = len(V)
        for v in V0:
            V.append(R @ (v * s) + d * 0.035 * r.uniform(0.6, 1.0) if False else R @ (v * s) + d * 0.03)
        for f in F0:
            F.append([i + o for i in f])
    ob = mesh_obj('FlowerCluster', V, F, C)
    uvl = ob.data.uv_layers.new(name='UVMap')
    nloop0 = len(me.loops)
    for li in range(len(ob.data.loops)):
        uvl.data[li].uv = UV0[li % nloop0]
    ob.data.materials.append(fl.data.materials[0])
    return ob


def point_instancer(pc, inst_ob, scale=(1, 1), name='Inst', rot_rand=True):
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    n = NB(ng)
    gi, go = n.node('NodeGroupInput'), n.node('NodeGroupOutput')
    m2p = n.node('GeometryNodeMeshToPoints')
    n.set(m2p.inputs['Mesh'], gi.outputs[0])
    oi = n.node('GeometryNodeObjectInfo')
    oi.inputs['Object'].default_value = inst_ob
    io = n.node('GeometryNodeInstanceOnPoints')
    n.set(io.inputs['Points'], m2p.outputs[0])
    n.set(io.inputs['Instance'], oi.outputs['Geometry'])
    rr = n.node('FunctionNodeRandomValue', props={'data_type': 'FLOAT_VECTOR'})
    n.set(gn_input(rr, 'Min'), (0, 0, 0))
    n.set(gn_input(rr, 'Max'), (2 * math.pi, 2 * math.pi, 2 * math.pi))
    n.set(io.inputs['Rotation'], rr.outputs[0])
    rs = n.node('FunctionNodeRandomValue', props={'data_type': 'FLOAT'})
    n.set(gn_input(rs, 'Min'), scale[0])
    n.set(gn_input(rs, 'Max'), scale[1])
    n.set(io.inputs['Scale'], [o for o in rs.outputs if o.enabled][0])
    rv = n.node('FunctionNodeRandomValue', props={'data_type': 'FLOAT'})
    n.set(gn_input(rv, 'Seed'), 9)
    st = n.node('GeometryNodeStoreNamedAttribute', props={'data_type': 'FLOAT', 'domain': 'INSTANCE'})
    n.set(st.inputs['Geometry'], io.outputs[0])
    n.set(st.inputs['Name'], 'rnd')
    n.set(gn_input(st, 'Value'), [o for o in rv.outputs if o.enabled][0])
    n.set(go.inputs[0], st.outputs[0])
    mod = pc.modifiers.new(name, 'NODES')
    mod.node_group = ng
    return mod


# ------------------------------------------------------------------ rocks
def rock(name, C, center, size, seed, squash=0.6):
    f = Fbm(seed, f0=0.4, f1=6.0)
    c = np.array(center, float)
    s = np.array(size, float)

    def sdf(P):
        q = (P - c) / s
        d = (np.linalg.norm(q, axis=1) - 1.0) * s.min()
        d += 0.06 * s.min() * f(P / s.min() * 0.6)
        # flatten top a little and bottom into ground
        d = smax(d, (P[:, 2] - (c[2] + s[2] * 0.82)), 0.08 * s.min())
        return d

    P, F = sdf_mesh(sdf, c, n=36, radius=s.max() * 2)
    ob = mesh_obj(name, P, F, C)
    add_subsurf(ob, 1, 2)
    ob.data.materials.append(rock_mat())
    return ob


_rock = None


def rock_mat():
    global _rock
    if _rock:
        return _rock
    m, n = new_mat('Rock')
    tc = n.node('ShaderNodeTexCoord').outputs['Object']
    ns = n.noise(tc, 3, 10, 0.62)
    ns2 = n.noise(tc, 30, 6, 0.6)
    vor = n.node('ShaderNodeTexVoronoi', tc, Scale=5, props={'feature': 'DISTANCE_TO_EDGE'})
    col = n.mix(ns.outputs[0], hexc('#5d5b56'), hexc('#8a857b'))
    col = n.mix(n.math('MULTIPLY', ns2.outputs[0], 0.5), col, hexc('#3f3c38'))
    nz = n.node('ShaderNodeSeparateXYZ', n.node('ShaderNodeNewGeometry').outputs['Normal']).outputs[2]
    moss = n.smooth(n.math('ADD', nz, n.math('MULTIPLY', ns.outputs[0], 0.8)), 0.95, 1.35)
    mosscol = n.mix(ns2.outputs[0], hexc('#3f5a22'), hexc('#6b7a2e'))
    col = n.mix(moss, col, mosscol)
    crack = n.smooth(vor.outputs[0], 0.0, 0.04)
    hgt = n.math('ADD', n.math('MULTIPLY', ns2.outputs[0], 0.4), n.math('MULTIPLY', crack, 0.3))
    bump = n.node('ShaderNodeBump', Strength=0.7, Distance=0.03, Height=hgt)
    rough = n.mix(moss, (0.75, 0.75, 0.75), (0.95, 0.95, 0.95))
    sh = principled(n, **{'Base Color': col, 'Roughness': n.node('ShaderNodeRGBToBW', rough).outputs[0],
                          'Normal': bump.outputs[0]})
    n.out(sh)
    _rock = m
    return m


# ------------------------------------------------------------------ target + shuriken
def target(C):
    obs = []
    # post
    gz = ground_z(TARGET.x, TARGET.y)
    path = [(TARGET.x, TARGET.y + 0.12, gz - 0.3 + 1.55 * i / 12) for i in range(13)]
    V, F = tube('post', path, [0.075] * 13, C, sides=16)
    post = mesh_obj('Post', V, F, C)
    add_subsurf(post, 1, 2)
    post.data.materials.append(wood_mat())
    # straw target disc: cylinder along -Y with rounded rim (SDF)
    c = np.array(TARGET_C)

    def sdf(P):
        q = P - c
        rxz = np.hypot(q[:, 0], q[:, 2])
        d2 = np.c_[rxz - 0.36, np.abs(q[:, 1]) - 0.06]
        out = np.linalg.norm(np.maximum(d2, 0), axis=1) + np.minimum(d2.max(1), 0)
        return out - 0.05

    P, Fc = sdf_mesh(sdf, c, n=56, radius=1.0)
    disc = mesh_obj('TargetDisc', P, Fc, C)
    add_subsurf(disc, 1, 2)
    disc.data.materials.append(straw_mat(c))
    # rope bindings around disc
    for k, ang in enumerate((0.55, -0.55)):
        ring = []
        for i in range(49):
            a = 2 * np.pi * i / 48
            r_ = 0.41
            ring.append(c + np.array([r_ * np.cos(a) * 0.15 + ang * 0.0, r_ * 0, 0]) * 0)
    obs += [post, disc]
    return obs


def wood_mat():
    m, n = new_mat('Wood')
    tc = n.node('ShaderNodeTexCoord').outputs['Object']
    mp = n.node('ShaderNodeMapping', tc, Scale=(18, 18, 1.2)).outputs[0]
    w = n.node('ShaderNodeTexWave', mp, Scale=1.2, Distortion=8, Detail=5, props={'bands_direction': 'Z'})
    ns = n.noise(tc, 25, 6, 0.6)
    col = n.mix(w.outputs[1], hexc('#4a3424'), hexc('#6e5038'))
    col = n.mix(n.math('MULTIPLY', ns.outputs[0], 0.6), col, hexc('#3a2a1e'))
    bump = n.node('ShaderNodeBump', Strength=0.5, Distance=0.01, Height=w.outputs[1])
    n.out(principled(n, **{'Base Color': col, 'Roughness': 0.8, 'Normal': bump.outputs[0]}))
    return m


def straw_mat(c):
    m, n = new_mat('Straw')
    tc = n.node('ShaderNodeTexCoord').outputs['Object']
    off = n.vmath('SUBTRACT', tc, tuple(c))
    sep = n.node('ShaderNodeSeparateXYZ', off)
    r = n.math('SQRT', n.math('ADD', n.math('MULTIPLY', sep.outputs[0], sep.outputs[0]), n.math('MULTIPLY', sep.outputs[2], sep.outputs[2])))
    face = n.math('GREATER_THAN', n.math('ABSOLUTE', sep.outputs[1]), 0.07)
    # straw fibres: stretched noise, swirling around centre on the face
    fib = n.noise(n.node('ShaderNodeMapping', tc, Scale=(60, 4, 60)).outputs[0], 3, 10, 0.7)
    fib2 = n.noise(n.node('ShaderNodeMapping', tc, Scale=(4, 80, 4)).outputs[0], 3, 10, 0.7)
    straw = n.mix(fib.outputs[0], hexc('#b8944f'), hexc('#e0c27a'))
    straw = n.mix(n.math('MULTIPLY', fib2.outputs[0], 0.5), straw, hexc('#8c6c38'))
    # painted rings on the front face (worn paint): red centre, cream, red ring
    rn = n.math('ADD', r, n.math('MULTIPLY', n.math('SUBTRACT', fib.outputs[0], 0.5), 0.02))
    redc = n.math('LESS_THAN', rn, 0.075)
    ring2 = n.math('MULTIPLY', n.math('GREATER_THAN', rn, 0.17), n.math('LESS_THAN', rn, 0.235))
    ring3 = n.math('MULTIPLY', n.math('GREATER_THAN', rn, 0.3), n.math('LESS_THAN', rn, 0.335))
    red = n.math('MULTIPLY', n.math('MAXIMUM', n.math('MAXIMUM', redc, ring2), ring3), face)
    wear = n.math('GREATER_THAN', n.noise(tc, 18, 6, 0.6).outputs[0], 0.38)
    red = n.math('MULTIPLY', red, wear)
    col = n.mix(n.math('MULTIPLY', red, 0.88), straw, hexc('#9e2a20'))
    hgt = n.math('ADD', fib.outputs[0], fib2.outputs[0])
    bump = n.node('ShaderNodeBump', Strength=0.6, Distance=0.006, Height=hgt)
    sh = principled(n, **{'Base Color': col, 'Roughness': 0.85, 'Normal': bump.outputs[0],
                          'Sheen Weight': 0.4, 'Sheen Roughness': 0.6})
    n.out(sh)
    return m


def shuriken_mesh(C, name='Shuriken'):
    """4-point star, 11 cm across, bevelled edge, centre hole. Lies in XY, thickness Z."""
    pts = []
    for i in range(8):
        a = i * np.pi / 4
        r_ = 0.055 if i % 2 == 0 else 0.016
        pts.append((r_ * np.cos(a), r_ * np.sin(a)))
    # densify outline with slightly concave edges
    outline = []
    for i in range(8):
        p0, p1 = np.array(pts[i]), np.array(pts[(i + 1) % 8])
        for s in range(6):
            u = s / 6
            q = p0 * (1 - u) + p1 * u
            m_ = np.array([-(p1 - p0)[1], (p1 - p0)[0]])
            m_ /= np.linalg.norm(m_)
            q = q + m_ * 0.004 * np.sin(np.pi * u) * (1 if i % 2 == 0 else -1) * -1
            outline.append(q)
    outline = np.array(outline)
    hole = 0.0075
    nO = len(outline)
    V, F = [], []
    # rings: hole (z=±t), outline at z=±t, edge bevel to z=0 slightly outward (sharp blade)
    t = 0.0035
    hole_pts = np.c_[np.cos(np.linspace(0, 2 * np.pi, nO, endpoint=False) + np.arctan2(outline[0, 1], outline[0, 0])),
                     np.sin(np.linspace(0, 2 * np.pi, nO, endpoint=False) + np.arctan2(outline[0, 1], outline[0, 0]))] * hole
    mid = hole_pts * 2.2
    inner_flat = outline * 0.8
    rings = [(hole_pts, t), (mid, t), (inner_flat, t), (outline * 1.0, 0.0), (inner_flat, -t), (mid, -t), (hole_pts, -t)]
    for pts2, z in rings:
        for p in pts2:
            V.append((p[0], p[1], z))
    R = len(rings)
    for k in range(R):
        k2 = (k + 1) % R
        for i in range(nO):
            a, b = k * nO + i, k * nO + (i + 1) % nO
            c_, d = k2 * nO + (i + 1) % nO, k2 * nO + i
            F.append((a, b, c_, d))
    ob = mesh_obj(name, V, F, C)
    ob.data.materials.append(steel_mat())
    return ob


_steel = None


def steel_mat():
    global _steel
    if _steel:
        return _steel
    m, n = new_mat('Steel')
    tc = n.node('ShaderNodeTexCoord').outputs['Object']
    scr = n.node('ShaderNodeTexNoise', n.node('ShaderNodeMapping', tc, Scale=(400, 8, 8)).outputs[0], Scale=2, Detail=4)
    ns = n.noise(tc, 60, 6, 0.6)
    rough = n.math('ADD', 0.22, n.math('MULTIPLY', n.math('ADD', scr.outputs[0], ns.outputs[0]), 0.18))
    col = n.mix(ns.outputs[0], hexc('#5f6266'), hexc('#8b8e92'))
    rust = n.smooth(n.noise(tc, 12, 8, 0.7).outputs[0], 0.62, 0.72)
    col = n.mix(n.math('MULTIPLY', rust, 0.6), col, hexc('#5a3522'))
    sh = principled(n, **{'Base Color': col, 'Metallic': n.math('SUBTRACT', 1.0, n.math('MULTIPLY', rust, 0.7)),
                          'Roughness': rough})
    n.out(sh)
    _steel = m
    return m


def missed_shuriken(C, src):
    """Shuriken stuck in ground / post / tree from a long night of missing."""
    r = np.random.default_rng(5)
    obs = []
    spots = []
    for i in range(34):
        while True:
            x = r.normal(0, 1.4)
            y = 6.5 + r.normal(0.3, 1.1)
            if abs(x) > 0.35 or abs(y - 6.5) > 0.3:
                break
        spots.append(('g', x, y))
    spots += [('t', 4.25, 5.45, 0.9), ('t', 4.2, 5.5, 1.35), ('t', 4.3, 5.4, 0.55),
              ('p', 0.08, 6.63, 0.35), ('p', -0.06, 6.62, 0.2), ('d', 0.29, 6.4, 1.17), ('d', -0.31, 6.4, 0.71)]
    for i, s in enumerate(spots):
        ob = bpy.data.objects.new(f'Miss{i:02d}', src.data)
        C.objects.link(ob)
        if s[0] == 'g':
            _, x, y = s
            z = ground_z(x, y) + 0.018
            ob.location = (x, y, z)
            ob.rotation_euler = Euler((r.uniform(1.0, 1.5) * r.choice([-1, 1]), r.uniform(-0.4, 0.4), r.uniform(0, 6.28)), 'ZXY')
        else:
            _, x, y, z = s
            ob.location = (x, y - 0.1 if s[0] != 'g' else y, z + (ground_z(x, y) if s[0] != 'd' else 0))
            ob.rotation_euler = Euler((math.pi / 2 + r.uniform(-0.3, 0.3), r.uniform(0, 6.28), r.uniform(-0.3, 0.3)), 'XZY')
        obs.append(ob)
    return obs


# ------------------------------------------------------------------ backdrop mountains + mist cards
def mountains(C):
    obs = []
    for k, (dist, h, seed, col) in enumerate([(70, 22, 41, '#3b4656'), (140, 45, 42, '#4f5d70'), (260, 80, 43, '#6a7a8e')]):
        f = Fbm(seed, f0=0.01, f1=0.12)
        xs = np.linspace(-dist * 2.2, dist * 2.2, 400)
        prof = h * (0.55 + 0.45 * f(np.c_[xs, np.zeros_like(xs)])) - 12 - 0.3 * dist / 10
        V, F = [], []
        rows = 30
        for i, x in enumerate(xs):
            for j in range(rows + 1):
                u = j / rows
                y = dist + 30 * u * (1 if k else 0.5) + f(np.array([[x, 99.0]]))[0] * 3
                z = -40 + (prof[i] + 40) * (np.sin(np.pi * u) ** 0.4 if u < 0.5 else 1) - u * 3
                V.append((x, y + 5 * u, z))
        for i in range(len(xs) - 1):
            for j in range(rows):
                a = i * (rows + 1) + j
                F.append((a, a + rows + 1, a + rows + 2, a + 1))
        ob = mesh_obj(f'Ridge{k}', V, F, C)
        ob.data.materials.append(ridge_mat(k))
        obs.append(ob)
    return obs


def haze(n, shader, k, start=0.0, amt=1.0):
    """Closed-form aerial perspective: blend toward the sky colour by camera distance."""
    d = n.node('ShaderNodeCameraData').outputs['View Distance']
    f = n.math('MULTIPLY', n.math('SUBTRACT', 1.0, n.math('EXPONENT', n.math('DIVIDE', n.math('MAXIMUM', n.math('SUBTRACT', d, start), 0.0), -k))), amt)
    W = n.node('ShaderNodeValue'); W.name = 'WARM'
    col = n.mix(W.outputs[0], hexc('#8a9bb2'), hexc('#f2c9a4'))
    em = n.node('ShaderNodeEmission', col, 1.0)
    return n.node('ShaderNodeMixShader', f, shader, em)


def ridge_mat(k):
    m, n = new_mat(f'Ridge{k}')
    tc = n.node('ShaderNodeTexCoord').outputs['Object']
    ns = n.noise(tc, 0.08, 8, 0.6)
    col = n.mix(ns.outputs[0], hexc('#3a4a3c'), hexc('#565c50'))
    bump = n.node('ShaderNodeBump', Strength=0.8, Distance=1.0, Height=n.noise(tc, 0.3, 8, 0.6).outputs[0])
    sh = principled(n, **{'Base Color': col, 'Roughness': 0.95, 'Normal': bump.outputs[0]})
    n.out(haze(n, sh, [60.0, 110.0, 160.0][k], 0.0, [0.55, 0.72, 0.85][k]))
    return m


# ------------------------------------------------------------------ sky, sun, mist volume
def sky_world(sc):
    w = bpy.data.worlds.new('Sky')
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    n = NB(nt)
    tc = n.node('ShaderNodeTexCoord').outputs['Generated']
    d = n.vmath('NORMALIZE', tc)
    z = n.node('ShaderNodeSeparateXYZ', d).outputs[2]
    elev = n.math('ARCSINE', z)
    fac = n.math('POWER', n.math('MAXIMUM', n.math('DIVIDE', elev, 1.5708), 0.0), 0.45)
    # pre-dawn and sunrise gradients (horizon -> zenith)
    cold = n.ramp(fac, [(0, hexc('#9fb2c6')), (0.18, hexc('#6b86a6')), (0.5, hexc('#3d5578')), (1, hexc('#1d2c4a'))])
    warm = n.ramp(fac, [(0, hexc('#ffd09a')), (0.15, hexc('#f4b98f')), (0.45, hexc('#9fb7d6')), (1, hexc('#5b80b5'))])
    W = n.node('ShaderNodeValue')
    W.name = 'WARM'
    W.label = 'WARM'
    grad = n.mix(W.outputs[0], cold, warm)
    # sun glow toward +Y (behind target), low
    sundir = n.node('ShaderNodeCombineXYZ', 0.0, 0.995, 0.06)
    sundir.name = 'SUNDIR'
    cosang = n.vmath('DOT_PRODUCT', d, n.vmath('NORMALIZE', sundir.outputs[0]))
    glow = n.math('POWER', n.math('MAXIMUM', cosang, 0.0), 12.0)
    glow2 = n.math('POWER', n.math('MAXIMUM', cosang, 0.0), 160.0)
    gcol = n.mix(W.outputs[0], hexc('#d9a6a0'), hexc('#ffb36b'))
    gamt = n.math('ADD', n.math('MULTIPLY', glow, n.math('ADD', 0.12, n.math('MULTIPLY', W.outputs[0], 1.2))),
                  n.math('MULTIPLY', glow2, n.math('MULTIPLY', W.outputs[0], 6.0)))
    col = n.mix(n.math('MINIMUM', gamt, 1.0), grad, gcol, blend='ADD')
    col = n.mix(n.math('MULTIPLY', n.math('MAXIMUM', n.math('SUBTRACT', gamt, 1.0), 0), 0.5), col, gcol, blend='ADD')
    bg = n.node('ShaderNodeBackground', col, 1.0)
    bg.name = 'BG'
    o = n.node('ShaderNodeOutputWorld')
    n.set(o.inputs['Surface'], bg)
    return w


def sun(sc):
    ld = bpy.data.lights.new('Sun', 'SUN')
    ld.angle = math.radians(1.2)
    ld.color = hexc('#ffc58a')
    ob = bpy.data.objects.new('Sun', ld)
    sc.collection.objects.link(ob)
    return ob


def set_sun(sunob, elev_deg, az_deg=180.0):
    """Light travelling from the sun (which sits toward +Y, slightly right) to the scene."""
    e, a = math.radians(elev_deg), math.radians(az_deg)
    to = Vector((-math.sin(a) * math.cos(e) * 0 + 0.18 * math.cos(e), -math.cos(e), -math.sin(e))).normalized()
    sunob.rotation_euler = to.to_track_quat('-Z', 'Y').to_euler()


def mist(C):
    """Homogeneous atmospheric volume over the clearing + valley (gives shafts when the sun rises)."""
    bpy.ops.mesh.primitive_cube_add(size=1)
    ob = bpy.context.active_object
    ob.name = 'Atmos'
    ob.scale = (44, 50, 16)
    ob.location = (0, 6, 6)
    link(ob, C)
    m, n = new_mat('Atmos')
    v = n.node('ShaderNodeVolumePrincipled', Density=0.035, Anisotropy=0.55)
    v.inputs['Color'].default_value = hexc('#c9d4e2', 1)
    v.name = 'VOL'
    o = n.node('ShaderNodeOutputMaterial')
    n.set(o.inputs['Volume'], v.outputs[0])
    ob.data.materials.append(m)
    ob.visible_shadow = False
    return ob


def valley_mist(C):
    """Soft mist cards in the valley beyond the ledge (cheap, closed-form, no noise)."""
    obs = []
    r = np.random.default_rng(9)
    m, n = new_mat('MistCard')
    tc = n.node('ShaderNodeTexCoord').outputs['Generated']
    sep = n.node('ShaderNodeSeparateXYZ', tc)
    vfall = n.math('MULTIPLY', n.math('SINE', n.math('MULTIPLY', sep.outputs[0], math.pi)),
                   n.math('POWER', n.math('SINE', n.math('MULTIPLY', sep.outputs[1], math.pi)), 1.5))
    ns = n.noise(tc, 3.0, 4, 0.5)
    a = n.math('MULTIPLY', vfall, n.smooth(ns.outputs[0], 0.3, 0.75))
    a = n.math('MULTIPLY', a, 0.55)
    W = n.node('ShaderNodeValue'); W.name = 'WARM'
    col = n.mix(W.outputs[0], hexc('#b7c4d4'), hexc('#ffd9b5'))
    em = n.node('ShaderNodeEmission', col, 0.35)
    tr = n.node('ShaderNodeBsdfTransparent')
    sh = n.node('ShaderNodeMixShader', a, tr, n.node('ShaderNodeAddShader', em, n.node('ShaderNodeBsdfDiffuse', col)))
    n.out(sh)
    for i in range(7):
        bpy.ops.mesh.primitive_plane_add(size=1)
        ob = bpy.context.active_object
        ob.name = f'Mist{i}'
        y = 25 + i * 18
        ob.scale = (90 + 20 * i, 26, 1)
        ob.location = (r.uniform(-15, 15), y, -9 - 1.5 * i + r.uniform(-1, 1))
        ob.rotation_euler = (math.radians(r.uniform(-4, 4)), 0, 0)
        ob.data.materials.append(m)
        ob.visible_shadow = False
        ob.visible_diffuse = False
        ob.visible_glossy = False
        link(ob, C)
        obs.append(ob)
    return obs, m


def build(sc):
    C = coll('World')
    t = terrain(C)
    gc = bpy.data.collections.new('GrassInst')
    grass_blades(gc)
    scatter(t, gc, 260.0, attr='grass', seed=1, scale=(0.7, 1.5), name='Grass')
    tree = cherry_tree(C)
    rock('MasterRock', C, (ROCK.x, ROCK.y, ground_z(ROCK.x, ROCK.y) + 0.12), (0.62, 0.55, 0.42), 51)
    rock('Rock2', C, (-3.6, 4.4, ground_z(-3.6, 4.4)), (0.4, 0.35, 0.25), 52)
    rock('Rock3', C, (3.0, 8.8, ground_z(3.0, 8.8)), (0.7, 0.5, 0.35), 53)
    rock('Rock4', C, (-5.5, 9.0, ground_z(-5.5, 9.0)), (1.1, 0.8, 0.6), 54)
    rock('Rock5', C, (6.5, 2.0, ground_z(6.5, 2.0)), (0.5, 0.4, 0.3), 55)
    target(C)
    sk = shuriken_mesh(bpy.data.collections.new('ShurikenSrc'))
    missed_shuriken(C, sk)
    mountains(C)
    _, mistm = valley_mist(C)
    mist(C)
    w = sky_world(sc)
    s = sun(sc)
    return dict(terrain=t, tree=tree, shuriken_src=sk, world=w, sun=s, mistmat=mistm)
