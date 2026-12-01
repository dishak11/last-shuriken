import sys; sys.path.insert(0,'./scripts')
from lib import *
import kiko, master
sc = reset()
for mod in (kiko,):
    rig, M = mod.build()
    for bn in ('hips','spine','head','eye.L','lidU.L','brow.L','upper_arm.R','hand.R','foot.L'):
        b = rig.ob.data.bones[bn]
        m = b.matrix_local.to_3x3()
        print(bn, 'X', tuple(round(v,2) for v in m.col[0]), 'Y', tuple(round(v,2) for v in m.col[1]), 'Z', tuple(round(v,2) for v in m.col[2]))
