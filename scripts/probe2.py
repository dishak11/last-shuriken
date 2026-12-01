import bpy
ng = bpy.data.node_groups.new('x','GeometryNodeTree')
for k,props in [('GeometryNodeDistributePointsOnFaces',{}),('GeometryNodeDistributePointsOnFaces',{'distribute_method':'POISSON'}),('FunctionNodeRandomValue',{'data_type':'INT'}),('FunctionNodeRandomValue',{'data_type':'FLOAT'}),('GeometryNodeStoreNamedAttribute',{'data_type':'FLOAT'}),('GeometryNodeInstanceOnPoints',{}),('GeometryNodeCollectionInfo',{})]:
    n = ng.nodes.new(k)
    for p,v in props.items(): setattr(n,p,v)
    print(k, props, [(s.name, s.enabled, s.type) for s in n.inputs], '->', [(s.name,s.enabled) for s in n.outputs])
