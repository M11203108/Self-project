from pydrake.all import SceneGraph
scene_graph = SceneGraph()
sid = scene_graph.RegisterSource("my_source")
pose_port = scene_graph.get_source_pose_port(sid)
print(pose_port.get_data_type())          # 期待：PortDataType.kAbstractValued
val = pose_port.Allocate()
print(type(val.get_value()))              # 期待：<class 'pydrake.geometry.FramePoseVector'>
