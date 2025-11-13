import numpy as np
import time
from pydrake.all import(
    DiagramBuilder, LeafSystem, LogVectorOutput,
    SceneGraph, MeshcatVisualizer,
    GeometryFrame, GeometryInstance, MakePhongIllustrationProperties,FramePoseVector,AbstractValue,
    Simulator, SimulatorConfig, ApplySimulatorConfig,
    Meshcat, RigidTransform, RotationMatrix, Sphere, Box, Rgba, RollPitchYaw
)
from pydrake.systems.primitives import ConstantVectorSource
from src.ball_system import Ball3D

# ========== [L2] 主程式：建立模擬器並執行 ==========
if __name__ == "__main__":
    builder = DiagramBuilder()
    scene_graph = builder.AddSystem(SceneGraph())

    # 2) 註冊一個幾何來源（source），並建立一個「球的 frame」
    source_id = scene_graph.RegisterSource("ball_source")
    ball_frame = GeometryFrame("ball_frame")
    ball_frame_id = scene_graph.RegisterFrame(source_id, ball_frame)
    ball_color   = np.array([0.1, 0.6, 1.0, 1.0], dtype=float).reshape(4, 1)
    ground_color = np.array([0.6, 0.6, 0.6, 1.0], dtype=float).reshape(4, 1)

    # 3) 在球的 frame 掛一顆球（Illustration 幾何 + 顏色）
    X_FG = RigidTransform()  # 幾何在 frame 裡的相對位姿（置中）
    ball_geom = GeometryInstance(X_FG, Sphere(0.05), "ball_geom")
    ball_geom.set_illustration_properties(
        MakePhongIllustrationProperties(ball_color)
    )
    scene_graph.RegisterGeometry(source_id, ball_frame_id, ball_geom)

    # 4) 在世界座標掛一塊地板（Anchored，固定不動）
    ground_z = 0.0
    ground_X_WG = RigidTransform([0, 0, ground_z - 0.01])  # 厚 2cm，頂面在 ground_z
    ground_geom = GeometryInstance(ground_X_WG, Box(2.0, 2.0, 0.02), "ground")
    ground_geom.set_illustration_properties(
        MakePhongIllustrationProperties(ground_color)
    )
    scene_graph.RegisterAnchoredGeometry(source_id, ground_geom)
    
    plane_vec = np.array([
        0.0, 0.0, ground_z,  
        0.0, 0.0, 1.0         
    ], dtype=float)

    # 5) 用 MeshcatVisualizer 顯示整個 SceneGraph（即時）
    meshcat = Meshcat()
    MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat)

    # 6) 加入你的物理系統 Ball3D（把 frame_id 傳進去）
    ball = builder.AddSystem(Ball3D(frame_id=ball_frame_id))
    ball.ground_z = ground_z
    ball.set_name("VerticalBouncingBall")
    plane_src = builder.AddSystem(ConstantVectorSource(plane_vec))
    bounce_src = builder.AddSystem(ConstantVectorSource([0.40]))  # 40公分
    builder.Connect(bounce_src.get_output_port(), ball.GetInputPort("bounce"))
    builder.Connect(plane_src.get_output_port(), ball.GetInputPort("plane"))

    # 7) 把 Ball3D 的「抽象輸出 my_pose」接到 SceneGraph 的 source pose port
    builder.Connect(ball.GetOutputPort("my_pose"), scene_graph.get_source_pose_port(source_id))

    # （可選）加一個 logger 記錄 [p,v]
    logger = LogVectorOutput(ball.GetOutputPort("y"), builder, publish_period=1/240)

    # 8) 組圖、初值、模擬器
    diagram = builder.Build()
    context = diagram.CreateDefaultContext()
    # 初始：z 要高於地面，才會先自由落體再彈
    context.SetContinuousState([0.0, 0.0, ground_z + 2.0, 0.0, 0.0, 0.0])

    sim = Simulator(diagram, context)
    cfg = SimulatorConfig(max_step_size=0.001, use_error_control=False)  # 接觸題：固定小步長
    ApplySimulatorConfig(cfg, sim)
    sim.set_publish_every_time_step(True)  # 每步都發佈，視覺上更順
    sim.set_target_realtime_rate(1.0)

    print("開始實時模擬，Ctrl+C 結束")
    try:
        sim.Initialize()
        while True:
            # 逐段往前推 0.5 秒，並保持 1x 實時速度
            sim.AdvanceTo(sim.get_context().get_time() + 0.5)
    except KeyboardInterrupt:
        print("已停止。")