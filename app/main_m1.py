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

# ========== [L1] 物理系統：3D 球的自由落體 + 拍面彈跳 ==========
class Ball3D(LeafSystem):

    def __init__(self, frame_id):
        super().__init__()
        self.frame_id = frame_id
        self.state_index = self.DeclareContinuousState(3, 3, 0) # position (3), velocity (3)
        self.DeclareStateOutputPort("y", self.state_index)
        self._plane_port = self.DeclareVectorInputPort("plane", 6) #任意平面當拍面
        self._bounce_port = self.DeclareVectorInputPort("bounce", 1)
        self.gravity = np.array([0, 0, -9.81])  # 重力加速度 (m/s^2)
        self.ball_radius = 0.05  # 球的半徑 (m)
        self.ground_z = 0.0 # 地面 z 座標
        self.ball_restitution = 0.2  # 彈性係數
        self.u_n_max   = 6.0    # 上拍法向速度上限 (m/s)
        self.alpha_tan = 0.98   # 切向輕微阻尼，讓XY更穩
        self.DeclarePeriodicUnrestrictedUpdateEvent(5e-4, 0.0, self.BounceBall)
        self.DeclarePeriodicUnrestrictedUpdateEvent(period_sec=0.001, offset_sec=0.0, update=self.BounceBall)
        self.DeclareAbstractOutputPort(
            "my_pose",
            lambda: AbstractValue.Make(FramePoseVector()),
            self.CalcFramePoseOutput
        )

    def DoCalcTimeDerivatives(self, context, derivatives):
        x = context.get_continuous_state_vector().CopyToVector()  # numpy array
        p = x[:3] # 位置 [px, py, pz]
        v = x[3:] # 速度 [vx, vy, vz]       
        p_dot = v 
        p_ddot = self.gravity # 重力

        derivatives.get_mutable_vector().SetFromVector(
            np.hstack((p_dot, p_ddot)))

# 彈跳邏輯
   
    def BounceBall(self, context, state):
        x = context.get_continuous_state_vector().CopyToVector()  # numpy array [px, py, pz, vx, vy, vz]
        p = x[:3].copy()  # z 位置
        v = x[3:].copy()  # z 速度

        plane = self._plane_port.Eval(context)  # 取得拍面參數 [a,b,c,d,e,f]
        p0 = plane[:3]  # 平面上一點
        n = plane[3:]   # 平面法向量
        n_norm = np.linalg.norm(n)
        if n_norm < 1e-9:
            return  # 法向量太小，忽略碰撞檢測
        n = n / n_norm

        phi = np.dot (p-p0, n) - self.ball_radius  # 球心到平面的距離
        v_n = np.dot(v, n)  # 球相對於平面的速度


        if phi <= 0 and v_n < 0:
            p = p - phi*n + 1e-6*n  # 調整位置到接觸點
            v_t = v - v_n*n # V = 法＋切
            h_des = float(max(0.0, self._bounce_port.Eval(context)[0]))
            g_n = -np.dot(self.gravity, n)
            v_n_target = np.sqrt(max(0.0, 2.0*g_n*h_des))
            u_n = (v_n_target + self.ball_restitution*v_n) / (1.0 + self.ball_restitution)
            u_n = np.clip(u_n, -self.u_n_max, self.u_n_max)

            v_n_plus = (1.0 + self.ball_restitution)*u_n - self.ball_restitution*v_n
            if abs(v_n_plus) < 1e-3:
                v_n_plus = 0.0  # 避免無限小反彈
            v = self.alpha_tan * v_t + v_n_plus * n  # 新速度
            xv = state.get_mutable_continuous_state().get_mutable_vector()
            xv.SetFromVector(np.hstack([p, v]))

    def CalcFramePoseOutput(self, context, output):
        x = context.get_continuous_state_vector().CopyToVector()
        p = x[:3]  # [px,py,pz]
        poses = output.get_mutable_value()
        poses.set_value(self.frame_id, RigidTransform(p))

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