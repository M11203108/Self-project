import numpy as np
import time
from pydrake.all import(
    DiagramBuilder, LeafSystem, LogVectorOutput,
    Simulator, SimulatorConfig, ApplySimulatorConfig,
    Meshcat, RigidTransform, RotationMatrix, Sphere, Box, Rgba
)
# ========== [L1] 物理系統：3D 球的自由落體 + 拍面彈跳 ==========
class Ball3D(LeafSystem):

    def __init__(self):
        LeafSystem.__init__(self)
        self.state_index = self.DeclareContinuousState(3, 3, 0)  # position (3), velocity (3)
        self.DeclareStateOutputPort("y", self.state_index)
        self.gravity = np.array([0, 0, -9.81])  # 重力加速度 (m/s^2)
        self.ball_radius = 0.03  # 球的半徑 (m)
        self.ground_z = 0.0 # 地面 z 座標
        self.ball_restitution = 0.8  # 彈性係數
        self.DeclarePeriodicUnrestrictedUpdateEvent(period_sec=0.001, offset_sec=0.0, update=self.BounceBall)
        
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
        pz = x[2]  # z 位置
        vz = x[5]  # z 速度
        if pz - self.ball_radius <= self.ground_z and vz < 0:
            pz_new = self.ground_z + self.ball_radius
            vz_new = -self.ball_restitution * vz
            if abs(vz_new) < 0.03:
                vz_new = 0.0
            x[2] = pz_new
            x[5] = vz_new
            xv = state.get_mutable_continuous_state().get_mutable_vector()
            xv.SetFromVector(x)

# ========== [L2] 主程式：建立模擬器並執行 ==========
if __name__ == "__main__":
    builder = DiagramBuilder()
    ball = builder.AddSystem(Ball3D())
    ball.set_name("VerticalBouncingBall")

    # 記錄 z, dz
    logger = LogVectorOutput(ball.get_output_port(0), builder, publish_period=1/240)

    diagram = builder.Build()
    context = diagram.CreateDefaultContext()

    # 初始：離地 1 公尺、靜止下落（只動 z）
    context.SetContinuousState([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

    # 模擬器設定（固定步長避免穿透）
    sim = Simulator(diagram, context)
    cfg = SimulatorConfig(max_step_size=5e-4, use_error_control=False)
    ApplySimulatorConfig(cfg, sim)
    sim.set_target_realtime_rate(1.0)

    print("Simulating 8 s ...")
    sim.AdvanceTo(8.0)

    # 取出記錄
    log = logger.FindLog(context)
    t = log.sample_times()
    z = log.data()[2, :]  # [z, dz] -> 取 z

    print(f"z: min={z.min():.3f}, max={z.max():.3f}, last={z[-1]:.3f}")

    # ========= Meshcat 視覺化 =========
    meshcat = Meshcat()

    # 地面（厚 2cm，頂面對齊 z=0）
    meshcat.SetObject("ground", Box(2.0, 2.0, 0.02), Rgba(0.6, 0.6, 0.6, 1.0))
    meshcat.SetTransform("ground", RigidTransform([0, 0, -0.01]))

    # 球
    meshcat.SetObject("ball", Sphere(ball.ball_radius), Rgba(0.1, 0.6, 1.0, 1.0))
    meshcat.SetTransform("ball", RigidTransform([0, 0, z[0]]))

    # 相機（注意：用 3×1 向量）
    cam_pos = np.array([[2.0], [-2.0], [1.2]])
    cam_look = np.array([[0.0], [0.0], [0.5]])
    meshcat.SetCameraPose(cam_pos, cam_look)

    # 錄影並回放
    meshcat.StartRecording(frames_per_second=60)
    for i in range(len(t)):
        meshcat.SetTransform("ball", RigidTransform([0.0, 0.0, z[i]]), t[i])
    meshcat.StopRecording()
    meshcat.PublishRecording()

    # 讓 Meshcat 視窗停留
    while True:
        time.sleep(0.1)
