import numpy as np
import time
from pydrake.all import( LeafSystem, FramePoseVector, AbstractValue, RigidTransform)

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