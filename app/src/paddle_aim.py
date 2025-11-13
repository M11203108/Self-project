import numpy as np
from pydrake.all import LeafSystem, AbstractValue, FramePoseVector, RigidTransform, RotationMatrix

class PaddleAim(LeafSystem):
    def __init__(self,frame_id):
        super().__init__()
        self.frame_id = frame_id
        self.ground_z = 0.0
        self.gain = 0.75 # 目標高度增益
        self.max_tilt_deg = 12.0 # 最大傾斜角度（度）

        self.ball_port = self.DeclareVectorInputPort("ball", 6) # 球的位置與速度輸入
        self.target_port = self.DeclareVectorInputPort("target", 2) # 目標位置輸入 x,y

        self.DeclareAbstractOutputPort("plane", 6)


    #將最目標抵達點分成多次去移動
    def raw_normal_from_error(self, x_star, y_star, x, y): 
        return np.array([ self.gain*(x_star - x), 
                         self.gain*(y_star - y), 1.0 ])
    
    #限制傾角
    def limit_tilt(self, n):
        n = n/(np.linalg.norm(n) + 1e-12)
        hmax = np.tan(self.max_tilt_deg)
        ratio = np.linalg.norm(n[:2]) / (abs(n[2])+ 1e-12)

        if ratio > hmax:
            s = hmax / ratio
            n = np.array([n[0]*s, n[1]*s, n[2]])
            n = n/(np.linalg.norm(n) + 1e-12)
        return n
    
    def calc_plane(self, context, output):
        ball = self.ball_port.Eval(context)
        p = ball[:3]  # 球的位置
        x, y = float(p[0]), float(p[1])
        x_star, y_star = self.target_port.Eval(context)

        n_raw = self.raw_normal_from_error(x_star, y_star, x, y)
        n = self.limit_tilt(n_raw)
        p0 = np.array([x, y, self.ground_z], dtype=float)

        self.last_p0 = p0
        self.last_n = n

        output.SetFromVector(np.hstack([p0, n]))

    def R_from_normal(self, n_w):
        z = n_w / (np.linalg.norm(n_w) + 1e-12) #單位向量
        if z[2] < 0:
            z = -z
        x = np.array([1.0, 0.0, 0.0]) #定義X軸方向
        if abs(np.dot(x, z)) > 0.9: #避免z共線
            x = np.array([0.0, 1.0, 0.0])
        y = np.cross(z, x); y = y / (np.linalg.norm(y) + 1e-12)
        x = np.cross(y, z)
        return RotationMatrix(np.column_stack([x, y, z]))
    
    def calc_pose (self, context, output):
        poses = output.get_mutable_value()
        R = self.R_from_normal(self._last_n)
        # 往法向抬 1mm 避免和地板重疊
        X_WF = RigidTransform(R, self._last_p0 + 0.001*self._last_n)
        poses.set_value(self._fid, X_WF)