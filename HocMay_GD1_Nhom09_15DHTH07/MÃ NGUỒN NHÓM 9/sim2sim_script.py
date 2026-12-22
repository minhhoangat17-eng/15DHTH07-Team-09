# =====================================================================
# SCRIPT CAN THIỆP VẬT LÝ SIM2SIM (Nhóm 09 - 15DHTH07)
# Thêm vào file: gr00t/eval/rollout_policy.py
# =====================================================================

# 1. Tăng 20% khối lượng (Mass +20%)
def get_robocasa_env_fn(env_name: str):
    def env_fn():
        import os, robocasa, robosuite
        from robocasa.utils.gym_utils import GrootRoboCasaEnv
        os.environ["MUJOCO_GL"] = "egl"
        env = gym.make(env_name, enable_render=True)
        try:
            sim = env.unwrapped.env.sim
            for i in range(sim.model.nbody):
                sim.model.body_mass[i] *= 1.2
            print(f"[Robustness] Đã tăng +20% khối lượng cho task: {env_name}")
        except Exception as e:
            print(f"[Robustness Warning] Lỗi: {e}")
        return env
    return env_fn

# 2. Giảm 20% khối lượng (Mass -20%)
def get_robocasa_env_fn(env_name: str):
    def env_fn():
        import os, robocasa, robosuite
        from robocasa.utils.gym_utils import GrootRoboCasaEnv
        os.environ["MUJOCO_GL"] = "egl"
        env = gym.make(env_name, enable_render=True)
        try:
            sim = env.unwrapped.env.sim
            for i in range(sim.model.nbody):
                sim.model.body_mass[i] *= 0.8
            print(f"[Robustness] Đã giảm 20% khối lượng cho task: {env_name}")
        except Exception as e:
            print(f"[Robustness Warning] Lỗi: {e}")
        return env
    return env_fn

# 3. Tăng 20% độ ma sát trượt (Friction +20%)
def get_robocasa_env_fn(env_name: str):
    def env_fn():
        import os, robocasa, robosuite
        from robocasa.utils.gym_utils import GrootRoboCasaEnv
        os.environ["MUJOCO_GL"] = "egl"
        env = gym.make(env_name, enable_render=True)
        try:
            sim = env.unwrapped.env.sim
            for i in range(sim.model.ngeom):
                sim.model.geom_friction[i][0] *= 1.2
            print(f"[Robustness] Đã tăng +20% độ ma sát cho task: {env_name}")
        except Exception as e:
            print(f"[Robustness Warning] Lỗi: {e}")
        return env
    return env_fn