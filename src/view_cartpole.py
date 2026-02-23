import time
import mujoco
import mujoco.viewer

XML = """
<mujoco model="cartpole_min">
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="cart" pos="0 0 0.1">
      <geom type="box" size="0.12 0.06 0.02" mass="1"/>
      <joint name="slide" type="slide" axis="1 0 0" damping="0.1" limited="true" range="-2 2"/>

      <body name="pole" pos="0 0 0.04">
        <joint name="hinge" type="hinge" axis="0 1 0" damping="0.01"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.6" size="0.02" mass="0.2"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor joint="slide" ctrlrange="-10 10"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # kick the pole a bit so you see motion
    data.qpos[1] = 0.2  # hinge angle (2nd dof)
    mujoco.mj_forward(model, data)

    while viewer.is_running():
        data.ctrl[0] = 0.0
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)