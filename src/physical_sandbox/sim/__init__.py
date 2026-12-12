"""A simulated field: a MuJoCo scene with a machine in it, driven by commands and answering states and events.

``psbx sim check | run | trial`` (the ``[sim]`` extra). Importing this package loads neither mujoco nor an MQTT
client nor LeRobot: each is imported where it is first needed, so the rest of psbx stays light.
"""
