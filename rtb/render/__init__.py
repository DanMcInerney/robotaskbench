"""The cameras' pictures: one renderer for each device a
tree's trials draw on, a GPU's or the CPU's, which loads each world's scene once and draws every trial's views in it.

- camera.py: a camera, what a world's robot sees: its requests, frames, recording and report, its pictures drawn by
  its renderer.
- link.py: how a camera reaches its renderer: over a socket from a trial's world, or a renderer of the process's own.
- renderer.py, scene.py, part.py: the renderer, a world's scene in it, and a camera's part, drawn with its scene as
  one picture; model.py what their MuJoCo models are built of; cull.py what a picture leaves out; lod.py the drawn
  bodies' meshes made coarser.
- serve.py, wire.py, __main__.py: the renderer's own process, its door and what is said through it.
- start.py: a tree's renderer of a device, in a container of its own, started by the first trial that needs it.
- gl.py: OpenGL contexts on a device, and what they say they are; health.py: whether a GPU can take a renderer.

Until 1 December 2026 every camera drew in its world's own process, on an OpenGL context and a model of its own.
"""
