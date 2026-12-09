# forceatlas2r 0.4.1

* In LinLog mode, the edge weights are rescaled to a mean of 1. LinLog
  depends on the unit of the weights: with weights much smaller than 1
  (similarities, for instance), the layout was a uniform disc.

# forceatlas2r 0.4.0

* New argument `stop_tolerance` in all the layout functions: the layout stops
  once it has settled, `iterations` being then a maximum. The number of
  iterations run and the movement along the way are returned as attributes
  of the `layout_*()` results.
* LinLog layouts started from random positions begin with 30 iterations of
  linear attraction, and reach the same quality in about half as many
  iterations. Their results therefore differ from those of earlier versions.
* `forceatlas2_large()`: a faster sort of the nodes on the GPU (the layouts
  are unchanged).
* A complete example, from a generated network with communities to a 16:9
  picture saved with ragg:
  `system.file("examples", "community_layout.R", package = "forceatlas2r")`.

# forceatlas2r 0.3.0

* `forceatlas2_large()` and `layout_forceatlas2_large()`: the whole layout on
  the GPU, for very large graphs.

# forceatlas2r 0.2.x

* `forceatlas2_gpu()` and `layout_forceatlas2_gpu()`: the repulsion on the
  GPU, through OpenCL loaded at run time. `gpu_devices()` lists the devices.
* Faster CPU layout with several threads.

# forceatlas2r 0.1.0

* `forceatlas2()` and `layout_forceatlas2()`.
