# Automatic stopping and the warm start of LinLog, in every version of the
# layout (the GPU versions only when an OpenCL device is available).
layout_functions <- function() {
  f <- list(cpu = function(...) layout_forceatlas2(...))
  devices <- gpu_devices()
  if (nrow(devices) > 0L) {
    f$hybrid <- function(...) layout_forceatlas2_gpu(..., device = 1)
    f$large <- function(...) layout_forceatlas2_large(..., device = 1)
  }
  f
}

test_that("stop_tolerance stops the layout once it has settled", {
  g <- test_graph(400)
  pos <- start_positions(400)
  for (name in names(layout_functions())) {
    f <- layout_functions()[[name]]
    stopped <- f(g, 3000, init = pos, stop_tolerance = 1e-3)
    done <- attr(stopped, "iterations")
    expect_true(done < 3000, label = name)
    expect_equal(done %% 10, 0, label = name)
    mv <- attr(stopped, "movement")
    expect_length(mv, done / 10)
    expect_true(all(utils::tail(mv, 3) < 1e-3), label = name)
    expect_false(all(utils::tail(mv, 4) < 1e-3), label = name)
    # Stopping does not change the computation
    full <- f(g, done, init = pos)
    attributes(stopped) <- list(dim = dim(stopped))
    expect_identical(stopped, full, label = name)
  }
})

test_that("without stop_tolerance, every iteration is run and nothing is added", {
  g <- test_graph(100)
  pos <- start_positions(100)
  xy <- layout_forceatlas2(g, 50, init = pos)
  expect_identical(names(attributes(xy)), "dim")
  xy <- layout_forceatlas2(g, 50, init = pos, stop_tolerance = 1e-30)
  expect_identical(attr(xy, "iterations"), 50L)
  expect_length(attr(xy, "movement"), 5)
  expect_error(layout_forceatlas2(g, stop_tolerance = 0), "stop_tolerance")
  expect_error(layout_forceatlas2(g, stop_tolerance = -1), "stop_tolerance")
  expect_error(layout_forceatlas2(g, stop_tolerance = "a"), "stop_tolerance")
})

test_that("LinLog from random positions starts with linear attraction", {
  g <- test_graph(300)
  for (name in names(layout_functions())) {
    f <- layout_functions()[[name]]
    set.seed(5)
    auto <- f(g, 200, linlog = TRUE)
    set.seed(5)
    warm <- f(g, 30)
    manual <- f(g, 170, init = warm, linlog = TRUE)
    expect_identical(auto, manual, label = name)
  }
  # Not when the starting positions are given, nor for very few iterations
  pos <- start_positions(300)
  expect_equal(layout_forceatlas2(g, 5, init = pos, linlog = TRUE),
               reference_fa2(g, pos, 5, scaling = 2, linlog = TRUE),
               tolerance = 1e-9)
  set.seed(6)
  a <- layout_forceatlas2(g, 40, linlog = TRUE)
  set.seed(6)
  b <- layout_forceatlas2(g, 40, linlog = TRUE, init = NULL)
  expect_identical(a, b)
})

test_that("the warm start helps LinLog separate communities", {
  g <- igraph::sample_islands(6, 60, 0.3, 3)
  memb <- rep(1:6, each = 60)
  separation <- function(xy) {
    cx <- tapply(xy[, 1], memb, mean)
    cy <- tapply(xy[, 2], memb, mean)
    own <- sqrt((xy[, 1] - cx[memb])^2 + (xy[, 2] - cy[memb])^2)
    mean(own) / stats::sd(as.vector(xy))
  }
  set.seed(2)
  xy <- layout_forceatlas2(g, 200, linlog = TRUE)
  expect_lt(separation(xy), 0.2)
})

test_that("in LinLog mode only the relative sizes of the weights count", {
  g <- test_graph(200)
  pos <- start_positions(200)
  set.seed(8)
  w <- stats::runif(igraph::ecount(g), 0.5, 2)
  a <- layout_forceatlas2(g, 20, init = pos, linlog = TRUE, weights = w)
  b <- layout_forceatlas2(g, 20, init = pos, linlog = TRUE, weights = w / 1000)
  expect_equal(a, b, tolerance = 1e-8)
  # with weights equal to a constant, as without weights
  expect_equal(layout_forceatlas2(g, 20, init = pos, linlog = TRUE,
                                  weights = rep(0.01, igraph::ecount(g))),
               layout_forceatlas2(g, 20, init = pos, linlog = TRUE),
               tolerance = 1e-8)
  # but not in the default mode, where they set the scale
  expect_false(isTRUE(all.equal(
    layout_forceatlas2(g, 20, init = pos, weights = w),
    layout_forceatlas2(g, 20, init = pos, weights = w / 1000))))
})
