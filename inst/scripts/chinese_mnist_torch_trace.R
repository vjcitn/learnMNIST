# Trace of how torch trains the CNN of chinese_mnist_torch.R (run_chm())
#
# Trains the same network in the same way and records what a learnr module
# needs so that its exercises can use plain R instead of torch:
#   snap     one fixed batch of 8 training images followed through every layer,
#            before training and after, with the gradients of the loss for
#            that batch, and a finite-difference check of two of them
#   adam     Adam's state for two weight tensors at steps 1, 2 and 100
#   steps    loss, and size of gradient, weight and update of every parameter,
#            at every step
#   epochs   validation loss and accuracy, first-layer filters and the first
#            batch norm's running statistics, after each epoch
#   occlusion  logits of the trained network, in evaluation mode, for the
#            fixed batch with each 8 x 8 patch in turn erased
#   embed    the 128 features after the average pool for every validation
#            image, before training and after, in evaluation mode
# The list is saved with saveRDS() to out_file, which the torch-steps
# tutorial reads; see the end of this file.
#
# install.packages(c("torch", "jpeg")); torch::install_torch()

library(torch)
library(jpeg)

set.seed(1); torch_manual_seed(1)

img_dir    <- learnMNIST::unpack_imgs()
data_dir   <- dirname(dirname(img_dir))
epochs     <- 15
batch_sz   <- 64
lr         <- 1e-3
adam_steps <- c(1, 2, 100)
adam_names <- c("features.0.0.weight", "classifier.2.weight")  # first conv, output layer
# read by the torch-steps tutorial; run this script from the package root,
# then reinstall
out_file   <- "inst/tutorials/torch-steps/torch_trace.rds"

# ---- data, as in chinese_mnist_torch.R -----------------------------------------
meta <- read.csv(file.path(data_dir, "chinese_mnist.csv"))
split <- ifelse(meta$suite_id <= 70, "train",
         ifelse(meta$suite_id <= 85, "valid", "test"))

files <- sprintf("input_%d_%d_%d.jpg", meta$suite_id, meta$sample_id, meta$code)
pix <- vapply(files, function(f) as.vector(readJPEG(file.path(img_dir, f))),
              numeric(64 * 64), USE.NAMES = FALSE)           # 4096 x n

x <- torch_tensor(t(pix), dtype = torch_float())$view(c(-1, 64, 64))
x <- x$transpose(2, 3)$unsqueeze(2)                          # n x 1 x 64 x 64
x <- 1 - x                                                   # strokes -> low values
mu  <- x$mean()$item()
sdv <- x$std()$item()
x <- (x - mu) / sdv
y <- torch_tensor(meta$code, dtype = torch_long())

subset_ds <- function(s) {
  idx <- which(split == s)
  tensor_dataset(x[idx, .., drop = FALSE], y[idx])
}
train_dl <- dataloader(subset_ds("train"), batch_size = batch_sz, shuffle = TRUE)
valid_dl <- dataloader(subset_ds("valid"), batch_size = 256)

labs <- meta$character[match(1:15, meta$code)]

# the fixed batch: writer 1 (training), sample 1, eight different characters
snap_codes <- c(1, 2, 3, 4, 11, 12, 13, 14)
snap_idx <- match(paste(1, 1, snap_codes),
                  paste(meta$suite_id, meta$sample_id, meta$code))

# ---- model, as in chinese_mnist_torch.R ----------------------------------------
conv_block <- function(cin, cout) {
  nn_sequential(
    nn_conv2d(cin, cout, 3, padding = 1),
    nn_batch_norm2d(cout),
    nn_relu(),
    nn_max_pool2d(2)
  )
}

Net <- nn_module(
  initialize = function(n_classes = 15) {
    self$features <- nn_sequential(
      conv_block(1, 32), conv_block(32, 64), conv_block(64, 128),
      nn_adaptive_avg_pool2d(1)
    )
    self$classifier <- nn_sequential(
      nn_flatten(), nn_dropout(0.3), nn_linear(128, n_classes)
    )
  },
  forward = function(x) self$classifier(self$features(x))
)

device <- if (cuda_is_available()) {
  "cuda"
} else if (backends_mps_is_available()) {
  "mps"
} else {
  "cpu"
}

cat("Using device:", device, "\n")
net <- Net()$to(device = device)
opt <- optim_adam(net$parameters, lr = lr)
params <- net$named_parameters()
stopifnot(adam_names %in% names(params))

as_r <- function(t) as.array(t$detach()$cpu())

# ---- the fixed batch through every layer ---------------------------------------
# Works on a copy on the CPU, so the network being trained is not changed
# (a forward pass in train mode updates batch norm's running statistics).
# The copy uses double precision, so that the finite differences are exact
# enough to compare with the gradients.
# Batch norm uses the batch's own mean and variance, as in training; dropout
# is turned off so the logits can be reproduced by hand.
snapshot <- function(net) {
  cp <- Net()
  cp$load_state_dict(lapply(net$state_dict(), function(p) p$cpu()))
  cp$to(dtype = torch_double())
  y8 <- y[snap_idx]
  xb <- x[snap_idx, .., drop = FALSE]$to(dtype = torch_double())

  buffers <- lapply(cp$named_buffers(), as_r)
  cp$eval()
  logits_eval <- with_no_grad(as_r(cp(xb)))    # running statistics instead

  cp$train()
  cp$classifier[[2]]$eval()                    # dropout off
  xb$requires_grad_(TRUE)
  # block 1 one layer at a time, then the other blocks
  block1 <- vector("list", 4)
  names(block1) <- c("conv", "bn", "relu", "pool")
  h <- xb
  for (k in 1:4) {
    h <- cp$features[[1]][[k]](h)
    block1[[k]] <- h
  }
  blocks <- vector("list", 3)
  blocks[[1]] <- h
  for (k in 2:3) {
    h <- cp$features[[k]](h)
    blocks[[k]] <- h
  }
  feat <- cp$classifier[[1]](cp$features[[4]](h))   # average pool, flatten
  logits <- cp$classifier[[3]](feat)
  logits$retain_grad()
  loss <- nnf_cross_entropy(logits, y8)
  loss$backward()

  # finite differences: move the weight with the largest gradient by +-eps
  # and see how the loss changes
  batch_loss <- function() with_no_grad(nnf_cross_entropy(cp(xb), y8)$item())
  fd <- data.frame(param = adam_names, index = character(2), grad = numeric(2),
                   finite_diff = numeric(2))
  for (k in seq_along(adam_names)) {
    p <- cp$named_parameters()[[adam_names[k]]]
    g <- as_r(p$grad)
    ind <- arrayInd(which.max(abs(g)), dim(g))
    eps <- 1e-6
    d <- array(0, dim(g))
    d[ind] <- eps
    d <- torch_tensor(d, dtype = torch_double())
    with_no_grad(p$add_(d))
    up <- batch_loss()
    with_no_grad(p$sub_(2 * d))
    down <- batch_loss()
    with_no_grad(p$add_(d))
    fd$index[k] <- paste(ind, collapse = ",")
    fd$grad[k] <- g[ind]
    fd$finite_diff[k] <- (up - down) / (2 * eps)
  }

  # first image only for block 1, and only its first 4 channels
  first4 <- function(t) as_r(t[1, 1:4, , , drop = FALSE])[1, , , ]
  out <- list(
    block1 = lapply(block1, first4),
    bn_batch_mean = as_r(block1$conv$mean(dim = c(1, 3, 4))),
    bn_batch_var  = as_r(block1$conv$var(dim = c(1, 3, 4), unbiased = FALSE)),
    blocks = lapply(blocks, as_r),
    features = as_r(feat),
    logits = as_r(logits),
    prob = as_r(nnf_softmax(logits, dim = 2)),
    loss = loss$item(),
    grad_logits = as_r(logits$grad),
    grad_input = as_r(xb$grad)[, 1, , ],
    params = lapply(cp$named_parameters(), as_r),
    grads = lapply(cp$named_parameters(), function(p) as_r(p$grad)),
    buffers = buffers,
    logits_eval = logits_eval,
    finite_diff = fd
  )

  # without zero_grad(), a second backward pass adds to the gradients
  b <- cp$named_parameters()[["classifier.2.bias"]]
  loss2 <- nnf_cross_entropy(cp$classifier[[3]](feat$detach()), y8)
  loss2$backward()
  out$bias_grad_twice <- as_r(b$grad)
  out
}

# ---- occlusion -------------------------------------------------------------------
# For each image of the fixed batch, erase the ink in an 8 x 8 patch, for
# patches every 4 pixels, and record the logits of all versions. Evaluation
# mode, so each image is scored on its own. images: n x 64 x 64, as read from
# the files (ink near 1).
occlusion_scan <- function(net, images, mu, sdv, size = 8, stride = 4) {
  cp <- Net()
  cp$load_state_dict(lapply(net$state_dict(), function(p) p$cpu()))
  cp$to(dtype = torch_double())
  cp$eval()
  starts <- seq(1, 64 - size + 1, by = stride)
  n <- length(starts)
  logits <- array(0, c(dim(images)[1], n, n, 15))
  for (i in seq_len(dim(images)[1])) {
    xs <- array(0, c(n * n, 1, 64, 64))
    v <- 0
    for (a in seq_len(n)) for (b in seq_len(n)) {
      img <- images[i, , ]
      img[starts[a] + 0:(size - 1), starts[b] + 0:(size - 1)] <- 0
      v <- v + 1
      xs[v, 1, , ] <- (1 - img - mu) / sdv
    }
    out <- with_no_grad(as_r(cp(torch_tensor(xs, dtype = torch_double()))))
    v <- 0
    for (a in seq_len(n)) for (b in seq_len(n)) {
      v <- v + 1
      logits[i, a, b, ] <- out[v, ]
    }
  }
  x0 <- array(0, c(dim(images)[1], 1, 64, 64))
  x0[, 1, , ] <- (1 - images - mu) / sdv
  logits_full <- with_no_grad(as_r(cp(torch_tensor(x0, dtype = torch_double()))))
  list(size = size, stride = stride, starts = starts, logits = logits,
       logits_full = logits_full)
}

# ---- embedding -------------------------------------------------------------------
# The 128 features after the average pool, the network's description of each
# image, for all images of one split. Evaluation mode, so each image is
# described on its own. Rounded to 4 decimals to keep the file small.
embed_split <- function(net, s = "valid", chunk = 250) {
  cp <- Net()
  cp$load_state_dict(lapply(net$state_dict(), function(p) p$cpu()))
  cp$eval()
  idx <- which(split == s)
  feat <- matrix(0, length(idx), 128)
  for (st in seq(1, length(idx), by = chunk)) {
    rows <- st:min(st + chunk - 1, length(idx))
    xb <- x[idx[rows], .., drop = FALSE]
    feat[rows, ] <- with_no_grad(as_r(cp$classifier[[1]](cp$features(xb))))
  }
  round(feat, 4)
}

snap_images <- aperm(array(pix[, snap_idx], c(64, 64, length(snap_idx))), c(3, 1, 2))
snap <- list(init = snapshot(net))
emb_init <- embed_split(net)

# ---- training loop with traces -------------------------------------------------
n_steps <- epochs * length(train_dl)
step_mat <- function() matrix(0, n_steps, length(params),
                              dimnames = list(NULL, names(params)))
steps <- list(loss = numeric(n_steps), epoch = integer(n_steps),
              grad_norm = step_mat(), weight_norm = step_mat(),
              update_norm = step_mat())

adam <- vector("list", length(adam_steps))
names(adam) <- paste0("step", adam_steps)

filters <- vector("list", epochs + 1)
filters[[1]] <- as_r(params[["features.0.0.weight"]])
running <- vector("list", epochs)
valid <- data.frame(epoch = seq_len(epochs), loss = numeric(epochs),
                    acc = numeric(epochs))

evaluate <- function(dl) {
  net$eval()
  correct <- 0; total <- 0; loss_sum <- 0
  with_no_grad({
    coro::loop(for (b in dl) {
      xb <- b[[1]]$to(device = device); yb <- b[[2]]$to(device = device)
      out <- net(xb)
      loss_sum <- loss_sum + nnf_cross_entropy(out, yb, reduction = "sum")$item()
      correct  <- correct + (out$argmax(dim = 2) == yb)$sum()$item()
      total    <- total + yb$size(1)
    })
  })
  c(loss = loss_sum / total, acc = correct / total)
}

s <- 0
for (ep in seq_len(epochs)) {
  net$train()
  coro::loop(for (b in train_dl) {
    s <- s + 1
    xb <- b[[1]]$to(device = device); yb <- b[[2]]$to(device = device)
    opt$zero_grad()
    loss <- nnf_cross_entropy(net(xb), yb)
    loss$backward()
    before <- lapply(params, function(p) p$detach()$clone())
    if (s %in% adam_steps) {
      rec <- lapply(adam_names, function(nm)
        list(weight_before = as_r(params[[nm]]), grad = as_r(params[[nm]]$grad)))
      names(rec) <- adam_names
    }
    opt$step()
    if (s %in% adam_steps) {
      for (nm in adam_names) {
        st <- opt$state$get(params[[nm]])
        rec[[nm]]$weight_after <- as_r(params[[nm]])
        rec[[nm]]$exp_avg      <- as_r(st$exp_avg)
        rec[[nm]]$exp_avg_sq   <- as_r(st$exp_avg_sq)
        rec[[nm]]$step <- if (inherits(st$step, "torch_tensor")) st$step$item() else st$step
      }
      adam[[paste0("step", s)]] <- rec
    }
    # one transfer from the device per step: loss, then three norms per parameter
    norms <- torch_stack(c(
      list(loss$detach()),
      lapply(params, function(p) p$grad$norm()),
      lapply(before, function(w) w$norm()),
      Map(function(p, w) (p$detach() - w)$norm(), params, before)
    ))
    v <- as.numeric(norms$cpu())
    np <- length(params)
    steps$loss[s] <- v[1]
    steps$epoch[s] <- ep
    steps$grad_norm[s, ]   <- v[1 + seq_len(np)]
    steps$weight_norm[s, ] <- v[1 + np + seq_len(np)]
    steps$update_norm[s, ] <- v[1 + 2 * np + seq_len(np)]
  })
  v <- evaluate(valid_dl)
  valid$loss[ep] <- v["loss"]
  valid$acc[ep] <- v["acc"]
  if (which.min(valid$loss[seq_len(ep)]) == ep)
    best_state <- lapply(net$state_dict(), function(p) p$detach()$clone())
  filters[[ep + 1]] <- as_r(params[["features.0.0.weight"]])
  bn1 <- net$features[[1]][[2]]
  running[[ep]] <- list(mean = as_r(bn1$running_mean), var = as_r(bn1$running_var))
  cat(sprintf("epoch %2d  valid loss %.4f  valid acc %.4f\n", ep, v["loss"], v["acc"]))
}
net$load_state_dict(best_state)
best <- which.min(valid$loss)
cat(sprintf("Using weights from epoch %d\n", best))
snap$final <- snapshot(net)
occ <- occlusion_scan(net, snap_images, mu, sdv)
valid_idx <- which(split == "valid")
embed <- list(writer = meta$suite_id[valid_idx], code = meta$code[valid_idx],
              init = emb_init, final = embed_split(net))

# ---- layer table ----------------------------------------------------------------
# output shape of each layer for one image, and the number of parameters
layer_tab <- data.frame(
  layer = c("input", "block 1", "block 2", "block 3", "average pool", "output"),
  shape = c("1 x 64 x 64",
            vapply(snap$init$blocks, function(a) paste(dim(a)[-1], collapse = " x "), ""),
            "128", "15"),
  params = c(0,
             vapply(1:3, function(k) sum(vapply(net$features[[k]]$parameters,
                                                function(p) p$numel(), 0)), 0),
             0, sum(vapply(net$classifier$parameters, function(p) p$numel(), 0)))
)
print(layer_tab)

# ---- save ---------------------------------------------------------------------
trace <- list(
  settings = list(epochs = epochs, batch_sz = batch_sz, lr = lr, mu = mu, sdv = sdv,
                  best_epoch = best,
                  adam = list(betas = c(0.9, 0.999), eps = 1e-8)),
  labs = labs,
  batch = data.frame(file = files[snap_idx], code = snap_codes,
                     character = labs[snap_codes], value = meta$value[snap_idx]),
  images = snap_images,
  layers = layer_tab,
  snap = snap,
  adam = adam,
  steps = steps,
  epochs = list(valid = valid, filters = filters, bn1_running = running),
  occlusion = occ,
  embed = embed
)
saveRDS(trace, out_file)
cat("Saved", out_file, "\n")
