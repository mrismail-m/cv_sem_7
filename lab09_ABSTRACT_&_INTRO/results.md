**Q1: ReLU blackout**
- Flat regions (sky, background) are ≈0 in Stage A and stay 0. The regions that turn black are the negative edges.
- Horizontal row: the kernel computes (bottom − top), so it goes negative where bright sits above dark. These are the dark bands on the lower spiral ribs (min ≈ −2.7), and they vanish in Stage B.
- Vertical row: the kernel computes (right − left), so it goes negative where bright sits left of dark. This is the dark line on the right arc (min ≈ −3.1), and it also vanishes.
- Leaky ReLU (α = 0.1): negatives become 0.1x (about −0.3 at the minimum), so the dark edges return as dim gray with no pure black.
- Sigmoid: everything is squashed into (0, 1). Zero maps to 0.5, so the background turns mid-gray, contrast drops, and the output is no longer sparse.

**Q2: Max vs. average pooling**
- Max pooling keeps thin, sharp edges at full intensity (the Sharpen rib grid, the bright line in the Vertical Edge row).
- Average pooling dilutes them: a 1-px edge of value v becomes about v/4, so they look dim and blurred.
- Dark text on white: average pooling is better. Max pooling picks the white background and erases thin strokes, while average pooling keeps them as gray.

**Q3: Parameters and receptive field**
- Increase = (1750 − 710) / 710 = **146.48%**.
- Two stacked 3×3 layers give a 5×5 receptive field.
- Weights: 18C² versus 25C², a **28% saving**. For our model that is 1170 versus 1750 params, saving 580 (33.1%).

**Q4: Order of operations**
- The output is **identical**, because ReLU is monotonic and max(ReLU(x)) = ReLU(max(x)).
- Patch [[−3, 2], [−1, −5]]: ReLU then max gives 2, and max then ReLU gives ReLU(2) = 2.
- Efficiency: pooling first means ReLU runs on 1 value instead of 4 per window, so 75% fewer operations.

**Q5: Filter collapse**
1. Symmetric or poor initialization gives every filter the same gradients. Fix: He/Kaiming random initialization.
2. Dead ReLUs from too high a learning rate leave every output at 0. Fix: lower the learning rate and use Leaky ReLU or BatchNorm.
