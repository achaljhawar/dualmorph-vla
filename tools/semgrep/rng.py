import numpy as np
import torch

# ruleid: no-python-random
import random

g = torch.Generator()
ss = np.random.SeedSequence([0, 1])
# ok: no-global-numpy-rng
r = np.random.default_rng(ss)
# ruleid: no-global-numpy-rng
a = np.random.randn(3)
# ruleid: no-global-numpy-rng
np.random.seed(0)
# ok: torch-random-needs-generator
x = torch.randn((2, 3), generator=g)
# ruleid: torch-random-needs-generator
y = torch.randn(2, 3)
# ruleid: torch-random-needs-generator
p = torch.randperm(10)
# ruleid: no-generatorless-torch-random
z = torch.randn_like(x)
# ruleid: no-generatorless-torch-random
s = torch.distributions.Beta(1.5, 1.0).sample((4,))
w = torch.empty(3, 3)
# ruleid: inplace-random-needs-generator
w.normal_()
# ruleid: inplace-random-needs-generator
torch.nn.init.trunc_normal_(w, std=0.02)
# ok: inplace-random-needs-generator
torch.nn.init.trunc_normal_(w, std=0.02, generator=g)
